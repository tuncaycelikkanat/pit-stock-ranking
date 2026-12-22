"""Alpha v3 research suite: causal risk/sector factors, robust targets, and hybrid ensemble.

Strictly isolated to 2017-2022 development folds (``max_date=2023-01-01``)
with exact ``purge + embargo = horizon + 5`` business-day gaps.

Tests three principled quantitative upgrades one at a time:
  A. Causal factor-grade technical features (beta, idiosyncratic vol/return,
     downside vol, skewness, sector-relative momentum/vol/RSI, 52w low dist).
  B. Outlier-resistant training targets (date_centered, date_sector_centered,
     vol_scaled, date_rank) — always evaluated on raw forward 63d returns.
  C. Cross-family diversity ensemble combining tree models (LGB, XGB,
     XGBRanker) with our daily 60-session sequential LSTM/GRU models.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import torch
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from xgboost import XGBRanker, XGBRegressor

from src.lab.daily_seq import (
    _build_daily_windows,
    _fit_ctx_scale,
    _train_predict as _train_predict_daily_seq,
)
from src.lab.features import (
    DEFAULT_DEV_CUTOFF,
    PRICES_PATH,
    load_lab_dataset,
    select_feature_columns,
)
from src.lab.runner import (
    LAB_ARTIFACTS,
    _fit_preprocess,
    compute_date_demeaned_r2,
    compute_decile_ls_portfolio,
    daily_rank_ic_series,
    make_purged_splits,
)

HORIZON = 63
SEEDS = (42, 102, 202)
SEQ_SEEDS = (42, 102)

ALPHA_TECH_COLS: list[str] = [
    "alpha_beta_63d",
    "alpha_beta_126d",
    "alpha_idio_ret_21d",
    "alpha_idio_ret_63d",
    "alpha_idio_vol_63d",
    "alpha_downside_vol_63d",
    "alpha_skew_63d",
    "alpha_dist_low_252d",
    "alpha_ret_z_63d",
    "alpha_sec_rel_ret_21d",
    "alpha_sec_rel_ret_63d",
    "alpha_sec_rel_vol_63d",
    "alpha_sec_rel_rsi_14",
]


def _add_causal_alpha_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal risk/idiosyncratic factors from prices <= t-1."""
    prices = pd.read_parquet(PRICES_PATH, columns=["date", "cik", "adj_close"])
    prices["date"] = pd.to_datetime(prices["date"]).dt.normalize()
    prices["cik"] = prices["cik"].astype(str)
    prices = prices[prices["date"] < pd.Timestamp(DEFAULT_DEV_CUTOFF)].sort_values(["cik", "date"])

    # Daily log return strictly causal
    prices["adj_clean"] = pd.to_numeric(prices["adj_close"], errors="coerce")
    prices.loc[prices["adj_clean"] <= 0.0, "adj_clean"] = np.nan
    prices["log_p"] = np.log(prices["adj_clean"])
    prices["lr"] = prices.groupby("cik")["log_p"].diff().clip(-0.3, 0.3)

    # Equal-weight daily market return (computed across same-date prior-known prices)
    mkt_lr = prices.groupby("date")["lr"].mean().rename("mkt_lr")
    prices = prices.merge(mkt_lr, on="date", how="left")

    forecast_dates = set(df["date"].unique())
    parts: list[pd.DataFrame] = []

    for cik, grp in prices.groupby("cik", sort=False):
        g = grp.sort_values("date").copy()
        # Shift by 1 trading session so date t features use ONLY prices <= t-1
        lr = g["lr"].shift(1)
        mlr = g["mkt_lr"].shift(1)
        lp = g["log_p"].shift(1)

        var_m63 = mlr.rolling(63, min_periods=42).var().replace(0.0, np.nan)
        cov_63 = lr.rolling(63, min_periods=42).cov(mlr)
        beta63 = (cov_63 / var_m63).clip(-2.0, 4.0)

        var_m126 = mlr.rolling(126, min_periods=63).var().replace(0.0, np.nan)
        cov_126 = lr.rolling(126, min_periods=63).cov(mlr)
        beta126 = (cov_126 / var_m126).clip(-2.0, 4.0)

        resid = lr - beta63 * mlr
        idio_ret_21 = resid.rolling(21, min_periods=15).sum()
        idio_ret_63 = resid.rolling(63, min_periods=42).sum()
        idio_vol_63 = resid.rolling(63, min_periods=42).std() * np.sqrt(252.0)

        neg_lr = lr.where(lr < 0.0, 0.0)
        down_vol_63 = np.sqrt((neg_lr ** 2).rolling(63, min_periods=42).mean()) * np.sqrt(252.0)
        skew_63 = lr.rolling(63, min_periods=42).skew().clip(-5.0, 5.0)

        p = np.exp(lp)
        roll_min_252 = p.rolling(252, min_periods=63).min().replace(0.0, np.nan)
        dist_low = (p / roll_min_252) - 1.0

        ret_63 = lp - lp.shift(63)
        mu63 = ret_63.rolling(126, min_periods=63).mean()
        sd63 = ret_63.rolling(126, min_periods=63).std().replace(0.0, np.nan)
        ret_z63 = ((ret_63 - mu63) / sd63).clip(-5.0, 5.0)

        g["alpha_beta_63d"] = beta63
        g["alpha_beta_126d"] = beta126
        g["alpha_idio_ret_21d"] = idio_ret_21
        g["alpha_idio_ret_63d"] = idio_ret_63
        g["alpha_idio_vol_63d"] = idio_vol_63
        g["alpha_downside_vol_63d"] = down_vol_63
        g["alpha_skew_63d"] = skew_63
        g["alpha_dist_low_252d"] = dist_low
        g["alpha_ret_z_63d"] = ret_z63

        sub = g[g["date"].isin(forecast_dates)]
        parts.append(
            sub[
                [
                    "date",
                    "cik",
                    "alpha_beta_63d",
                    "alpha_beta_126d",
                    "alpha_idio_ret_21d",
                    "alpha_idio_ret_63d",
                    "alpha_idio_vol_63d",
                    "alpha_downside_vol_63d",
                    "alpha_skew_63d",
                    "alpha_dist_low_252d",
                    "alpha_ret_z_63d",
                ]
            ]
        )

    alpha_df = pd.concat(parts, ignore_index=True)
    out = df.merge(alpha_df, on=["date", "cik"], how="left", validate="one_to_one")

    # Same-date sector-relative technical features (strictly causal)
    sec_col = "sic_2digit"
    for src, dst in [
        ("tech_ret_21d", "alpha_sec_rel_ret_21d"),
        ("tech_ret_63d", "alpha_sec_rel_ret_63d"),
        ("tech_vol_63d", "alpha_sec_rel_vol_63d"),
        ("tech_rsi_14", "alpha_sec_rel_rsi_14"),
    ]:
        sec_mean = out.groupby(["date", sec_col])[src].transform("mean")
        out[dst] = (out[src] - sec_mean).fillna(0.0)

    return out


def _make_target(df: pd.DataFrame, mode: str) -> np.ndarray:
    y = df["lab_target_raw"].astype("float64")
    if mode == "date_centered":
        return (y - df.groupby("date")["lab_target_raw"].transform("mean")).to_numpy()
    if mode == "date_sector_centered":
        # Demean within (date, sic_2digit) when group size >= 3, else date mean
        d_mean = df.groupby("date")["lab_target_raw"].transform("mean")
        ds_mean = df.groupby(["date", "sic_2digit"])["lab_target_raw"].transform("mean")
        ds_cnt = df.groupby(["date", "sic_2digit"])["lab_target_raw"].transform("size")
        ref = np.where(ds_cnt >= 3, ds_mean, d_mean)
        return (y - ref).to_numpy()
    if mode == "vol_scaled":
        centered = y - df.groupby("date")["lab_target_raw"].transform("mean")
        vol = df["tech_vol_63d"].clip(lower=0.10, upper=1.50).fillna(0.25)
        return (centered / vol).clip(-3.0, 3.0).to_numpy()
    if mode == "date_rank":
        return (df.groupby("date")["lab_target_raw"].rank(pct=True, method="average") - 0.5).to_numpy()
    raise ValueError(f"Unknown target mode: {mode}")


def _build_tree(kind: str, seed: int) -> Any:
    if kind == "lgb":
        return LGBMRegressor(
            n_estimators=64, max_depth=4, num_leaves=15, learning_rate=0.04,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
            min_child_samples=40, reg_lambda=2.0, random_state=seed,
            n_jobs=4, verbose=-1,
        )
    if kind == "xgb":
        return XGBRegressor(
            n_estimators=64, max_depth=4, learning_rate=0.04,
            subsample=0.8, colsample_bytree=0.75, reg_lambda=2.0,
            random_state=seed, n_jobs=4, verbosity=0,
        )
    if kind == "ridge":
        return Ridge(alpha=500.0)
    raise ValueError(f"Unknown tree kind: {kind}")


def _run_model(
    df: pd.DataFrame,
    splits: list[Any],
    cols: list[str],
    kind: str,
    target_mode: str,
) -> pd.DataFrame:
    X_all = df[cols].to_numpy(dtype="float64")
    y_raw = df["lab_target_raw"].to_numpy(dtype="float64")
    y_tr_all = _make_target(df, target_mode)
    seeds = (42,) if kind == "ridge" else SEEDS

    parts = []
    for sp in splits:
        X_tr, X_va = _fit_preprocess(X_all[sp.train_idx], X_all[sp.val_idx], scale=(kind == "ridge"))
        preds = np.zeros(len(sp.val_idx), dtype="float64")
        for s in seeds:
            if kind == "xgb_rank":
                tr_df = df.iloc[sp.train_idx].copy()
                order = np.argsort(tr_df["date"].to_numpy(), kind="mergesort")
                tr_idx_s = sp.train_idx[order]
                tr_df = df.iloc[tr_idx_s]
                X_tr_r, X_va_r = _fit_preprocess(X_all[tr_idx_s], X_all[sp.val_idx], scale=False)
                ranks = tr_df.groupby("date")["lab_target_raw"].rank(pct=True, method="first")
                y_rel = np.clip(np.floor(ranks.to_numpy() * 10), 0, 9).astype(np.int32)
                groups = tr_df.groupby("date", sort=True).size().to_numpy(dtype=np.int32)
                m = XGBRanker(
                    objective="rank:pairwise", n_estimators=64, max_depth=4,
                    learning_rate=0.04, subsample=0.8, colsample_bytree=0.75,
                    reg_lambda=2.0, random_state=s, n_jobs=4, verbosity=0,
                )
                m.fit(X_tr_r, y_rel, group=groups)
                preds += m.predict(X_va_r)
            else:
                m = _build_tree(kind, s)
                m.fit(X_tr, y_tr_all[sp.train_idx])
                preds += m.predict(X_va)
        preds /= float(len(seeds))
        part = df.iloc[sp.val_idx][["date", "cik", "ticker"]].copy()
        part["fold"] = sp.fold
        part["y_raw"] = y_raw[sp.val_idx]
        part["y_pred"] = preds
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def _zscore(oof: pd.DataFrame) -> np.ndarray:
    g = oof.groupby("date")["y_pred"]
    return ((oof["y_pred"] - g.transform("mean")) / g.transform("std").replace(0.0, np.nan)).fillna(0.0).to_numpy()


def _score(name: str, oof: pd.DataFrame) -> dict[str, Any]:
    ic_s = daily_rank_ic_series(oof, "y_pred")
    mean_ic = float(ic_s.mean())
    std_ic = float(ic_s.std(ddof=1)) if len(ic_s) > 1 else 0.0
    icir = float(mean_ic / std_ic) if std_ic > 0.0 else 0.0
    ls = compute_decile_ls_portfolio(oof, horizon=HORIZON)
    r2_dm = compute_date_demeaned_r2(oof, "y_pred")
    fold_ics = {
        f"fold{int(f)}_ic": float(daily_rank_ic_series(oof[oof["fold"] == f], "y_pred").mean())
        for f in sorted(oof["fold"].unique())
    }
    pos_folds = int(sum(v > 0 for v in fold_ics.values()))
    return {
        "name": name,
        "mean_rank_ic": mean_ic,
        "icir": icir,
        "pos_folds": f"{pos_folds}/3",
        "date_demeaned_r2": r2_dm,
        "ls_net_ret_pct": ls["ls_net_ret_pct"],
        "ls_sharpe": ls["ls_sharpe"],
        "ls_max_dd_pct": ls["ls_max_dd_pct"],
        **fold_ics,
    }


def _run_daily_seq_model(
    df: pd.DataFrame,
    splits: list[Any],
    X_seq_all: np.ndarray,
    cell: str,
    ctx_blocks: tuple[str, ...],
    target_mode: str = "date_rank",
) -> pd.DataFrame:
    y_raw = df["lab_target_raw"].to_numpy(dtype="float64")
    y_tr_all = _make_target(df, target_mode)
    X_ctx_raw = df[select_feature_columns(ctx_blocks)].to_numpy(dtype="float64")

    parts = []
    for sp in splits:
        c_tr, c_va = _fit_ctx_scale(X_ctx_raw[sp.train_idx], X_ctx_raw[sp.val_idx])
        preds = np.zeros(len(sp.val_idx), dtype="float64")
        for s in SEQ_SEEDS:
            preds += _train_predict_daily_seq(
                cell,
                X_seq_all[sp.train_idx],
                X_seq_all[sp.val_idx],
                y_tr_all[sp.train_idx],
                c_tr,
                c_va,
                seed=s,
            )
        preds /= float(len(SEQ_SEEDS))
        part = df.iloc[sp.val_idx][["date", "cik", "ticker"]].copy()
        part["fold"] = sp.fold
        part["y_raw"] = y_raw[sp.val_idx]
        part["y_pred"] = preds
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    torch.set_num_threads(8)
    print("Loading 2012-2022 dev dataset and computing causal alpha v3 features...")
    base_df = load_lab_dataset(horizon=HORIZON, max_date=DEFAULT_DEV_CUTOFF)
    df = _add_causal_alpha_features(base_df)
    splits = make_purged_splits(df, horizon=HORIZON, embargo_sessions=5)
    print(f"Dataset ready: rows={len(df)}, dates={df['date'].nunique()}, folds={len(splits)}")

    cols_tm = select_feature_columns(("technical", "macro"))
    cols_tma = cols_tm + ALPHA_TECH_COLS
    cols_all = cols_tma + select_feature_columns(("fundamental", "interactions"))

    oofs: dict[str, pd.DataFrame] = {}

    # A. Factor upgrade (T+M vs T+M+Alpha)
    oofs["LGB T+M (base)"] = _run_model(df, splits, cols_tm, "lgb", "date_centered")
    oofs["LGB T+M+Alpha (centered)"] = _run_model(df, splits, cols_tma, "lgb", "date_centered")
    oofs["XGB T+M+Alpha (centered)"] = _run_model(df, splits, cols_tma, "xgb", "date_centered")

    # B. Target mode upgrades on T+M+Alpha
    oofs["LGB T+M+Alpha (sector_ctr)"] = _run_model(df, splits, cols_tma, "lgb", "date_sector_centered")
    oofs["LGB T+M+Alpha (vol_scaled)"] = _run_model(df, splits, cols_tma, "lgb", "vol_scaled")
    oofs["LGB T+M+Alpha (date_rank)"] = _run_model(df, splits, cols_tma, "lgb", "date_rank")
    oofs["XGB T+M+Alpha (date_rank)"] = _run_model(df, splits, cols_tma, "xgb", "date_rank")
    oofs["XGB T+M+Alpha (vol_scaled)"] = _run_model(df, splits, cols_tma, "xgb", "vol_scaled")
    oofs["XGB T+M+Alpha (sector_ctr)"] = _run_model(df, splits, cols_tma, "xgb", "date_sector_centered")
    oofs["XGBRanker T+M+Alpha"] = _run_model(df, splits, cols_tma, "xgb_rank", "date_centered")

    # C. Ridge linear factor model on T+M+Alpha (date_rank)
    oofs["Ridge T+M+Alpha (date_rank)"] = _run_model(df, splits, cols_tma, "ridge", "date_rank")

    # D. Full 3-pillar (F+T+M+Alpha+IX) with outlier-resistant date_rank target
    oofs["LGB ALL+Alpha (date_rank)"] = _run_model(df, splits, cols_all, "lgb", "date_rank")
    oofs["XGB ALL+Alpha (date_rank)"] = _run_model(df, splits, cols_all, "xgb", "date_rank")

    # E. Daily 60-session LSTM & GRU with date_rank target
    print("Building 60-session daily price windows for LSTM/GRU...")
    X_seq = _build_daily_windows(df, seq_len=60)
    oofs["LSTM 60g+M (date_rank)"] = _run_daily_seq_model(df, splits, X_seq, "lstm", ("macro",), "date_rank")
    oofs["LSTM 60g+M (centered)"] = _run_daily_seq_model(df, splits, X_seq, "lstm", ("macro",), "date_centered")
    oofs["GRU 60g+F+M (date_rank)"] = _run_daily_seq_model(df, splits, X_seq, "gru", ("fundamental", "macro"), "date_rank")

    # F. Cross-family hybrid ensembles (simple equal/fixed weights — zero tuning!)
    def make_blend(name: str, weights: list[tuple[str, float]]) -> pd.DataFrame:
        ref = oofs[weights[0][0]].copy()
        score_arr = np.zeros(len(ref), dtype="float64")
        for key, w in weights:
            score_arr += w * _zscore(oofs[key])
        ref["y_pred"] = score_arr * 0.02
        return ref

    oofs["HYBRID 1: LGB(rank)+XGB(rank)+LSTM(rank)"] = make_blend(
        "HYBRID 1",
        [
            ("LGB T+M+Alpha (date_rank)", 0.35),
            ("XGB T+M+Alpha (date_rank)", 0.35),
            ("LSTM 60g+M (date_rank)", 0.30),
        ],
    )
    oofs["HYBRID 2: LGB(base)+XGB(vs)+LSTM(ctr)+GRU"] = make_blend(
        "HYBRID 2",
        [
            ("LGB T+M+Alpha (vol_scaled)", 0.30),
            ("XGB T+M+Alpha (vol_scaled)", 0.25),
            ("LSTM 60g+M (centered)", 0.25),
            ("GRU 60g+F+M (date_rank)", 0.20),
        ],
    )
    oofs["HYBRID 3: Tree(ALL)+Tree(TMA)+LSTM+GRU"] = make_blend(
        "HYBRID 3",
        [
            ("LGB T+M+Alpha (date_rank)", 0.25),
            ("XGB T+M+Alpha (date_rank)", 0.20),
            ("LGB ALL+Alpha (date_rank)", 0.20),
            ("LSTM 60g+M (centered)", 0.20),
            ("GRU 60g+F+M (date_rank)", 0.15),
        ],
    )
    oofs["HYBRID 4: 50% Tree(LGB+XGB rank) + 50% Ridge"] = make_blend(
        "HYBRID 4",
        [
            ("LGB T+M+Alpha (date_rank)", 0.25),
            ("XGB T+M+Alpha (date_rank)", 0.25),
            ("Ridge T+M+Alpha (date_rank)", 0.50),
        ],
    )

    rows = [_score(k, v) for k, v in oofs.items()]
    res = pd.DataFrame(rows).sort_values("mean_rank_ic", ascending=False)

    print("\n=== ALPHA V3 RESULTS (63d, 2017-2022 Dev, 69 dates, 20 bps L/S) ===")
    disp = res.copy()
    for c in ("mean_rank_ic", "date_demeaned_r2", "fold1_ic", "fold2_ic", "fold3_ic"):
        disp[c] = disp[c].map(lambda x: f"{x:+.4f}")
    disp["icir"] = disp["icir"].map(lambda x: f"{x:.3f}")
    for c in ("ls_net_ret_pct", "ls_sharpe", "ls_max_dd_pct"):
        disp[c] = disp[c].map(lambda x: f"{x:+.2f}")
    print(disp.to_string(index=False))

    # Pairwise correlation matrix of top families
    corr_keys = [
        "LGB T+M+Alpha (date_rank)",
        "XGB T+M+Alpha (date_rank)",
        "Ridge T+M+Alpha (date_rank)",
        "LSTM 60g+M (centered)",
        "GRU 60g+F+M (date_rank)",
    ]
    z_df = pd.DataFrame({k: _zscore(oofs[k]) for k in corr_keys})
    corr = z_df.corr().round(3)
    print("\n=== INTER-MODEL PREDICTION CORRELATION ===")
    print(corr.to_string())

    LAB_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    res.to_csv(LAB_ARTIFACTS / "alpha_v3_results.csv", index=False)
    corr.to_csv(LAB_ARTIFACTS / "alpha_v3_corr.csv")

    # Save top hybrid OOF for later inspection
    oof_dir = LAB_ARTIFACTS / "oof"
    oof_dir.mkdir(parents=True, exist_ok=True)
    best_name = res.iloc[0]["name"]
    oofs[best_name].to_parquet(oof_dir / "alpha_v3_best.parquet", index=False)
    (LAB_ARTIFACTS / "alpha_v3_meta.json").write_text(
        json.dumps({"best_name": best_name, "best_record": res.iloc[0].to_dict()}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved: {LAB_ARTIFACTS / 'alpha_v3_results.csv'}")


if __name__ == "__main__":
    main()
