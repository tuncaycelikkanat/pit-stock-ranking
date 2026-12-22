"""One-time, locked 2023-2025 verification for the alpha_v3 hybrid architecture.

Strictly isolates training data to pre-2023 (``date < 2023-01-01``,
``lab_target_date < 2023-01-01``, and >= 68 business days before the first
2023 forecast date). Causal price features for 2023-2025 test rows use ONLY
daily prices strictly before each row's forecast date (<= t - 1).

Locks ``attempt.json`` BEFORE touching 2023-2025 targets and freezes
``predictions.parquet`` (SHA-256) BEFORE scoring.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.lab.alpha_v3 import (
    ALPHA_TECH_COLS,
    _build_tree,
    _make_target,
)
from src.lab.daily_seq import (
    _fit_ctx_scale,
    _train_predict as _train_predict_daily_seq,
)
from src.lab.features import (
    PRICES_PATH,
    load_lab_dataset,
    select_feature_columns,
)
from src.lab.runner import (
    _fit_preprocess,
    compute_date_demeaned_r2,
    compute_decile_ls_portfolio,
    daily_rank_ic_series,
)

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "artifacts" / "lab" / "alpha_v3_verify_2023_2025"
ATTEMPT_PATH = OUT_DIR / "attempt.json"

HORIZON = 63
EMBARGO = 5
CUTOFF = "2023-01-01"
SEEDS = (42, 102, 202)
SEQ_SEEDS = (42, 102)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _add_causal_alpha_features_full(df: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal alpha_v3 factors across full 2012-2025 calendar (<= t - 1)."""
    prices = pd.read_parquet(PRICES_PATH, columns=["date", "cik", "adj_close"])
    prices["date"] = pd.to_datetime(prices["date"]).dt.normalize()
    prices["cik"] = prices["cik"].astype(str)
    prices = prices.sort_values(["cik", "date"])

    prices["adj_clean"] = pd.to_numeric(prices["adj_close"], errors="coerce")
    prices.loc[prices["adj_clean"] <= 0.0, "adj_clean"] = np.nan
    prices["log_p"] = np.log(prices["adj_clean"])
    prices["lr"] = prices.groupby("cik")["log_p"].diff().clip(-0.3, 0.3)

    mkt_lr = prices.groupby("date")["lr"].mean().rename("mkt_lr")
    prices = prices.merge(mkt_lr, on="date", how="left")

    forecast_dates = set(df["date"].unique())
    parts: list[pd.DataFrame] = []

    for _cik, grp in prices.groupby("cik", sort=False):
        g = grp.sort_values("date").copy()
        lr = g["lr"].shift(1)
        mlr = g["mkt_lr"].shift(1)
        lp = g["log_p"].shift(1)

        var_m63 = mlr.rolling(63, min_periods=42).var().replace(0.0, np.nan)
        beta63 = (lr.rolling(63, min_periods=42).cov(mlr) / var_m63).clip(-2.0, 4.0)

        var_m126 = mlr.rolling(126, min_periods=63).var().replace(0.0, np.nan)
        beta126 = (lr.rolling(126, min_periods=63).cov(mlr) / var_m126).clip(-2.0, 4.0)

        resid = lr - beta63 * mlr
        g["alpha_beta_63d"] = beta63
        g["alpha_beta_126d"] = beta126
        g["alpha_idio_ret_21d"] = resid.rolling(21, min_periods=15).sum()
        g["alpha_idio_ret_63d"] = resid.rolling(63, min_periods=42).sum()
        g["alpha_idio_vol_63d"] = resid.rolling(63, min_periods=42).std() * np.sqrt(252.0)

        neg_lr = lr.where(lr < 0.0, 0.0)
        g["alpha_downside_vol_63d"] = np.sqrt((neg_lr ** 2).rolling(63, min_periods=42).mean()) * np.sqrt(252.0)
        g["alpha_skew_63d"] = lr.rolling(63, min_periods=42).skew().clip(-5.0, 5.0)

        p = np.exp(lp)
        roll_min_252 = p.rolling(252, min_periods=63).min().replace(0.0, np.nan)
        g["alpha_dist_low_252d"] = (p / roll_min_252) - 1.0

        ret_63 = lp - lp.shift(63)
        mu63 = ret_63.rolling(126, min_periods=63).mean()
        sd63 = ret_63.rolling(126, min_periods=63).std().replace(0.0, np.nan)
        g["alpha_ret_z_63d"] = ((ret_63 - mu63) / sd63).clip(-5.0, 5.0)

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

    for src, dst in [
        ("tech_ret_21d", "alpha_sec_rel_ret_21d"),
        ("tech_ret_63d", "alpha_sec_rel_ret_63d"),
        ("tech_vol_63d", "alpha_sec_rel_vol_63d"),
        ("tech_rsi_14", "alpha_sec_rel_rsi_14"),
    ]:
        sec_mean = out.groupby(["date", "sic_2digit"])[src].transform("mean")
        out[dst] = (out[src] - sec_mean).fillna(0.0)
    return out


def _build_daily_windows_full(df: pd.DataFrame, seq_len: int = 60) -> np.ndarray:
    """Strictly causal (N, 60, 3) daily price arrays across full calendar (<= t - 1)."""
    prices = pd.read_parquet(PRICES_PATH, columns=["date", "cik", "adj_close"])
    prices["date"] = pd.to_datetime(prices["date"]).dt.normalize()
    prices["cik"] = prices["cik"].astype(str)
    prices = prices.sort_values(["cik", "date"])

    per_cik: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for cik, grp in prices.groupby("cik", sort=False):
        dts = grp["date"].to_numpy()
        adj = pd.to_numeric(grp["adj_close"], errors="coerce").to_numpy(dtype="float64")
        adj = np.where(adj > 0.0, adj, np.nan)
        log_p = np.log(adj)
        lr = np.zeros_like(log_p)
        lr[1:] = np.clip(log_p[1:] - log_p[:-1], -0.3, 0.3)
        lr[~np.isfinite(lr)] = 0.0
        vol10 = pd.Series(lr).rolling(10, min_periods=5).std().fillna(0.0).to_numpy(dtype="float64")
        per_cik[str(cik)] = (dts, log_p, lr, vol10)

    n = len(df)
    X_seq = np.zeros((n, seq_len, 3), dtype="float32")
    df_dates = df["date"].to_numpy()
    df_ciks = df["cik"].astype(str).to_numpy()

    for i in range(n):
        pack = per_cik.get(df_ciks[i])
        if pack is None:
            continue
        dts, log_p, lr, vol10 = pack
        end_idx = int(np.searchsorted(dts, df_dates[i], side="left"))
        if end_idx <= 0:
            continue
        start_idx = max(0, end_idx - seq_len)
        w_lr = lr[start_idx:end_idx]
        w_lp = log_p[start_idx:end_idx]
        w_vol = vol10[start_idx:end_idx]
        anchor = w_lp[-1] if np.isfinite(w_lp[-1]) else 0.0
        w_rel = np.where(np.isfinite(w_lp), np.clip(w_lp - anchor, -2.0, 2.0), 0.0)
        offset = seq_len - len(w_lr)
        X_seq[i, offset:, 0] = w_lr.astype("float32") * 20.0
        X_seq[i, offset:, 1] = w_rel.astype("float32") * 5.0
        X_seq[i, offset:, 2] = w_vol.astype("float32") * 30.0
    return X_seq


def _zscore_by_date(arr: np.ndarray, dates: pd.Series) -> np.ndarray:
    s = pd.Series(arr)
    g = s.groupby(dates.to_numpy())
    return ((s - g.transform("mean")) / g.transform("std").replace(0.0, np.nan)).fillna(0.0).to_numpy()


def _score(name: str, eval_df: pd.DataFrame, pred_col: str) -> dict[str, Any]:
    tmp = eval_df[["date", "cik", "y_raw"]].copy()
    tmp["y_pred"] = eval_df[pred_col].to_numpy(dtype="float64")
    ic_s = daily_rank_ic_series(tmp, "y_pred")
    mean_ic = float(ic_s.mean())
    std_ic = float(ic_s.std(ddof=1)) if len(ic_s) > 1 else 0.0
    icir = float(mean_ic / std_ic) if std_ic > 0.0 else 0.0

    rng = np.random.default_rng(60132)
    vals = ic_s.to_numpy(dtype="float64")
    n = len(vals)
    block = 3
    n_blocks = int(np.ceil(n / block))
    bs = [
        float(np.mean(vals[np.concatenate([np.arange(s, s + block) % n for s in rng.integers(0, n, size=n_blocks)])[:n]]))
        for _ in range(2000)
    ]
    ci_lo, ci_hi = float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))
    ls = compute_decile_ls_portfolio(tmp, horizon=HORIZON)
    r2_dm = compute_date_demeaned_r2(tmp, "y_pred")

    by_year = {
        f"ic_{int(yr)}": float(daily_rank_ic_series(grp, "y_pred").mean())
        for yr, grp in tmp.groupby(tmp["date"].dt.year)
    }
    pos_yrs = int(sum(v > 0 for v in by_year.values()))
    return {
        "name": name,
        "mean_rank_ic": mean_ic,
        "ci95_lo": ci_lo,
        "ci95_hi": ci_hi,
        "icir": icir,
        "pos_years": f"{pos_yrs}/3",
        "date_demeaned_r2": r2_dm,
        **ls,
        **by_year,
    }


def main() -> None:
    torch.set_num_threads(8)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if ATTEMPT_PATH.exists():
        raise SystemExit(f"alpha_v3 verification already locked at {ATTEMPT_PATH}. Refusing to re-run.")

    with ATTEMPT_PATH.open("x", encoding="utf-8") as fh:
        json.dump(
            {
                "claimed_at_utc": datetime.now(timezone.utc).isoformat(),
                "protocol": "alpha_v3_verify_2023_2025",
                "seeds": list(SEEDS),
                "seq_seeds": list(SEQ_SEEDS),
            },
            fh,
            indent=2,
        )

    print("Loading full causal dataset and separating purged pre-2023 train vs 2023-2025 test...")
    base_df = load_lab_dataset(horizon=HORIZON, max_date=None)
    df = _add_causal_alpha_features_full(base_df)
    cutoff_ts = pd.Timestamp(CUTOFF).normalize()

    test_df = df[df["date"] >= cutoff_ts].copy().sort_values(["date", "cik"]).reset_index(drop=True)
    first_test_date = test_df["date"].min()
    embargo_ts = pd.Timestamp(np.busday_offset(first_test_date.date(), -EMBARGO, roll="backward"))
    forecast_ts = pd.Timestamp(np.busday_offset(first_test_date.date(), -(HORIZON + EMBARGO), roll="backward"))

    train_df = df[
        (df["date"] <= forecast_ts)
        & (df["lab_target_date"] <= embargo_ts)
        & (df["date"] < cutoff_ts)
        & (df["lab_target_date"] < cutoff_ts)
    ].copy().sort_values(["date", "cik"]).reset_index(drop=True)

    gap_bdays = int(np.busday_count(train_df["date"].max().date(), first_test_date.date()))
    assert gap_bdays >= HORIZON + EMBARGO
    assert train_df["lab_target_date"].max() < first_test_date

    cols_tma = select_feature_columns(("technical", "macro")) + ALPHA_TECH_COLS
    cols_all = cols_tma + select_feature_columns(("fundamental", "interactions"))

    def fit_pred_tree(cols: list[str], kind: str, target_mode: str) -> np.ndarray:
        X_tr, X_te = _fit_preprocess(
            train_df[cols].to_numpy(dtype="float64"),
            test_df[cols].to_numpy(dtype="float64"),
            scale=(kind == "ridge"),
        )
        y_tr = _make_target(train_df, target_mode)
        out = np.zeros(len(test_df), dtype="float64")
        for s in SEEDS:
            m = _build_tree(kind, s)
            m.fit(X_tr, y_tr)
            out += m.predict(X_te)
        return out / float(len(SEEDS))

    print("Training tree models strictly on pre-2023...")
    p_lgb_vs = fit_pred_tree(cols_tma, "lgb", "vol_scaled")
    p_lgb_rank = fit_pred_tree(cols_tma, "lgb", "date_rank")
    p_xgb_rank = fit_pred_tree(cols_tma, "xgb", "date_rank")
    p_lgb_all_rank = fit_pred_tree(cols_all, "lgb", "date_rank")

    print("Building 60-session daily causal windows and training LSTM/GRU strictly on pre-2023...")
    X_seq_tr = _build_daily_windows_full(train_df, seq_len=60)
    X_seq_te = _build_daily_windows_full(test_df, seq_len=60)

    def fit_pred_seq(cell: str, ctx_blocks: tuple[str, ...], target_mode: str) -> np.ndarray:
        ctx_cols = select_feature_columns(ctx_blocks)
        c_tr, c_te = _fit_ctx_scale(
            train_df[ctx_cols].to_numpy(dtype="float64"),
            test_df[ctx_cols].to_numpy(dtype="float64"),
        )
        y_tr = _make_target(train_df, target_mode)
        out = np.zeros(len(test_df), dtype="float64")
        for s in SEQ_SEEDS:
            out += _train_predict_daily_seq(cell, X_seq_tr, X_seq_te, y_tr, c_tr, c_te, seed=s)
        return out / float(len(SEQ_SEEDS))

    p_lstm_rank = fit_pred_seq("lstm", ("macro",), "date_rank")
    p_lstm_ctr = fit_pred_seq("lstm", ("macro",), "date_centered")
    p_gru_rank = fit_pred_seq("gru", ("fundamental", "macro"), "date_rank")

    # Freeze predictions BEFORE scoring
    preds_df = test_df[["date", "lab_target_date", "cik", "ticker"]].copy()
    preds_df["p_lgb_vs"] = p_lgb_vs
    preds_df["p_lgb_rank"] = p_lgb_rank
    preds_df["p_xgb_rank"] = p_xgb_rank
    preds_df["p_lgb_all_rank"] = p_lgb_all_rank
    preds_df["p_lstm_rank"] = p_lstm_rank
    preds_df["p_lstm_ctr"] = p_lstm_ctr
    preds_df["p_gru_rank"] = p_gru_rank

    dts = preds_df["date"]
    z_lgb_vs = _zscore_by_date(p_lgb_vs, dts)
    z_lgb_rank = _zscore_by_date(p_lgb_rank, dts)
    z_xgb_rank = _zscore_by_date(p_xgb_rank, dts)
    z_lgb_all_rank = _zscore_by_date(p_lgb_all_rank, dts)
    z_lstm_rank = _zscore_by_date(p_lstm_rank, dts)
    z_lstm_ctr = _zscore_by_date(p_lstm_ctr, dts)
    z_gru_rank = _zscore_by_date(p_gru_rank, dts)

    preds_df["p_hybrid1"] = (0.35 * z_lgb_rank + 0.35 * z_xgb_rank + 0.30 * z_lstm_rank) * 0.02
    preds_df["p_hybrid3"] = (
        0.25 * z_lgb_rank + 0.20 * z_xgb_rank + 0.20 * z_lgb_all_rank
        + 0.20 * z_lstm_ctr + 0.15 * z_gru_rank
    ) * 0.02
    preds_df["p_ultimate"] = (0.40 * z_lgb_vs + 0.35 * z_lstm_ctr + 0.25 * z_gru_rank) * 0.02

    # Simple baselines
    val_parts = []
    for col in ("ep", "bp", "sp", "fcfp"):
        g = test_df.groupby("date")[col]
        z = ((test_df[col] - g.transform("mean")) / g.transform("std").replace(0.0, np.nan)).fillna(0.0)
        val_parts.append(z)
    preds_df["p_val_base"] = (sum(val_parts) / 4.0).to_numpy(dtype="float64") * 0.02
    preds_df["p_mom_base"] = test_df["tech_ret_63d"].fillna(0.0).to_numpy(dtype="float64")

    pred_path = OUT_DIR / "predictions.parquet"
    preds_df.to_parquet(pred_path, index=False)
    pred_sha = _sha256_file(pred_path)

    # Score against realized 2023-2025 outcomes
    eval_df = preds_df.copy()
    eval_df["y_raw"] = test_df["lab_target_raw"].to_numpy(dtype="float64")

    results = [
        _score("LGB T+M+Alpha (vol_scaled)", eval_df, "p_lgb_vs"),
        _score("HYBRID 1: LGB(r)+XGB(r)+LSTM(r)", eval_df, "p_hybrid1"),
        _score("HYBRID 3: Tree(ALL+TMA)+LSTM+GRU", eval_df, "p_hybrid3"),
        _score("ULTIMATE: LGB(vs)+LSTM(c)+GRU(r)", eval_df, "p_ultimate"),
        _score("LSTM 60g+M (centered)", eval_df, "p_lstm_ctr"),
        _score("LSTM 60g+M (date_rank)", eval_df, "p_lstm_rank"),
        _score("GRU 60g+F+M (date_rank)", eval_df, "p_gru_rank"),
        _score("LGB T+M+Alpha (date_rank)", eval_df, "p_lgb_rank"),
        _score("XGB T+M+Alpha (date_rank)", eval_df, "p_xgb_rank"),
        _score("LGB ALL+Alpha (date_rank)", eval_df, "p_lgb_all_rank"),
        _score("Baseline: Valuation", eval_df, "p_val_base"),
        _score("Baseline: Momentum (63d)", eval_df, "p_mom_base"),
    ]
    res_df = pd.DataFrame(results).sort_values("mean_rank_ic", ascending=False)

    print(f"\n=== ALPHA V3 LOCKED 2023-2025 VERIFICATION ===")
    print(
        f"Train: rows={len(train_df)}, last_forecast={train_df['date'].max().date()}, "
        f"last_target={train_df['lab_target_date'].max().date()}, gap={gap_bdays} bdays"
    )
    print(
        f"Test:  rows={len(eval_df)}, dates={eval_df['date'].nunique()}, "
        f"range={eval_df['date'].min().date()} -> {eval_df['date'].max().date()} "
        f"| predictions_sha256={pred_sha[:16]}...\n"
    )

    cols_show = [
        "name",
        "mean_rank_ic",
        "ci95_lo",
        "ci95_hi",
        "icir",
        "pos_years",
        "ls_net_ret_pct",
        "ls_sharpe",
        "ls_max_dd_pct",
        "ic_2023",
        "ic_2024",
        "ic_2025",
    ]
    disp = res_df[cols_show].copy()
    for c in ("mean_rank_ic", "ci95_lo", "ci95_hi", "ic_2023", "ic_2024", "ic_2025"):
        disp[c] = disp[c].map(lambda x: f"{x:+.4f}")
    disp["icir"] = disp["icir"].map(lambda x: f"{x:.3f}")
    for c in ("ls_net_ret_pct", "ls_sharpe", "ls_max_dd_pct"):
        disp[c] = disp[c].map(lambda x: f"{x:+.2f}")
    print(disp.to_string(index=False))

    report = {
        "protocol": "alpha_v3_verify_2023_2025",
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "prior_exposure_note": "2023-2025 has prior pilot Ridge exposure and prior lab_holdout_2023_2025_v1 evaluation.",
        "predictions_sha256": pred_sha,
        "train_rows": int(len(train_df)),
        "gap_business_days": gap_bdays,
        "test_rows": int(len(eval_df)),
        "test_dates": int(eval_df["date"].nunique()),
        "results": results,
    }
    (OUT_DIR / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    res_df.to_csv(OUT_DIR / "summary.csv", index=False)
    print(f"\nSaved: {OUT_DIR / 'report.json'}")


if __name__ == "__main__":
    main()
