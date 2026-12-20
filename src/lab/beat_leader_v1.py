"""Pre-registered 4-candidate low-DOF tournament to test beating 12-1 Momentum.

Fixed BEFORE running (zero retuning, zero post-hoc additions):
  Leader: 12-1 Momentum (beta/vol/sector-neutral Rank IC)
  Cand 1: Idiosyncratic / Risk-Adjusted 12-1 Momentum (0 params: idio_mom_12_1 / vol_63d)
  Cand 2: Orthogonal Blend: 50% z(12-1 Mom) + 50% z(GRU 60g+F+M date_rank, 5 seeds)
  Cand 3: Low-DOF Ridge (alpha=2000) directly on beta/vol/sector-neutralized returns
  Cand 4: Shallow Residual LGB (depth=2, leaves=4, reg=20, 10 seeds) learning ONLY
          what 12-1 Momentum leaves behind (target = y_neut - beta_mom * z(mom_12_1))

Evaluated strictly on 2017-2022 (69 dates, 3 expanding folds) AND 2023-2025
(33 dates, 84 bday purge gap) = 102 dates total.
Also tests Cand 1 (0-param) on the clean 2012-2016 period (57 dates)!
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge

from src.lab.daily_seq import _fit_ctx_scale, _train_predict as _train_predict_daily_seq
from src.lab.deney1_macro_placebo import _block_ci90, _daily_ic, _neutralize_series_within_date
from src.lab.features import PRICES_PATH, load_lab_dataset, select_feature_columns
from src.lab.runner import LAB_ARTIFACTS, FoldSplit, _fit_preprocess, make_purged_splits
from src.lab.verify_alpha_v3 import _add_causal_alpha_features_full, _build_daily_windows_full

ROOT = Path(__file__).resolve().parents[2]
HORIZON = 63
TREE_SEEDS = (42, 102, 202, 302, 402, 502, 602, 702, 802, 902)
SEQ_SEEDS = (42, 102, 202, 302, 402)

LOW_DOF_COLS = [
    "tech_mom_12_1",
    "tech_ret_21d",
    "tech_vol_63d",
    "alpha_idio_vol_63d",
    "alpha_downside_vol_63d",
    "alpha_idio_ret_63d",
    "bp",
    "roa",
    "fcf_margin",
    "gross_profitability",
    "net_debt_to_assets",
]


def _add_idio_mom_12_1(df: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal 12-1 idiosyncratic (market-beta adjusted) momentum / vol."""
    prices = pd.read_parquet(PRICES_PATH, columns=["date", "cik", "adj_close"])
    prices["date"] = pd.to_datetime(prices["date"]).dt.normalize()
    prices["cik"] = prices["cik"].astype(str)
    prices = prices.sort_values(["cik", "date"])
    prices["adj_c"] = pd.to_numeric(prices["adj_close"], errors="coerce").where(lambda s: s > 0, np.nan)
    prices["lp"] = np.log(prices["adj_c"])
    prices["lr"] = prices.groupby("cik")["lp"].diff().clip(-0.3, 0.3)
    prices = prices.merge(prices.groupby("date")["lr"].mean().rename("mkt_lr"), on="date", how="left")

    date_set = set(df["date"].unique())
    parts = []
    for _cik, grp in prices.groupby("cik", sort=False):
        g = grp.sort_values("date").copy()
        lr = g["lr"].shift(1)
        mlr = g["mkt_lr"].shift(1)
        var_m = mlr.rolling(126, min_periods=63).var().replace(0.0, np.nan)
        beta = (lr.rolling(126, min_periods=63).cov(mlr) / var_m).clip(-2.0, 4.0)
        resid = lr - beta * mlr
        r_252 = resid.rolling(252, min_periods=126).sum()
        r_21 = resid.rolling(21, min_periods=10).sum()
        r_vol = resid.rolling(126, min_periods=63).std().replace(0.0, np.nan) * np.sqrt(252.0)
        g["idio_mom_12_1"] = (r_252 - r_21) / r_vol
        parts.append(g[g["date"].isin(date_set)][["date", "cik", "idio_mom_12_1"]])
    add = pd.concat(parts, ignore_index=True)
    return df.merge(add, on=["date", "cik"], how="left", validate="one_to_one")


def _zscore_by_date(df: pd.DataFrame, col: str) -> np.ndarray:
    g = df.groupby("date")[col]
    return ((df[col] - g.transform("mean")) / g.transform("std").replace(0.0, np.nan)).fillna(0.0).to_numpy(dtype="float64")


def _compute_neutral_targets(df: pd.DataFrame) -> np.ndarray:
    out = np.zeros(len(df), dtype="float64")
    for _dt, idx in df.groupby("date", sort=False).groups.items():
        pos = np.asarray(list(idx))
        grp = df.iloc[pos]
        out[pos] = _neutralize_series_within_date(grp, "lab_target_raw")
    return out


def main() -> None:
    torch.set_num_threads(8)
    print("Loading full 2012-2025 dataset and computing causal idio_mom_12_1...")
    base_df = load_lab_dataset(horizon=HORIZON, max_date=None)
    df = _add_causal_alpha_features_full(base_df)
    df = _add_idio_mom_12_1(df)
    df["y_raw"] = df["lab_target_raw"].to_numpy(dtype="float64")
    df["y_neut"] = _compute_neutral_targets(df)
    df["z_mom"] = _zscore_by_date(df, "tech_mom_12_1")

    # Clean 2012-2016 check for 0-param Candidate 1 (idio_mom_12_1) vs Leader
    df_12_16 = df[(df["date"] >= "2012-01-01") & (df["lab_target_date"] < "2017-01-01")].copy()
    ic_ldr_12 = _daily_ic(df_12_16, "tech_mom_12_1", neutral=True)
    ic_c1_12 = _daily_ic(df_12_16, "idio_mom_12_1", neutral=True)
    print(f"\n[CLEAN 2012-2016 ({len(ic_ldr_12)} dates)] Leader 12-1 Mom: {ic_ldr_12.mean():+.4f} | Cand 1 Idio Mom: {ic_c1_12.mean():+.4f} (d={float((ic_c1_12-ic_ldr_12).mean()):+.4f})")

    # Build 2017-2022 + 2023-2025 splits (102 dates total)
    cutoff_ts = pd.Timestamp("2023-01-01")
    dev_mask = ((df["date"] < cutoff_ts) & (df["lab_target_date"] < cutoff_ts)).to_numpy()
    dev_pos = np.flatnonzero(dev_mask)
    dev_splits_local = make_purged_splits(df.iloc[dev_pos].copy(), horizon=HORIZON, embargo_sessions=5)
    all_splits = [
        (f"F{sp.fold}", dev_pos[sp.train_idx], dev_pos[sp.val_idx]) for sp in dev_splits_local
    ]
    test23_idx = np.flatnonzero((df["date"] >= cutoff_ts).to_numpy())
    first_23 = df.iloc[test23_idx]["date"].min()
    f_cut = pd.Timestamp(np.busday_offset(first_23.date(), -84, roll="backward"))
    train23_idx = np.flatnonzero(((df["date"] <= f_cut) & (df["lab_target_date"] < cutoff_ts)).to_numpy())
    all_splits.append(("2023-25", train23_idx, test23_idx))

    print("Building 60-session daily windows for GRU 60g+F+M (5 seeds)...")
    X_seq_all = _build_daily_windows_full(df, seq_len=60)
    ctx_cols = select_feature_columns(("fundamental", "macro"))
    X_ctx_all = df[ctx_cols].to_numpy(dtype="float64")
    X_ld_all = df[LOW_DOF_COLS].to_numpy(dtype="float64")

    parts = []
    for p_name, tr_idx, va_idx in all_splits:
        # Rank target for GRU
        tr_df = df.iloc[tr_idx]
        y_rank = (tr_df.groupby("date")["lab_target_raw"].rank(pct=True, method="average") - 0.5).to_numpy()
        y_neut_tr = df.iloc[tr_idx]["y_neut"].to_numpy()
        z_mom_tr = df.iloc[tr_idx]["z_mom"].to_numpy()

        # Fit simple linear slope of y_neut on z_mom strictly inside train split
        slope = float(np.dot(z_mom_tr, y_neut_tr) / (np.dot(z_mom_tr, z_mom_tr) + 1e-8))
        y_resid_tr = y_neut_tr - slope * z_mom_tr

        # Candidate 2 component: GRU 60g+F+M (5 seeds)
        c_tr, c_va = _fit_ctx_scale(X_ctx_all[tr_idx], X_ctx_all[va_idx])
        p_gru = np.zeros(len(va_idx), dtype="float64")
        for s in SEQ_SEEDS:
            p_gru += _train_predict_daily_seq("gru", X_seq_all[tr_idx], X_seq_all[va_idx], y_rank, c_tr, c_va, seed=s)
        p_gru /= float(len(SEQ_SEEDS))

        # Candidate 3: Low-DOF Ridge directly on y_neut
        Xl_tr, Xl_va = _fit_preprocess(X_ld_all[tr_idx], X_ld_all[va_idx], scale=True)
        ridge = Ridge(alpha=2000.0)
        ridge.fit(Xl_tr, y_neut_tr)
        p_ridge = ridge.predict(Xl_va)

        # Candidate 4: Shallow Residual LGB on y_resid_tr, added back to slope * z_mom
        Xt_tr, Xt_va = _fit_preprocess(X_ld_all[tr_idx], X_ld_all[va_idx], scale=False)
        p_res = np.zeros(len(va_idx), dtype="float64")
        for s in TREE_SEEDS:
            m = LGBMRegressor(
                n_estimators=40, max_depth=2, num_leaves=4, learning_rate=0.03,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                min_child_samples=80, reg_lambda=20.0, random_state=s,
                n_jobs=4, verbose=-1,
            )
            m.fit(Xt_tr, y_resid_tr)
            p_res += m.predict(Xt_va)
        p_res /= float(len(TREE_SEEDS))
        p_lgb_resid = slope * df.iloc[va_idx]["z_mom"].to_numpy() + p_res

        sub = df.iloc[va_idx][["date", "cik", "sic_2digit", "alpha_beta_63d", "tech_vol_63d", "tech_mom_12_1", "idio_mom_12_1", "y_raw"]].copy()
        sub["period"] = p_name
        sub["p_gru"] = p_gru
        sub["p_ridge"] = p_ridge
        sub["p_lgb_resid"] = p_lgb_resid
        parts.append(sub)

    oof = pd.concat(parts, ignore_index=True)
    # Candidate 2: 50/50 z-score blend of 12-1 Mom + GRU 60g+F+M (zero learned weight!)
    oof["p_blend_mom_gru"] = 0.5 * _zscore_by_date(oof, "tech_mom_12_1") + 0.5 * _zscore_by_date(oof, "p_gru")

    # Correlation between 12-1 Mom and GRU
    corr_mg = float(np.corrcoef(_zscore_by_date(oof, "tech_mom_12_1"), _zscore_by_date(oof, "p_gru"))[0, 1])
    print(f"\nCorrelation(12-1 Mom, GRU 60g+F+M) = {corr_mg:+.3f}")

    cands = [
        ("Leader: 12-1 Momentum", "tech_mom_12_1"),
        ("Cand 1: Idio Mom 12-1/vol", "idio_mom_12_1"),
        ("Cand 2: 50% Mom + 50% GRU", "p_blend_mom_gru"),
        ("Cand 3: Low-DOF Ridge (y_neut)", "p_ridge"),
        ("Cand 4: Shallow Residual LGB", "p_lgb_resid"),
        ("(Ref) GRU 60g+F+M alone", "p_gru"),
    ]

    ic_leader = _daily_ic(oof, "tech_mom_12_1", neutral=True)
    print(f"\n=== 102-DATE TOURNAMENT (2017-2025, BETA/VOL/SECTOR-NEUTRAL IC) ===")
    print(f"{'Aday':31s} | {'17-22':>7s} | {'23-25':>7s} | {'102d':>7s} | {'ICIR':>6s} | {'d vs Ldr':>8s} | {'90% Blok GA':>19s}")
    print("-" * 102)
    results = []
    for lbl, col in cands:
        ic_all = _daily_ic(oof, col, neutral=True)
        ic_17_22 = _daily_ic(oof[oof["period"] != "2023-25"], col, neutral=True)
        ic_23_25 = _daily_ic(oof[oof["period"] == "2023-25"], col, neutral=True)
        diff = (ic_all - ic_leader).to_numpy(dtype="float64")
        lo, hi = _block_ci90(diff)
        icir = float(ic_all.mean() / ic_all.std(ddof=1))
        print(
            f"{lbl:31s} | {ic_17_22.mean():+7.4f} | {ic_23_25.mean():+7.4f} | {ic_all.mean():+7.4f} | "
            f"{icir:+6.3f} | {diff.mean():+8.4f} | [{lo:+.4f}, {hi:+.4f}]"
        )
        results.append({
            "name": lbl,
            "ic_2017_22": float(ic_17_22.mean()),
            "ic_2023_25": float(ic_23_25.mean()),
            "ic_102d": float(ic_all.mean()),
            "icir_102d": icir,
            "delta_vs_leader": float(diff.mean()),
            "ci90": [lo, hi],
            "beats_leader_ci90": bool(lo > 0.0),
        })

    out_path = LAB_ARTIFACTS / "beat_leader_v1_report.json"
    out_path.write_text(
        json.dumps(
            {
                "executed_at_utc": datetime.now(timezone.utc).isoformat(),
                "corr_mom_gru": corr_mg,
                "clean_2012_2016": {
                    "leader_mom_12_1": float(ic_ldr_12.mean()),
                    "cand1_idio_mom_12_1": float(ic_c1_12.mean()),
                },
                "results": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
