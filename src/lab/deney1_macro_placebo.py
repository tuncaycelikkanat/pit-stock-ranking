"""Deney 1 — Makro plasebo, 10-seed kalibrasyonu ve beta/vol/sektor-notr IC.

Implements the exact falsification experiment recommended in the independent
review:
  - Compares ``T``, ``T + M_real``, and ``T + M_placebo`` (macro context
    randomly permuted across dates within each split — destroys true macro
    timing while preserving exact marginal distributions and tree "date ID"
    memorization capacity).
  - Runs 10 seeds on LightGBM and XGBoost (``T`` vs ``T+M`` vs ``T+M_placebo``)
    and 5 seeds on ``LSTM 60g+M (date_rank)`` and ``GRU 60g+F+M (date_rank)``
    to measure genuine seed variance (mean +- std).
  - Reports BOTH raw daily Rank IC AND **beta / vol / sector neutralized IC**
    (residualizing predictions and forward returns within each date against
    ``alpha_beta_63d``, ``tech_vol_63d``, and ``sic_2digit`` dummies).
  - Compares against strengthened baselines: ``12-1 momentum``, ``1m reversal``,
    ``low volatility``, and their equal-weight linear blend.
  - Evaluates the predeclared Deney 1 pass criterion:
      real dIC > 0 AND 90% date-block bootstrap CI lower bound > 0
      AND placebo gain <= 25% of real gain.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from src.lab.alpha_v3 import (
    ALPHA_TECH_COLS,
    _add_causal_alpha_features,
    _build_tree,
    _make_target,
)
from src.lab.daily_seq import (
    _build_daily_windows,
    _fit_ctx_scale,
    _train_predict as _train_predict_daily_seq,
)
from src.lab.features import DEFAULT_DEV_CUTOFF, load_lab_dataset, select_feature_columns
from src.lab.runner import LAB_ARTIFACTS, _fit_preprocess, make_purged_splits

HORIZON = 63
TREE_SEEDS = (42, 102, 202, 302, 402, 502, 602, 702, 802, 902)
SEQ_SEEDS = (42, 102, 202, 302, 402)
BOOT_DRAWS = 2000
BOOT_BLOCK = 3


def _permute_macro_by_date(
    df: pd.DataFrame,
    macro_cols: list[str],
    seed: int,
) -> pd.DataFrame:
    """Permute entire date-level macro rows across dates (preserves date-ID capacity)."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    date_macro = out.groupby("date", sort=True)[macro_cols].first()
    perm_idx = rng.permutation(len(date_macro))
    # Guarantee no trivial identity mapping
    if len(date_macro) > 1 and np.all(perm_idx == np.arange(len(date_macro))):
        perm_idx = np.roll(perm_idx, 1)
    perm_values = date_macro.iloc[perm_idx].copy()
    perm_values.index = date_macro.index
    perm_values = perm_values.reset_index()

    out = out.drop(columns=macro_cols).merge(perm_values, on="date", how="left", validate="many_to_one")
    return out


def _neutralize_series_within_date(day_df: pd.DataFrame, col: str) -> np.ndarray:
    """Residualize ``col`` against beta, vol, and 2-digit SIC dummies inside one date."""
    y = day_df[col].to_numpy(dtype="float64")
    ok = np.isfinite(y)
    if ok.sum() < 20:
        return np.zeros_like(y)

    beta = day_df["alpha_beta_63d"].fillna(1.0).to_numpy(dtype="float64", copy=True)
    vol = day_df["tech_vol_63d"].fillna(0.25).to_numpy(dtype="float64", copy=True)
    # Standardize continuous exposures
    for arr in (beta, vol):
        sd = np.nanstd(arr[ok])
        if sd > 0:
            arr -= np.nanmean(arr[ok])
            arr /= sd

    # Sector dummies (keep only sectors with >= 5 issuers on that date)
    sec = day_df["sic_2digit"].astype(str)
    vc = sec.value_counts()
    keep_sec = vc[vc >= 5].index.tolist()
    dum_cols = [np.ones(len(y), dtype="float64"), beta, vol]
    for s in keep_sec:
        dum_cols.append((sec == s).to_numpy(dtype="float64"))
    X = np.column_stack(dum_cols)

    coef, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None)
    resid = np.zeros_like(y)
    resid[ok] = y[ok] - X[ok] @ coef
    return resid


def _daily_ic(oof: pd.DataFrame, pred_col: str, target_col: str = "y_raw", neutral: bool = False) -> pd.Series:
    ics: dict[pd.Timestamp, float] = {}
    for dt, grp in oof.groupby("date", sort=True):
        if neutral:
            p = _neutralize_series_within_date(grp, pred_col)
            y = _neutralize_series_within_date(grp, target_col)
        else:
            p = grp[pred_col].to_numpy(dtype="float64")
            y = grp[target_col].to_numpy(dtype="float64")
        ok = np.isfinite(p) & np.isfinite(y)
        p, y = p[ok], y[ok]
        if len(p) < 20 or np.std(p) == 0.0 or np.std(y) == 0.0:
            ics[pd.Timestamp(dt)] = 0.0
            continue
        rho = spearmanr(p, y).statistic
        ics[pd.Timestamp(dt)] = float(rho) if np.isfinite(rho) else 0.0
    return pd.Series(ics).sort_index()


def _block_ci90(diff: np.ndarray, seed: int = 12345) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(diff)
    n_blocks = int(np.ceil(n / BOOT_BLOCK))
    draws = [
        float(np.mean(diff[np.concatenate([np.arange(s, s + BOOT_BLOCK) % n for s in rng.integers(0, n, size=n_blocks)])[:n]]))
        for _ in range(BOOT_DRAWS)
    ]
    return float(np.quantile(draws, 0.05)), float(np.quantile(draws, 0.95))


def _eval_tree_arm(
    df: pd.DataFrame,
    splits: list[Any],
    cols: list[str],
    kind: str,
    target_mode: str,
    macro_cols: list[str] | None = None,
    permute_macro: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run 10 seeds; return seed-ensemble OOF + per-seed IC stats."""
    y_raw = df["lab_target_raw"].to_numpy(dtype="float64")
    y_tr_all = _make_target(df, target_mode)

    seed_raw_ics = []
    seed_neut_ics = []
    ens_preds = np.zeros(len(df), dtype="float64")
    val_mask_all = np.zeros(len(df), dtype=bool)
    fold_ids = np.zeros(len(df), dtype=np.int32)

    for s in TREE_SEEDS:
        if permute_macro and macro_cols:
            df_use = _permute_macro_by_date(df, macro_cols, seed=s + 9000)
        else:
            df_use = df
        X_all = df_use[cols].to_numpy(dtype="float64")
        preds_s = np.zeros(len(df), dtype="float64")

        for sp in splits:
            X_tr, X_va = _fit_preprocess(X_all[sp.train_idx], X_all[sp.val_idx], scale=False)
            m = _build_tree(kind, s)
            m.fit(X_tr, y_tr_all[sp.train_idx])
            p_va = m.predict(X_va)
            preds_s[sp.val_idx] = p_va
            ens_preds[sp.val_idx] += p_va
            val_mask_all[sp.val_idx] = True
            fold_ids[sp.val_idx] = sp.fold

        sub = df.loc[val_mask_all, ["date", "cik", "sic_2digit", "alpha_beta_63d", "tech_vol_63d"]].copy()
        sub["y_raw"] = y_raw[val_mask_all]
        sub["y_pred"] = preds_s[val_mask_all]
        seed_raw_ics.append(float(_daily_ic(sub, "y_pred", neutral=False).mean()))
        seed_neut_ics.append(float(_daily_ic(sub, "y_pred", neutral=True).mean()))

    ens_preds /= float(len(TREE_SEEDS))
    oof = df.loc[val_mask_all, ["date", "cik", "sic_2digit", "alpha_beta_63d", "tech_vol_63d"]].copy()
    oof["fold"] = fold_ids[val_mask_all]
    oof["y_raw"] = y_raw[val_mask_all]
    oof["y_pred"] = ens_preds[val_mask_all]

    raw_s = _daily_ic(oof, "y_pred", neutral=False)
    neut_s = _daily_ic(oof, "y_pred", neutral=True)
    stats = {
        "ens_raw_ic": float(raw_s.mean()),
        "ens_neut_ic": float(neut_s.mean()),
        "ens_raw_icir": float(raw_s.mean() / raw_s.std(ddof=1)),
        "ens_neut_icir": float(neut_s.mean() / neut_s.std(ddof=1)),
        "seed_raw_mean": float(np.mean(seed_raw_ics)),
        "seed_raw_std": float(np.std(seed_raw_ics, ddof=1)),
        "seed_neut_mean": float(np.mean(seed_neut_ics)),
        "seed_neut_std": float(np.std(seed_neut_ics, ddof=1)),
    }
    return oof, stats


def _eval_seq_arm(
    df: pd.DataFrame,
    splits: list[Any],
    X_seq: np.ndarray,
    cell: str,
    ctx_blocks: tuple[str, ...],
    target_mode: str,
    permute_macro: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    macro_cols = select_feature_columns(("macro",))
    ctx_cols = select_feature_columns(ctx_blocks)
    y_raw = df["lab_target_raw"].to_numpy(dtype="float64")
    y_tr_all = _make_target(df, target_mode)

    seed_raw_ics = []
    seed_neut_ics = []
    ens_preds = np.zeros(len(df), dtype="float64")
    val_mask_all = np.zeros(len(df), dtype=bool)
    fold_ids = np.zeros(len(df), dtype=np.int32)

    for s in SEQ_SEEDS:
        df_use = _permute_macro_by_date(df, macro_cols, seed=s + 7000) if permute_macro else df
        X_ctx_all = df_use[ctx_cols].to_numpy(dtype="float64")
        preds_s = np.zeros(len(df), dtype="float64")
        for sp in splits:
            c_tr, c_va = _fit_ctx_scale(X_ctx_all[sp.train_idx], X_ctx_all[sp.val_idx])
            p_va = _train_predict_daily_seq(
                cell,
                X_seq[sp.train_idx],
                X_seq[sp.val_idx],
                y_tr_all[sp.train_idx],
                c_tr,
                c_va,
                seed=s,
            )
            preds_s[sp.val_idx] = p_va
            ens_preds[sp.val_idx] += p_va
            val_mask_all[sp.val_idx] = True
            fold_ids[sp.val_idx] = sp.fold

        sub = df.loc[val_mask_all, ["date", "cik", "sic_2digit", "alpha_beta_63d", "tech_vol_63d"]].copy()
        sub["y_raw"] = y_raw[val_mask_all]
        sub["y_pred"] = preds_s[val_mask_all]
        seed_raw_ics.append(float(_daily_ic(sub, "y_pred", neutral=False).mean()))
        seed_neut_ics.append(float(_daily_ic(sub, "y_pred", neutral=True).mean()))

    ens_preds /= float(len(SEQ_SEEDS))
    oof = df.loc[val_mask_all, ["date", "cik", "sic_2digit", "alpha_beta_63d", "tech_vol_63d"]].copy()
    oof["fold"] = fold_ids[val_mask_all]
    oof["y_raw"] = y_raw[val_mask_all]
    oof["y_pred"] = ens_preds[val_mask_all]

    raw_s = _daily_ic(oof, "y_pred", neutral=False)
    neut_s = _daily_ic(oof, "y_pred", neutral=True)
    stats = {
        "ens_raw_ic": float(raw_s.mean()),
        "ens_neut_ic": float(neut_s.mean()),
        "ens_raw_icir": float(raw_s.mean() / raw_s.std(ddof=1)),
        "ens_neut_icir": float(neut_s.mean() / neut_s.std(ddof=1)),
        "seed_raw_mean": float(np.mean(seed_raw_ics)),
        "seed_raw_std": float(np.std(seed_raw_ics, ddof=1)),
        "seed_neut_mean": float(np.mean(seed_neut_ics)),
        "seed_neut_std": float(np.std(seed_neut_ics, ddof=1)),
    }
    return oof, stats


def _paired_test(label: str, oof_base: pd.DataFrame, oof_real: pd.DataFrame, oof_plac: pd.DataFrame) -> dict[str, Any]:
    out = {"comparison": label}
    for mode, neutral in (("raw", False), ("neut", True)):
        ic_b = _daily_ic(oof_base, "y_pred", neutral=neutral)
        ic_r = _daily_ic(oof_real, "y_pred", neutral=neutral)
        ic_p = _daily_ic(oof_plac, "y_pred", neutral=neutral)
        d_real = (ic_r - ic_b).to_numpy()
        d_plac = (ic_p - ic_b).to_numpy()
        lo, hi = _block_ci90(d_real)
        gain_real = float(np.mean(d_real))
        gain_plac = float(np.mean(d_plac))
        plac_ratio = (gain_plac / gain_real) if gain_real > 0 else float("nan")
        passed = bool(gain_real > 0 and lo > 0 and gain_plac <= 0.25 * gain_real)
        out[mode] = {
            "base_ic": float(ic_b.mean()),
            "real_ic": float(ic_r.mean()),
            "plac_ic": float(ic_p.mean()),
            "delta_real": gain_real,
            "delta_real_ci90": [lo, hi],
            "delta_placebo": gain_plac,
            "placebo_ratio": plac_ratio,
            "passes_deney1": passed,
        }
    return out


def main() -> None:
    torch.set_num_threads(8)
    print("Loading 2012-2022 dev dataset with alpha_v3 factors...")
    base_df = load_lab_dataset(horizon=HORIZON, max_date=DEFAULT_DEV_CUTOFF)
    df = _add_causal_alpha_features(base_df)
    splits = make_purged_splits(df, horizon=HORIZON, embargo_sessions=5)

    cols_t = select_feature_columns(("technical",)) + ALPHA_TECH_COLS
    cols_m = select_feature_columns(("macro",))
    cols_tm = cols_t + cols_m

    # Strengthened baselines on the exact same OOF rows
    val_mask = np.zeros(len(df), dtype=bool)
    for sp in splits:
        val_mask[sp.val_idx] = True
    b_df = df.loc[val_mask, ["date", "cik", "sic_2digit", "alpha_beta_63d", "tech_vol_63d", "tech_mom_12_1", "tech_ret_21d"]].copy()
    b_df["y_raw"] = df.loc[val_mask, "lab_target_raw"].to_numpy()
    b_df["b_mom12_1"] = b_df["tech_mom_12_1"].fillna(0.0)
    b_df["b_rev1m"] = -b_df["tech_ret_21d"].fillna(0.0)
    b_df["b_lowvol"] = -b_df["tech_vol_63d"].fillna(0.25)

    def _zs(c: str) -> pd.Series:
        g = b_df.groupby("date")[c]
        return ((b_df[c] - g.transform("mean")) / g.transform("std").replace(0.0, np.nan)).fillna(0.0)

    b_df["b_blend"] = (_zs("b_mom12_1") + _zs("b_rev1m") + _zs("b_lowvol")) / 3.0

    print("\n=== STRENGTHENED BASELINES (2017-2022 Dev, 69 dates) ===")
    baseline_rows = []
    for col, lbl in [
        ("b_mom12_1", "12-1 Momentum"),
        ("b_rev1m", "1m Reversal"),
        ("b_lowvol", "Low Volatility"),
        ("b_blend", "Equal Blend (Mom+Rev+LowVol)"),
    ]:
        r_ic = float(_daily_ic(b_df, col, neutral=False).mean())
        n_ic = float(_daily_ic(b_df, col, neutral=True).mean())
        baseline_rows.append({"baseline": lbl, "raw_ic": r_ic, "neut_ic": n_ic})
        print(f"  {lbl:30s} | Raw IC={r_ic:+.4f} | Beta/Vol/Sec-Neut IC={n_ic:+.4f}")

    # 1. LightGBM (vol_scaled) — 10 seeds
    print("\nRunning 10-seed LGB (vol_scaled): T vs T+M vs T+M_placebo...")
    oof_lgb_t, st_lgb_t = _eval_tree_arm(df, splits, cols_t, "lgb", "vol_scaled")
    oof_lgb_tm, st_lgb_tm = _eval_tree_arm(df, splits, cols_tm, "lgb", "vol_scaled")
    oof_lgb_pl, st_lgb_pl = _eval_tree_arm(df, splits, cols_tm, "lgb", "vol_scaled", cols_m, permute_macro=True)

    # 2. XGBoost (date_rank) — 10 seeds
    print("Running 10-seed XGB (date_rank): T vs T+M vs T+M_placebo...")
    oof_xgb_t, st_xgb_t = _eval_tree_arm(df, splits, cols_t, "xgb", "date_rank")
    oof_xgb_tm, st_xgb_tm = _eval_tree_arm(df, splits, cols_tm, "xgb", "date_rank")
    oof_xgb_pl, st_xgb_pl = _eval_tree_arm(df, splits, cols_tm, "xgb", "date_rank", cols_m, permute_macro=True)

    # 3. Daily 60-session LSTM (date_rank) — 5 seeds
    print("Building 60-session daily windows and running 5-seed LSTM & GRU...")
    X_seq = _build_daily_windows(df, seq_len=60)
    oof_lstm_real, st_lstm_real = _eval_seq_arm(df, splits, X_seq, "lstm", ("macro",), "date_rank", permute_macro=False)
    oof_lstm_plac, st_lstm_plac = _eval_seq_arm(df, splits, X_seq, "lstm", ("macro",), "date_rank", permute_macro=True)
    oof_gru_real, st_gru_real = _eval_seq_arm(df, splits, X_seq, "gru", ("fundamental", "macro"), "date_rank", permute_macro=False)

    arm_summary = pd.DataFrame([
        {"arm": "LGB T (10 seeds)", **st_lgb_t},
        {"arm": "LGB T+M real (10 seeds)", **st_lgb_tm},
        {"arm": "LGB T+M placebo (10 seeds)", **st_lgb_pl},
        {"arm": "XGB T (10 seeds)", **st_xgb_t},
        {"arm": "XGB T+M real (10 seeds)", **st_xgb_tm},
        {"arm": "XGB T+M placebo (10 seeds)", **st_xgb_pl},
        {"arm": "LSTM 60g+M real (5 seeds)", **st_lstm_real},
        {"arm": "LSTM 60g+M placebo (5 seeds)", **st_lstm_plac},
        {"arm": "GRU 60g+F+M real (5 seeds)", **st_gru_real},
    ])

    print("\n=== MULTI-SEED CALIBRATION & NEUTRALIZED IC (2017-2022 Dev) ===")
    disp = arm_summary.copy()
    for c in ("ens_raw_ic", "ens_neut_ic", "seed_raw_mean", "seed_raw_std", "seed_neut_mean", "seed_neut_std"):
        disp[c] = disp[c].map(lambda x: f"{x:+.4f}" if "std" not in c else f"{x:.4f}")
    for c in ("ens_raw_icir", "ens_neut_icir"):
        disp[c] = disp[c].map(lambda x: f"{x:.3f}")
    print(disp.to_string(index=False))

    tests = [
        _paired_test("LGB (vol_scaled): T+M vs T (placebo)", oof_lgb_t, oof_lgb_tm, oof_lgb_pl),
        _paired_test("XGB (date_rank): T+M vs T (placebo)", oof_xgb_t, oof_xgb_tm, oof_xgb_pl),
    ]

    print("\n=== DENEY 1 MACRO PLACEBO FALSIFICATION ===")
    for t in tests:
        print(f"\n[{t['comparison']}]")
        for mode in ("raw", "neut"):
            d = t[mode]
            print(
                f"  {mode.upper():4s}: base={d['base_ic']:+.4f} | real={d['real_ic']:+.4f} (d={d['delta_real']:+.4f}, "
                f"90%CI=[{d['delta_real_ci90'][0]:+.4f}, {d['delta_real_ci90'][1]:+.4f}]) | "
                f"placebo={d['plac_ic']:+.4f} (d={d['delta_placebo']:+.4f}) | "
                f"PASS={d['passes_deney1']}"
            )

    # Also print LSTM real vs placebo paired difference directly
    ic_lr = _daily_ic(oof_lstm_real, "y_pred", neutral=False)
    ic_lp = _daily_ic(oof_lstm_plac, "y_pred", neutral=False)
    ic_lr_n = _daily_ic(oof_lstm_real, "y_pred", neutral=True)
    ic_lp_n = _daily_ic(oof_lstm_plac, "y_pred", neutral=True)
    lo_r, hi_r = _block_ci90((ic_lr - ic_lp).to_numpy())
    lo_n, hi_n = _block_ci90((ic_lr_n - ic_lp_n).to_numpy())
    print("\n[LSTM 60g+M: Real Macro vs Permuted Macro Placebo]")
    print(f"  RAW : real={ic_lr.mean():+.4f} vs plac={ic_lp.mean():+.4f} | d={float((ic_lr-ic_lp).mean()):+.4f} 90%CI=[{lo_r:+.4f}, {hi_r:+.4f}]")
    print(f"  NEUT: real={ic_lr_n.mean():+.4f} vs plac={ic_lp_n.mean():+.4f} | d={float((ic_lr_n-ic_lp_n).mean()):+.4f} 90%CI=[{lo_n:+.4f}, {hi_n:+.4f}]")

    LAB_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    arm_summary.to_csv(LAB_ARTIFACTS / "deney1_summary.csv", index=False)
    (LAB_ARTIFACTS / "deney1_report.json").write_text(
        json.dumps(
            {
                "baselines": baseline_rows,
                "arms": arm_summary.to_dict(orient="records"),
                "placebo_tests": tests,
                "lstm_real_vs_placebo": {
                    "raw_diff": float((ic_lr - ic_lp).mean()),
                    "raw_ci90": [lo_r, hi_r],
                    "neut_diff": float((ic_lr_n - ic_lp_n).mean()),
                    "neut_ci90": [lo_n, hi_n],
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved: {LAB_ARTIFACTS / 'deney1_report.json'}")


if __name__ == "__main__":
    main()
