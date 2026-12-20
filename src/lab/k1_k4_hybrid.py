"""K1-K4: Pre-registered LGB + GRU(60g+F+M) + 12-1 Momentum hybrid & K4 placebo.

Strictly implements ONLY K1-K4 (no extra arms, no post-hoc tuning):
  - K1: equal-weight rank average of LGB(T+M+Alpha, date_rank, 10s),
        GRU(60g+F+M, date_rank, 10s), and 12-1 Momentum.
  - K2: LGB and GRU trained separately on residual target
        (date_rank(ret63) - beta * date_rank(mom12_1), beta fit on train only);
        equal-weight rank average combined 50/50 with rank(12-1 Momentum).
  - K3: K1 without leader: 0.5 * rank(LGB) + 0.5 * rank(GRU).
  - K4: K1 control where GRU is trained on within-date permuted features
        (30 independent draws, 1 seed each to keep CPU time practical).

Walk-forward expanding splits, embargo = 84 business days.
Selection period: 2017-2022 (69 dates). Single look: 2023-2025 (33 dates).
2026 F+M panel is absent -> explicitly reported as "veri yok" (no filling).
Cost simulator: real one-way turnover (2.0 * to * 20 bps / 10000).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.lab.alpha_v3 import ALPHA_TECH_COLS, _build_tree
from src.lab.daily_seq import _fit_ctx_scale, _train_predict as _train_predict_daily_seq
from src.lab.deney1_macro_placebo import _block_ci90, _daily_ic
from src.lab.ff_alpha_check import FF5_URL, MOM_URL, _download_and_parse_ff, _nw_ols
from src.lab.features import load_lab_dataset, select_feature_columns
from src.lab.runner import LAB_ARTIFACTS, _fit_preprocess, make_purged_splits
from src.lab.verify_alpha_v3 import _add_causal_alpha_features_full, _build_daily_windows_full

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = LAB_ARTIFACTS / "k1_k4_report.json"

HORIZON = 63
EMBARGO_BDAYS = 84
COST_BPS = 20.0
LGB_SEEDS = (42, 102, 202, 302, 402, 502, 602, 702, 802, 902)
GRU_SEEDS = (42, 102, 202, 302, 402, 502, 602, 702, 802, 902)
N_K4_DRAWS = 30


def _pct_rank_by_date(df: pd.DataFrame, col: str) -> np.ndarray:
    return df.groupby("date")[col].rank(pct=True, method="average").to_numpy(dtype="float64")


def _to(prev_w: dict[str, float], curr_w: dict[str, float]) -> float:
    if not prev_w:
        return 1.0
    keys = set(prev_w) | set(curr_w)
    return 0.5 * sum(abs(curr_w.get(k, 0.0) - prev_w.get(k, 0.0)) for k in keys)


def _permute_within_date_2d(X: np.ndarray, dates: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = X.copy()
    for d in np.unique(dates):
        idx = np.flatnonzero(dates == d)
        out[idx] = out[rng.permutation(idx)]
    return out


def _permute_within_date_3d(X: np.ndarray, dates: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = X.copy()
    for d in np.unique(dates):
        idx = np.flatnonzero(dates == d)
        out[idx] = out[rng.permutation(idx)]
    return out


def _eval_portfolio_and_ff(
    oof: pd.DataFrame,
    sig_col: str,
    ff_idx: pd.DataFrame,
) -> dict[str, Any]:
    prev_w: dict[str, float] = {}
    net_rets, tos, ff_rows = [], [], []
    dates = sorted(oof["date"].unique())
    for d in dates:
        day = oof[oof["date"] == d]
        td = pd.Timestamp(day["lab_target_date"].iloc[0])
        ff_win = ff_idx.loc[(ff_idx.index > d) & (ff_idx.index <= td)]
        if len(ff_win) < 40 or len(day) < 25:
            continue
        p = day[sig_col].to_numpy(dtype="float64")
        y_s = np.expm1(day["y_raw"].to_numpy(dtype="float64"))
        ciks = day["cik"].to_numpy()
        q20, q80 = np.quantile(p, [0.20, 0.80])
        lm, sm = p >= q80, p <= q20
        if not lm.any() or not sm.any():
            continue
        w = {**{c: 0.5 / lm.sum() for c in ciks[lm]}, **{c: -0.5 / sm.sum() for c in ciks[sm]}}
        tv = _to(prev_w, w)
        prev_w = w
        gross = 0.5 * float(np.mean(y_s[lm])) - 0.5 * float(np.mean(y_s[sm]))
        net_rets.append(gross - (2.0 * tv * COST_BPS / 10000.0))
        tos.append(tv)
        ff_rows.append([float(np.prod(1.0 + ff_win[fc].to_numpy()) - 1.0) for fc in ("Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom")])

    arr = np.asarray(net_rets, dtype="float64")
    X_ff = np.asarray(ff_rows, dtype="float64")
    nav = np.cumprod(1.0 + arr / 3.0)
    cum = float(nav[-1] - 1.0) * 100.0
    sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    sh = float((np.mean(arr) / sd) * 2.0) if sd > 0 else 0.0
    peak = np.maximum.accumulate(np.concatenate([[1.0], nav]))[1:]
    mdd = float(np.min((nav / peak) - 1.0)) * 100.0
    r4 = _nw_ols(arr, X_ff, ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"], lags=4)
    r8 = _nw_ols(arr, X_ff, ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"], lags=8)
    return {
        "dates": int(len(arr)),
        "avg_to_pct": float(np.mean(tos[1:])) * 100.0 if len(tos) > 1 else 0.0,
        "cum_net_20bps_pct": cum,
        "sharpe": sh,
        "max_dd_pct": mdd,
        "ff5_mom_alpha_ann_pct": r4["alpha_ann_pct"],
        "ff5_mom_nw_t_lag4": r4["alpha_nw_t"],
        "ff5_mom_nw_t_lag8": r8["alpha_nw_t"],
        "ff5_mom_r2": r4["r2"],
    }


def _make_splits(df: pd.DataFrame) -> list[tuple[str, np.ndarray, np.ndarray]]:
    cutoff_ts = pd.Timestamp("2023-01-01")
    dev_mask = ((df["date"] < cutoff_ts) & (df["lab_target_date"] < cutoff_ts)).to_numpy()
    dev_pos = np.flatnonzero(dev_mask)
    dev_df = df.iloc[dev_pos].copy()
    local = make_purged_splits(dev_df, horizon=HORIZON, embargo_sessions=5)
    splits: list[tuple[str, np.ndarray, np.ndarray]] = []
    for sp in local:
        # Enforce exact 84-business-day forecast gap
        f_cut = pd.Timestamp(np.busday_offset(sp.val_start_date.date(), -EMBARGO_BDAYS, roll="backward"))
        tr_sub = dev_pos[sp.train_idx]
        tr_ok = tr_sub[df.iloc[tr_sub]["date"].to_numpy() <= f_cut.to_datetime64()]
        splits.append((f"F{sp.fold}", tr_ok, dev_pos[sp.val_idx]))
    test23 = np.flatnonzero((df["date"] >= cutoff_ts).to_numpy())
    first_23 = df.iloc[test23]["date"].min()
    f_cut23 = pd.Timestamp(np.busday_offset(first_23.date(), -EMBARGO_BDAYS, roll="backward"))
    tr23 = np.flatnonzero(((df["date"] <= f_cut23) & (df["lab_target_date"] < cutoff_ts)).to_numpy())
    splits.append(("2023-25", tr23, test23))
    return splits


def main() -> None:
    torch.set_num_threads(8)
    print("Loading 2012-2025 dataset, 60-session daily windows, and Ken French factors...")
    base = load_lab_dataset(horizon=HORIZON, max_date=None)
    df = _add_causal_alpha_features_full(base)
    df["y_raw"] = df["lab_target_raw"].to_numpy(dtype="float64")
    df["y_date_rank"] = df.groupby("date")["y_raw"].rank(pct=True, method="average") - 0.5
    df["m_date_rank"] = (df.groupby("date")["tech_mom_12_1"].rank(pct=True, method="average") - 0.5).fillna(0.0)

    ff5 = _download_and_parse_ff(FF5_URL, "ff5_daily.zip", ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"])
    mom = _download_and_parse_ff(MOM_URL, "mom_daily.zip", ["Mom"])
    ff_idx = ff5.merge(mom, on="date", how="inner").set_index("date").sort_index()

    splits = _make_splits(df)
    cols_tma = select_feature_columns(("technical", "macro")) + ALPHA_TECH_COLS
    ctx_cols = select_feature_columns(("fundamental", "macro"))

    X_tma = df[cols_tma].to_numpy(dtype="float64")
    X_ctx = df[ctx_cols].to_numpy(dtype="float64")
    X_seq = _build_daily_windows_full(df, seq_len=60)
    y_rank_all = df["y_date_rank"].to_numpy(dtype="float64")
    m_rank_all = df["m_date_rank"].to_numpy(dtype="float64")
    dates_all = df["date"].to_numpy()

    # Collect per-seed GRU ICs for seed std reporting
    gru_seed_preds_all: dict[int, list[np.ndarray]] = {s: [] for s in GRU_SEEDS}
    gru_seed_meta_all: list[pd.DataFrame] = []
    parts = []
    k4_null_draws: list[list[np.ndarray]] = [[] for _ in range(N_K4_DRAWS)]

    for p_name, tr_idx, va_idx in splits:
        print(f"  Running split {p_name} (train={len(tr_idx)}, val={len(va_idx)})...", flush=True)
        y_tr = y_rank_all[tr_idx]
        m_tr = m_rank_all[tr_idx]
        beta_mom = float(np.dot(m_tr, y_tr) / (np.dot(m_tr, m_tr) + 1e-8))
        y_res_tr = y_tr - beta_mom * m_tr

        # LGB (date_rank and residual) - 10 seeds
        Xt_tr, Xt_va = _fit_preprocess(X_tma[tr_idx], X_tma[va_idx], scale=False)
        p_lgb = np.zeros(len(va_idx), dtype="float64")
        p_lgb_res = np.zeros(len(va_idx), dtype="float64")
        for s in LGB_SEEDS:
            m1 = _build_tree("lgb", s)
            m1.fit(Xt_tr, y_tr)
            p_lgb += m1.predict(Xt_va)

            m2 = _build_tree("lgb", s)
            m2.fit(Xt_tr, y_res_tr)
            p_lgb_res += m2.predict(Xt_va)
        p_lgb /= float(len(LGB_SEEDS))
        p_lgb_res /= float(len(LGB_SEEDS))

        # GRU 60g+F+M (date_rank and residual) - 10 seeds
        c_tr, c_va = _fit_ctx_scale(X_ctx[tr_idx], X_ctx[va_idx])
        p_gru = np.zeros(len(va_idx), dtype="float64")
        p_gru_res = np.zeros(len(va_idx), dtype="float64")
        for s in GRU_SEEDS:
            ps = _train_predict_daily_seq("gru", X_seq[tr_idx], X_seq[va_idx], y_tr, c_tr, c_va, seed=s)
            p_gru += ps
            gru_seed_preds_all[s].append(ps)
            p_gru_res += _train_predict_daily_seq("gru", X_seq[tr_idx], X_seq[va_idx], y_res_tr, c_tr, c_va, seed=s)
        p_gru /= float(len(GRU_SEEDS))
        p_gru_res /= float(len(GRU_SEEDS))

        # K4: 30 draws of GRU trained on within-date permuted features (1 seed each)
        d_tr = dates_all[tr_idx]
        for k in range(N_K4_DRAWS):
            rng_k = np.random.default_rng(5000 + k)
            seq_perm = _permute_within_date_3d(X_seq[tr_idx], d_tr, rng_k)
            ctx_perm = _permute_within_date_2d(c_tr, d_tr, rng_k)
            pk = _train_predict_daily_seq("gru", seq_perm, X_seq[va_idx], y_tr, ctx_perm, c_va, seed=42 + k)
            k4_null_draws[k].append(pk)

        sub = df.iloc[va_idx][["date", "lab_target_date", "cik", "sic_2digit", "alpha_beta_63d", "tech_vol_63d", "tech_mom_12_1", "tech_ret_21d", "y_raw"]].copy()
        sub["period"] = p_name
        sub["p_lgb"] = p_lgb
        sub["p_gru"] = p_gru
        sub["p_lgb_res"] = p_lgb_res
        sub["p_gru_res"] = p_gru_res
        parts.append(sub)
        gru_seed_meta_all.append(sub[["date", "cik", "sic_2digit", "alpha_beta_63d", "tech_vol_63d", "y_raw"]].copy())

    oof = pd.concat(parts, ignore_index=True)
    # Build ranks within each date
    r_lgb = _pct_rank_by_date(oof, "p_lgb")
    r_gru = _pct_rank_by_date(oof, "p_gru")
    r_lgb_res = _pct_rank_by_date(oof, "p_lgb_res")
    r_gru_res = _pct_rank_by_date(oof, "p_gru_res")
    r_mom = _pct_rank_by_date(oof, "tech_mom_12_1")

    oof["sig_leader"] = r_mom
    oof["sig_k1"] = (r_lgb + r_gru + r_mom) / 3.0
    oof["sig_k2"] = 0.5 * ((r_lgb_res + r_gru_res) / 2.0) + 0.5 * r_mom
    oof["sig_k3"] = 0.5 * r_lgb + 0.5 * r_gru

    # Arm 2 (Mom+Rev+LowVol) benchmark
    zs = lambda s: ((s - s.groupby(oof["date"]).transform("mean")) / s.groupby(oof["date"]).transform("std").replace(0.0, np.nan)).fillna(0.0)
    oof["sig_mrlv"] = (zs(oof["tech_mom_12_1"].fillna(0.0)) + zs(-oof["tech_ret_21d"].fillna(0.0)) + zs(-oof["tech_vol_63d"].fillna(0.25))) / 3.0

    # GRU seed std across 10 seeds (neutral IC)
    meta_all = pd.concat(gru_seed_meta_all, ignore_index=True)
    seed_ics = []
    for s in GRU_SEEDS:
        meta_all["yp"] = np.concatenate(gru_seed_preds_all[s])
        seed_ics.append(float(_daily_ic(meta_all, "yp", neutral=True).mean()))
    gru_seed_std = float(np.std(seed_ics, ddof=1))

    # K4 (30 draws): compute mean K4 neutral IC per date and overall
    k4_draw_ics_dev, k4_draw_ics_23, k4_draw_ics_all = [], [], []
    k4_daily_matrix = []
    for k in range(N_K4_DRAWS):
        oof["pk"] = np.concatenate(k4_null_draws[k])
        rk = _pct_rank_by_date(oof, "pk")
        oof["sig_k4_k"] = (r_lgb + rk + r_mom) / 3.0
        ic_s = _daily_ic(oof, "sig_k4_k", neutral=True)
        k4_daily_matrix.append(ic_s.to_numpy(dtype="float64"))
        k4_draw_ics_all.append(float(ic_s.mean()))
        k4_draw_ics_dev.append(float(ic_s[ic_s.index < "2023-01-01"].mean()))
        k4_draw_ics_23.append(float(ic_s[ic_s.index >= "2023-01-01"].mean()))
    k4_mean_daily = np.mean(np.vstack(k4_daily_matrix), axis=0)

    def summarize_period(label: str, sub: pd.DataFrame) -> dict[str, Any]:
        ic_ldr = _daily_ic(sub, "sig_leader", neutral=True)
        res_p: dict[str, Any] = {}
        for nm, col in [
            ("Leader_12_1", "sig_leader"),
            ("Mom+Rev+LowVol", "sig_mrlv"),
            ("K1_LGB+GRU+Mom", "sig_k1"),
            ("K2_Resid+Mom", "sig_k2"),
            ("K3_LGB+GRU", "sig_k3"),
        ]:
            ic_s = _daily_ic(sub, col, neutral=True)
            diff = (ic_s - ic_ldr).to_numpy(dtype="float64")
            lo, hi = _block_ci90(diff)
            pf = _eval_portfolio_and_ff(sub, col, ff_idx)
            if nm in ("Leader_12_1", "Mom+Rev+LowVol"):
                lbl = "REF"
            elif lo > 0.0:
                lbl = "KANIT"
            elif diff.mean() > 0.0:
                lbl = "İPUCU"
            else:
                lbl = "GÜRÜLTÜ"
            res_p[nm] = {
                "neutral_ic": float(ic_s.mean()),
                "delta_vs_leader": float(diff.mean()),
                "ci90": [lo, hi],
                "label": lbl,
                **pf,
            }
        return res_p

    out_dev = summarize_period("2017-22", oof[oof["period"] != "2023-25"])
    out_23 = summarize_period("2023-25", oof[oof["period"] == "2023-25"])
    out_all = summarize_period("2017-25", oof)

    # K1 - K4 paired difference (ML contribution test)
    ic_k1_all = _daily_ic(oof, "sig_k1", neutral=True)
    d_k1_k4 = ic_k1_all.to_numpy(dtype="float64") - k4_mean_daily
    lo_k4, hi_k4 = _block_ci90(d_k1_k4)
    k1_k4_label = "KANIT" if lo_k4 > 0 else ("İPUCU" if np.mean(d_k1_k4) > 0 else "GÜRÜLTÜ")

    print(f"\n=== K1-K4 SUMMARY (2017-2022 Dev [69d] | 2023-2025 [33d] | 2026: veri yok) ===")
    print(f"GRU 10-seed neutral IC: mean={np.mean(seed_ics):+.4f}, std={gru_seed_std:.4f}")
    print(f"\n[2017-2022 SELECTION PERIOD — 69 dates, 20 bps REAL TO]")
    for nm, r in out_dev.items():
        print(
            f"  {nm:16s} | NeutIC={r['neutral_ic']:+.4f} (d={r['delta_vs_leader']:+.4f}, GA=[{r['ci90'][0]:+.4f},{r['ci90'][1]:+.4f}]) "
            f"| Net={r['cum_net_20bps_pct']:+6.2f}% Sh={r['sharpe']:+.2f} MDD={r['max_dd_pct']:+6.2f}% "
            f"| FF5+M={r['ff5_mom_alpha_ann_pct']:+5.2f}% (t4={r['ff5_mom_nw_t_lag4']:+.2f}, t8={r['ff5_mom_nw_t_lag8']:+.2f}) [{r['label']}]"
        )
    print(f"\n[2023-2025 SINGLE LOOK — 33 dates, 20 bps REAL TO]")
    for nm, r in out_23.items():
        print(
            f"  {nm:16s} | NeutIC={r['neutral_ic']:+.4f} (d={r['delta_vs_leader']:+.4f}, GA=[{r['ci90'][0]:+.4f},{r['ci90'][1]:+.4f}]) "
            f"| Net={r['cum_net_20bps_pct']:+6.2f}% Sh={r['sharpe']:+.2f} MDD={r['max_dd_pct']:+6.2f}% "
            f"| FF5+M={r['ff5_mom_alpha_ann_pct']:+5.2f}% (t4={r['ff5_mom_nw_t_lag4']:+.2f}, t8={r['ff5_mom_nw_t_lag8']:+.2f}) [{r['label']}]"
        )
    print(f"\n[K4 CONTROL (30 draws, permuted-feature GRU in K1)]")
    print(f"  K4 NeutIC: dev={np.mean(k4_draw_ics_dev):+.4f} | 2023-25={np.mean(k4_draw_ics_23):+.4f} | all102={np.mean(k4_draw_ics_all):+.4f} (std={np.std(k4_draw_ics_all, ddof=1):.4f})")
    print(f"  K1 - K4 (ML contribution, 102d): d={np.mean(d_k1_k4):+.4f} | 90%CI=[{lo_k4:+.4f}, {hi_k4:+.4f}] | [{k1_k4_label}]")
    print(f"  2026: veri yok (F+M paneli 2025-12-31'de bitiyor; sessiz dolgu yapılmadı)")

    OUT_PATH.write_text(
        json.dumps(
            {
                "executed_at_utc": datetime.now(timezone.utc).isoformat(),
                "gru_10seed_neutral_ic_mean": float(np.mean(seed_ics)),
                "gru_10seed_neutral_ic_std": gru_seed_std,
                "k4_draws": N_K4_DRAWS,
                "k4_note": "Each K4 draw trains 1-seed GRU on within-date permuted features (30 trainings total).",
                "dev_2017_2022": out_dev,
                "single_look_2023_2025": out_23,
                "combined_2017_2025": out_all,
                "k4_control": {
                    "dev_mean_ic": float(np.mean(k4_draw_ics_dev)),
                    "y23_25_mean_ic": float(np.mean(k4_draw_ics_23)),
                    "all_102d_mean_ic": float(np.mean(k4_draw_ics_all)),
                    "all_102d_std": float(np.std(k4_draw_ics_all, ddof=1)),
                },
                "k1_minus_k4": {
                    "mean": float(np.mean(d_k1_k4)),
                    "ci90": [lo_k4, hi_k4],
                    "label": k1_k4_label,
                },
                "y2026_status": "veri yok",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
