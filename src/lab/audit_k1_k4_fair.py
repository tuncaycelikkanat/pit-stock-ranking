"""Audit K1-K4 (zero new candidates, zero retuning):

1. Net return verification (2017-2022): leg-by-leg decomposition
   (Long excess vs EW291, Short excess vs EW291, avg one-way turnover,
   realized beta on EW291) for Leader 12-1, K1, K2, and K3.
2. Fair K1 vs K4 comparison (EQUAL seed count on both sides!):
     - K1 uses 5-seed GRU ensemble (seeds 42, 102, 202, 302, 402)
     - K4 uses 10 independent permuted-GRU draws, EACH averaged over the
       EXACT SAME 5 seeds (50 trainings total — zero ensemble bias!).
3. Simulator version check: side-by-side comparison of Leader 2017-22 under
   old fixed-100% cost vs real one-way turnover cost.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.lab.alpha_v3 import ALPHA_TECH_COLS, _build_tree
from src.lab.daily_seq import _fit_ctx_scale, _train_predict as _train_predict_daily_seq
from src.lab.deney1_macro_placebo import _block_ci90, _daily_ic
from src.lab.features import load_lab_dataset, select_feature_columns
from src.lab.k1_k4_hybrid import (
    COST_BPS,
    EMBARGO_BDAYS,
    HORIZON,
    LGB_SEEDS,
    _make_splits,
    _pct_rank_by_date,
    _permute_within_date_2d,
    _permute_within_date_3d,
    _to,
)
from src.lab.runner import LAB_ARTIFACTS, _fit_preprocess
from src.lab.verify_alpha_v3 import _add_causal_alpha_features_full, _build_daily_windows_full

OUT_PATH = LAB_ARTIFACTS / "k1_k4_fair_audit.json"
FAIR_SEEDS = (42, 102, 202, 302, 402)
N_FAIR_DRAWS = 10


def _leg_audit(df: pd.DataFrame, sig_col: str) -> dict:
    dates = sorted(df["date"].unique())
    prev_w: dict[str, float] = {}
    l_exc, s_exc, tos, gros, nets_real, nets_fixed, mkts, betas = [], [], [], [], [], [], [], []
    for d in dates:
        day = df[df["date"] == d]
        p = day[sig_col].to_numpy(dtype="float64")
        y_s = np.expm1(day["y_raw"].to_numpy(dtype="float64"))
        b = day["alpha_beta_63d"].fillna(1.0).to_numpy(dtype="float64")
        ciks = day["cik"].to_numpy()
        ew = float(np.mean(y_s))
        q20, q80 = np.quantile(p, [0.20, 0.80])
        lm, sm = p >= q80, p <= q20
        rl, rs = float(np.mean(y_s[lm])), float(np.mean(y_s[sm]))
        l_exc.append(rl - ew)
        s_exc.append(ew - rs)
        betas.append(0.5 * float(np.mean(b[lm])) - 0.5 * float(np.mean(b[sm])))
        w = {**{c: 0.5 / lm.sum() for c in ciks[lm]}, **{c: -0.5 / sm.sum() for c in ciks[sm]}}
        tv = _to(prev_w, w)
        prev_w = w
        tos.append(tv)
        g = 0.5 * rl - 0.5 * rs
        gros.append(g)
        nets_real.append(g - (2.0 * tv * COST_BPS / 10000.0))
        nets_fixed.append(g - (2.0 * COST_BPS / 10000.0))
        mkts.append(ew)

    def _cum(arr):
        return float(np.cumprod(1.0 + np.asarray(arr) / 3.0)[-1] - 1.0) * 100.0

    # Realized OLS beta vs EW291
    y_a, x_a = np.asarray(nets_real), np.asarray(mkts)
    slope = float(np.cov(y_a, x_a, ddof=1)[0, 1] / np.var(x_a, ddof=1))

    return {
        "dates": len(dates),
        "long_excess_bps": float(np.mean(l_exc)) * 10000.0,
        "short_excess_bps": float(np.mean(s_exc)) * 10000.0,
        "avg_one_way_to_pct": float(np.mean(tos[1:])) * 100.0,
        "avg_ex_ante_net_beta": float(np.mean(betas)),
        "realized_ols_beta": slope,
        "gross_0bps_cum_pct": _cum(gros),
        "net_20bps_real_to_cum_pct": _cum(nets_real),
        "net_20bps_fixed100_cum_pct": _cum(nets_fixed),
    }


def main() -> None:
    torch.set_num_threads(8)
    print("Loading 2012-2025 dataset and 60-session daily windows...")
    base = load_lab_dataset(horizon=HORIZON, max_date=None)
    df = _add_causal_alpha_features_full(base)
    df["y_raw"] = df["lab_target_raw"].to_numpy(dtype="float64")
    df["y_date_rank"] = df.groupby("date")["y_raw"].rank(pct=True, method="average") - 0.5
    df["m_date_rank"] = (df.groupby("date")["tech_mom_12_1"].rank(pct=True, method="average") - 0.5).fillna(0.0)

    splits = _make_splits(df)
    cols_tma = select_feature_columns(("technical", "macro")) + ALPHA_TECH_COLS
    ctx_cols = select_feature_columns(("fundamental", "macro"))

    X_tma = df[cols_tma].to_numpy(dtype="float64")
    X_ctx = df[ctx_cols].to_numpy(dtype="float64")
    X_seq = _build_daily_windows_full(df, seq_len=60)
    y_rank_all = df["y_date_rank"].to_numpy(dtype="float64")
    m_rank_all = df["m_date_rank"].to_numpy(dtype="float64")
    dates_all = df["date"].to_numpy()

    parts = []
    k4_ens_draws: list[list[np.ndarray]] = [[] for _ in range(N_FAIR_DRAWS)]

    for p_name, tr_idx, va_idx in splits:
        print(f"  Running split {p_name} (fair 5-seed K1 & K4 x {N_FAIR_DRAWS} draws)...", flush=True)
        y_tr = y_rank_all[tr_idx]
        m_tr = m_rank_all[tr_idx]
        beta_mom = float(np.dot(m_tr, y_tr) / (np.dot(m_tr, m_tr) + 1e-8))
        y_res_tr = y_tr - beta_mom * m_tr

        Xt_tr, Xt_va = _fit_preprocess(X_tma[tr_idx], X_tma[va_idx], scale=False)
        p_lgb = np.zeros(len(va_idx), dtype="float64")
        p_lgb_res = np.zeros(len(va_idx), dtype="float64")
        for s in LGB_SEEDS:
            m1 = _build_tree("lgb", s); m1.fit(Xt_tr, y_tr); p_lgb += m1.predict(Xt_va)
            m2 = _build_tree("lgb", s); m2.fit(Xt_tr, y_res_tr); p_lgb_res += m2.predict(Xt_va)
        p_lgb /= float(len(LGB_SEEDS))
        p_lgb_res /= float(len(LGB_SEEDS))

        c_tr, c_va = _fit_ctx_scale(X_ctx[tr_idx], X_ctx[va_idx])
        p_gru = np.zeros(len(va_idx), dtype="float64")
        p_gru_res = np.zeros(len(va_idx), dtype="float64")
        for s in FAIR_SEEDS:
            p_gru += _train_predict_daily_seq("gru", X_seq[tr_idx], X_seq[va_idx], y_tr, c_tr, c_va, seed=s)
            p_gru_res += _train_predict_daily_seq("gru", X_seq[tr_idx], X_seq[va_idx], y_res_tr, c_tr, c_va, seed=s)
        p_gru /= float(len(FAIR_SEEDS))
        p_gru_res /= float(len(FAIR_SEEDS))

        d_tr = dates_all[tr_idx]
        for k in range(N_FAIR_DRAWS):
            rng_k = np.random.default_rng(8000 + k)
            seq_perm = _permute_within_date_3d(X_seq[tr_idx], d_tr, rng_k)
            ctx_perm = _permute_within_date_2d(c_tr, d_tr, rng_k)
            pk = np.zeros(len(va_idx), dtype="float64")
            for s in FAIR_SEEDS:
                pk += _train_predict_daily_seq("gru", seq_perm, X_seq[va_idx], y_tr, ctx_perm, c_va, seed=s)
            k4_ens_draws[k].append(pk / float(len(FAIR_SEEDS)))

        sub = df.iloc[va_idx][["date", "cik", "sic_2digit", "alpha_beta_63d", "tech_vol_63d", "tech_mom_12_1", "y_raw"]].copy()
        sub["period"] = p_name
        sub["p_lgb"] = p_lgb
        sub["p_gru"] = p_gru
        sub["p_lgb_res"] = p_lgb_res
        sub["p_gru_res"] = p_gru_res
        parts.append(sub)

    oof = pd.concat(parts, ignore_index=True)
    r_lgb = _pct_rank_by_date(oof, "p_lgb")
    r_gru = _pct_rank_by_date(oof, "p_gru")
    r_lgb_res = _pct_rank_by_date(oof, "p_lgb_res")
    r_gru_res = _pct_rank_by_date(oof, "p_gru_res")
    r_mom = _pct_rank_by_date(oof, "tech_mom_12_1")

    oof["sig_leader"] = r_mom
    oof["sig_k1"] = (r_lgb + r_gru + r_mom) / 3.0
    oof["sig_k2"] = 0.5 * ((r_lgb_res + r_gru_res) / 2.0) + 0.5 * r_mom
    oof["sig_k3"] = 0.5 * r_lgb + 0.5 * r_gru

    # 1. Leg-by-leg audit on 2017-2022
    dev = oof[oof["period"] != "2023-25"].copy()
    print("\n=== 2017-2022 LEG-BY-LEG & SIMULATOR VERSION AUDIT (69 dates) ===")
    leg_out = {}
    for nm, col in [("Leader_12_1", "sig_leader"), ("K1_LGB+GRU+Mom", "sig_k1"), ("K2_Resid+Mom", "sig_k2"), ("K3_LGB+GRU", "sig_k3")]:
        la = _leg_audit(dev, col)
        leg_out[nm] = la
        print(
            f"  {nm:15s} | LongExc={la['long_excess_bps']:+6.1f} bps | ShortExc={la['short_excess_bps']:+6.1f} bps | "
            f"TO={la['avg_one_way_to_pct']:4.1f}% | Beta={la['realized_ols_beta']:+.3f} | "
            f"Gross={la['gross_0bps_cum_pct']:+6.2f}% | RealTO={la['net_20bps_real_to_cum_pct']:+6.2f}% | Fixed100={la['net_20bps_fixed100_cum_pct']:+6.2f}%"
        )

    # 2. Fair 5-seed K1 vs 5-seed K4 (10 draws)
    ic_k1 = _daily_ic(oof, "sig_k1", neutral=True)
    k4_daily = []
    k4_means = []
    for k in range(N_FAIR_DRAWS):
        oof["pk"] = np.concatenate(k4_ens_draws[k])
        rk = _pct_rank_by_date(oof, "pk")
        oof["sig_k4_k"] = (r_lgb + rk + r_mom) / 3.0
        ics = _daily_ic(oof, "sig_k4_k", neutral=True)
        k4_daily.append(ics.to_numpy(dtype="float64"))
        k4_means.append(float(ics.mean()))
    k4_mean_daily = np.mean(np.vstack(k4_daily), axis=0)
    diff = ic_k1.to_numpy(dtype="float64") - k4_mean_daily
    lo, hi = _block_ci90(diff)
    lbl = "KANIT" if lo > 0 else ("İPUCU" if diff.mean() > 0 else "GÜRÜLTÜ")

    print(f"\n=== FAIR 5-SEED K1 vs 5-SEED K4 CONTROL (10 draws x 5 seeds = 50 trainings, 102 dates) ===")
    print(f"  K1 (5-seed GRU) Neutral IC : {ic_k1.mean():+.4f}")
    print(f"  K4 (5-seed perm) Neutral IC: {np.mean(k4_means):+.4f} (std across 10 draws={np.std(k4_means, ddof=1):.4f})")
    print(f"  FAIR K1 - K4               : d={diff.mean():+.4f} | 90%CI=[{lo:+.4f}, {hi:+.4f}] | [{lbl}]")

    OUT_PATH.write_text(
        json.dumps(
            {
                "executed_at_utc": datetime.now(timezone.utc).isoformat(),
                "leg_audit_2017_2022": leg_out,
                "fair_k1_vs_k4": {
                    "seeds_each": list(FAIR_SEEDS),
                    "n_k4_draws": N_FAIR_DRAWS,
                    "k1_102d_neutral_ic": float(ic_k1.mean()),
                    "k4_102d_neutral_ic_mean": float(np.mean(k4_means)),
                    "k4_102d_neutral_ic_std": float(np.std(k4_means, ddof=1)),
                    "diff_mean": float(diff.mean()),
                    "ci90": [lo, hi],
                    "label": lbl,
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
