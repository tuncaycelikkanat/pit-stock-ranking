"""Three closing checks on Fix 1 (zero new models, zero retuning):

1. Constant-ratio Base controls:
     - Base 1.00 (pure dollar-neutral: short_weight = -0.50)
     - Base 0.86 (constant ratio equal to average beta_L / beta_S = 0.866)
     - Fix 1 (dynamic beta-neutral short)
   Separates static net-long drift from genuine dynamic beta timing.
2. Newey-West (HAC lag=4) standard errors and t-statistics on OLS market
   regression against EW291.
3. Annualized alpha (%/year) and annualized Information Ratio
   (IR = alpha_ann / resid_vol_ann) side-by-side.
4. Also recomputes REAL one-way-turnover 20 bps net L/S for the frozen
   ``artifacts/lab/deney2_2026_v3_eval/predictions.parquet`` (zero retraining).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.lab.deney1_macro_placebo import _block_ci90
from src.lab.features import PRICES_PATH

ROOT = Path(__file__).resolve().parents[2]
PANEL_PATH = ROOT / "data" / "processed" / "panel_full.parquet"
QUOTES_2026_PATH = ROOT / "data" / "interim" / "prospective_2026_v1" / "quotes.parquet"
PRED_2026_PATH = ROOT / "artifacts" / "lab" / "deney2_2026_v3_eval" / "predictions.parquet"
OUT_PATH = ROOT / "artifacts" / "lab" / "fix1_nw_ir_and_corrected_ls.json"

HORIZON = 63
COST_BPS = 20.0
PERIODS_PER_YEAR = 252.0 / 63.0  # 4.0 non-overlapping 63d tranches/year


def _to(prev_w: dict[str, float], curr_w: dict[str, float]) -> float:
    if not prev_w:
        return 1.0
    keys = set(prev_w) | set(curr_w)
    return 0.5 * sum(abs(curr_w.get(k, 0.0) - prev_w.get(k, 0.0)) for k in keys)


def _newey_west_ols(y: np.ndarray, x: np.ndarray, lags: int = 4) -> dict[str, float]:
    """OLS with Bartlett/Newey-West HAC covariance matrix."""
    n = len(y)
    X = np.column_stack([np.ones(n), x])
    XtX_inv = np.linalg.inv(X.T @ X)
    coef = XtX_inv @ (X.T @ y)
    e = y - X @ coef

    # HAC meat matrix S
    Xe = X * e[:, None]
    S = Xe.T @ Xe
    for lag in range(1, min(lags, n - 1) + 1):
        w = 1.0 - lag / (lags + 1.0)
        G = Xe[lag:].T @ Xe[:-lag]
        S += w * (G + G.T)

    cov = XtX_inv @ S @ XtX_inv
    se = np.sqrt(np.maximum(np.diag(cov), 1e-18))

    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1.0 - np.sum(e ** 2) / ss_tot) if ss_tot > 0 else 0.0
    resid_vol_tranche = float(np.std(e, ddof=2))
    alpha_ann_pct = float(coef[0]) * PERIODS_PER_YEAR * 100.0
    resid_vol_ann_pct = resid_vol_tranche * np.sqrt(PERIODS_PER_YEAR) * 100.0
    ir_ann = float(alpha_ann_pct / resid_vol_ann_pct) if resid_vol_ann_pct > 0 else 0.0

    return {
        "alpha_tranche_bps": float(coef[0]) * 10000.0,
        "alpha_ann_pct": alpha_ann_pct,
        "alpha_nw_t": float(coef[0] / se[0]),
        "beta": float(coef[1]),
        "beta_nw_t": float(coef[1] / se[1]),
        "r2": r2,
        "resid_vol_ann_pct": resid_vol_ann_pct,
        "info_ratio_ann": ir_ann,
    }


def _stats(arr: np.ndarray) -> dict[str, float]:
    nav = np.cumprod(1.0 + arr / 3.0)
    cum = float(nav[-1] - 1.0) * 100.0
    yrs = max(len(arr) / 12.0, 1.0 / 12.0)
    ann = float(nav[-1] ** (1.0 / yrs) - 1.0) * 100.0
    peak = np.maximum.accumulate(np.concatenate([[1.0], nav]))[1:]
    mdd = float(np.min((nav / peak) - 1.0)) * 100.0
    sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    sh = float((np.mean(arr) / sd) * np.sqrt(PERIODS_PER_YEAR)) if sd > 0 else 0.0
    return {"cum_pct": cum, "ann_pct": ann, "sharpe": sh, "max_dd_pct": mdd}


def main() -> None:
    panel = pd.read_parquet(PANEL_PATH, columns=["date", "cik", "ticker"])
    panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
    panel["cik"] = panel["cik"].astype(str)
    meta = panel.sort_values("date").groupby("cik", as_index=False).last()[["cik", "ticker"]]
    tk2c = dict(zip(meta["ticker"], meta["cik"]))
    hist_dates = sorted(panel["date"].unique())

    p_hist = pd.read_parquet(PRICES_PATH, columns=["date", "cik", "adj_close"])
    p_hist["date"] = pd.to_datetime(p_hist["date"]).dt.normalize()
    p_hist["cik"] = p_hist["cik"].astype(str)
    p_hist = p_hist[p_hist["date"] < "2026-01-01"]

    q26 = pd.read_parquet(QUOTES_2026_PATH, columns=["date", "ticker", "adj_close"])
    q26["date"] = pd.to_datetime(q26["date"]).dt.normalize()
    q26["cik"] = q26["ticker"].map(tk2c)
    q26 = q26.dropna(subset=["cik"])[["date", "cik", "adj_close"]]
    q26["cik"] = q26["cik"].astype(str)
    q26 = q26[q26["date"] >= "2026-01-01"]

    pa = pd.concat([p_hist, q26], ignore_index=True).sort_values(["cik", "date"]).drop_duplicates(["cik", "date"], keep="last").reset_index(drop=True)
    cal = np.sort(pa["date"].unique())
    d2i = {pd.Timestamp(d): i for i, d in enumerate(cal)}
    idx = d2i[hist_dates[-1]]
    d26 = []
    while idx + 21 < len(cal):
        idx += 21
        dn = pd.Timestamp(cal[idx])
        if dn >= pd.Timestamp("2026-01-01") and idx + HORIZON < len(cal):
            d26.append(dn)
    grid = hist_dates + d26
    dset = set(grid)

    pa["adj_c"] = pd.to_numeric(pa["adj_close"], errors="coerce").where(lambda s: s > 0, np.nan)
    pa["lp"] = np.log(pa["adj_c"])
    pa["lr"] = pa.groupby("cik")["lp"].diff().clip(-0.3, 0.3)
    pa = pa.merge(pa.groupby("date")["lr"].mean().rename("mkt_lr"), on="date", how="left")

    parts = []
    for _c, grp in pa.groupby("cik", sort=False):
        g = grp.sort_values("date").reset_index(drop=True)
        lp = g["lp"].shift(1)
        lr = g["lr"].shift(1)
        mlr = g["mkt_lr"].shift(1)
        g["mom_12_1"] = (lp - lp.shift(252)) - (lp - lp.shift(21))
        vm = mlr.rolling(63, min_periods=42).var().replace(0.0, np.nan)
        g["beta_63d"] = (lr.rolling(63, min_periods=42).cov(mlr) / vm).clip(0.1, 3.5)
        parts.append(g[g["date"].isin(dset)][["date", "cik", "mom_12_1", "beta_63d"]])

    df = pd.concat(parts, ignore_index=True)
    adj_piv = pa.pivot(index="date", columns="cik", values="adj_close")
    ret_map = {
        d: np.log((adj_piv.loc[pd.Timestamp(cal[d2i[d] + HORIZON])] / adj_piv.loc[d]).where(lambda s: s > 0))
        for d in grid
    }
    df["y_raw"] = [float(ret_map[d].get(c, np.nan)) for d, c in zip(df["date"], df["cik"])]
    df = df[np.isfinite(df["y_raw"])].copy()
    df["y_s"] = np.expm1(df["y_raw"])

    dates = sorted(df["date"].unique())
    prev = {"base_100": {}, "base_086": {}, "fix1_dyn": {}}
    rets = {"base_100": [], "base_086": [], "fix1_dyn": []}
    mkt = []
    ratios = []

    for dt in dates:
        day = df[df["date"] == dt]
        ciks = day["cik"].to_numpy()
        p = day["mom_12_1"].fillna(0.0).to_numpy()
        y_s = day["y_s"].to_numpy()
        beta = day["beta_63d"].fillna(1.0).to_numpy()
        mkt.append(float(np.mean(y_s)))

        q20, q80 = np.quantile(p, [0.20, 0.80])
        lm, sm = p >= q80, p <= q20
        r_l, r_s = float(np.mean(y_s[lm])), float(np.mean(y_s[sm]))
        b_l, b_s = float(np.mean(beta[lm])), float(np.mean(beta[sm]))
        dyn_ratio = float(np.clip(b_l / max(b_s, 0.2), 0.5, 1.5))
        ratios.append(dyn_ratio)

        for key, sc in [("base_100", 1.00), ("base_086", 0.86), ("fix1_dyn", dyn_ratio)]:
            w = {**{c: 0.5 / lm.sum() for c in ciks[lm]}, **{c: -0.5 * sc / sm.sum() for c in ciks[sm]}}
            tv = _to(prev[key], w)
            prev[key] = w
            g = 0.5 * r_l - 0.5 * sc * r_s
            rets[key].append(g - (2.0 * tv * COST_BPS / 10000.0))

    mkt_arr = np.asarray(mkt)
    print(f"\n=== FIX 1 NEWEY-WEST (LAG=4), ANNUALIZED IR & CONSTANT-RATIO CONTROLS (174 dates, 2012-2026) ===")
    print(f"Avg dynamic short ratio = {np.mean(ratios):.3f}\n")
    out_ctrl = {}
    for key, lbl in [
        ("base_100", "Base 1.00 (dollar-neutral)"),
        ("base_086", "Base 0.86 (static ratio)"),
        ("fix1_dyn", "Fix 1 (dynamic beta-neut)"),
    ]:
        arr = np.asarray(rets[key])
        st = _stats(arr)
        nw = _newey_west_ols(arr, mkt_arr, lags=4)
        out_ctrl[key] = {"label": lbl, "stats": st, "newey_west_lag4": nw}
        print(
            f"  {lbl:27s} | Net={st['cum_pct']:+6.2f}% ({st['ann_pct']:+5.2f}%/y, Sh {st['sharpe']:+.2f}, MDD {st['max_dd_pct']:+6.2f}%) "
            f"| alpha={nw['alpha_ann_pct']:+5.2f}%/y (NW-t={nw['alpha_nw_t']:+.2f}) "
            f"| beta={nw['beta']:+.3f} (NW-t={nw['beta_nw_t']:+.2f}) | IR={nw['info_ratio_ann']:+.2f}"
        )

    diff_dyn_vs_086 = np.asarray(rets["fix1_dyn"]) - np.asarray(rets["base_086"])
    lo_d, hi_d = _block_ci90(diff_dyn_vs_086)
    print(f"\n  Dynamic value (Fix 1 - Base 0.86): {np.mean(diff_dyn_vs_086)*10000:+.1f} bps/tranche | 90%CI=[{lo_d*10000:+.1f}, {hi_d*10000:+.1f}] bps")

    # Recompute REAL-turnover 2026 net L/S on frozen deney2_2026_v3_eval/predictions.parquet
    preds26 = pd.read_parquet(PRED_2026_PATH)
    preds26["date"] = pd.to_datetime(preds26["date"]).dt.normalize()
    preds26["lab_target_date"] = pd.to_datetime(preds26["lab_target_date"]).dt.normalize()
    preds26["cik"] = preds26["cik"].astype(str)
    preds26["y_s"] = [
        float(np.expm1(np.log(adj_piv.loc[td, c] / adj_piv.loc[d, c])))
        for d, td, c in zip(preds26["date"], preds26["lab_target_date"], preds26["cik"])
    ]

    print(f"\n=== CORRECTED REAL-TURNOVER NET L/S FOR FROZEN 2026 EVALUATION (zero retraining) ===")
    corr_2026 = {}
    for col, lbl in [("arm1_pred", "Arm 1 (LGB T+Alpha+EAR)"), ("arm2_pred", "Arm 2 (Mom+Rev+LowVol)")]:
        prev_w: dict[str, float] = {}
        tos, grosses = [], []
        for _dt, grp in preds26.groupby("date", sort=True):
            p = grp[col].to_numpy(dtype="float64")
            y_s = grp["y_s"].to_numpy(dtype="float64")
            ciks = grp["cik"].to_numpy()
            q20, q80 = np.quantile(p, [0.20, 0.80])
            lm, sm = p >= q80, p <= q20
            w = {**{c: 0.5 / lm.sum() for c in ciks[lm]}, **{c: -0.5 / sm.sum() for c in ciks[sm]}}
            tos.append(_to(prev_w, w))
            prev_w = w
            grosses.append(0.5 * float(np.mean(y_s[lm])) - 0.5 * float(np.mean(y_s[sm])))
        g_arr, t_arr = np.asarray(grosses), np.asarray(tos)
        avg_to = float(np.mean(t_arr[1:])) * 100.0
        corr_2026[col] = {"label": lbl, "avg_one_way_to_pct": avg_to, "costs": {}}
        line = f"  {lbl:25s} (TO={avg_to:4.1f}%)"
        for bps in (5, 10, 20, 40):
            net = g_arr - (2.0 * t_arr * bps / 10000.0)
            st = _stats(net)
            corr_2026[col]["costs"][f"{bps}bps"] = st
            line += f" | {bps:2d}bps: {st['cum_pct']:+5.2f}% (Sh {st['sharpe']:+.2f})"
        print(line)

    OUT_PATH.write_text(
        json.dumps(
            {
                "executed_at_utc": datetime.now(timezone.utc).isoformat(),
                "avg_dynamic_short_ratio": float(np.mean(ratios)),
                "controls": out_ctrl,
                "dynamic_vs_static_086": {
                    "mean_bps": float(np.mean(diff_dyn_vs_086)) * 10000.0,
                    "ci90_bps": [lo_d * 10000.0, hi_d * 10000.0],
                },
                "corrected_2026_real_turnover": corr_2026,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
