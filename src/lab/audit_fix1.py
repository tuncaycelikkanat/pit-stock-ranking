"""Full statistical audit of Fix 1 (Beta-Neutral Short L/S on 12-1 Momentum).

Runs ONLY the 3 tests requested by the critique (no new signals, no retuning):
  1. 200-draw shuffled-signal placebo: permute 12-1 Mom scores within each date,
     apply Fix 1 rule identically, measure null cumulative return and Sharpe.
  2. Market regression (OLS on EW291 universe return): alpha, realized beta,
     t-stats, and R^2 for BOTH Base and Fix 1, plus average net dollar exposure.
  3. Paired 90% circular date-block bootstrap CI for (Fix 1 - Base).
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
OUT_PATH = ROOT / "artifacts" / "lab" / "fix1_audit_report.json"

HORIZON = 63
COST_BPS = 20.0
N_DRAWS = 200


def _to(prev_w: dict[str, float], curr_w: dict[str, float]) -> float:
    if not prev_w:
        return 1.0
    keys = set(prev_w) | set(curr_w)
    return 0.5 * sum(abs(curr_w.get(k, 0.0) - prev_w.get(k, 0.0)) for k in keys)


def _ols_alpha_beta(y: np.ndarray, x: np.ndarray) -> dict[str, float]:
    X = np.column_stack([np.ones(len(x)), x])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    n = len(y)
    s2 = float(np.sum(resid ** 2) / max(n - 2, 1))
    cov = s2 * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1.0 - np.sum(resid ** 2) / ss_tot) if ss_tot > 0 else 0.0
    return {
        "alpha_tranche_bps": float(coef[0]) * 10000.0,
        "alpha_se_bps": float(se[0]) * 10000.0,
        "alpha_t": float(coef[0] / se[0]) if se[0] > 0 else 0.0,
        "beta": float(coef[1]),
        "beta_se": float(se[1]),
        "beta_t": float(coef[1] / se[1]) if se[1] > 0 else 0.0,
        "r2": r2,
    }


def _stats(arr: np.ndarray) -> dict[str, float]:
    nav = np.cumprod(1.0 + arr / 3.0)
    cum = float(nav[-1] - 1.0) * 100.0
    sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    sh = float((np.mean(arr) / sd) * np.sqrt(252.0 / 63.0)) if sd > 0 else 0.0
    return {"cum_pct": cum, "sharpe": sh}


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
    day_packs = []
    for dt in dates:
        day = df[df["date"] == dt]
        day_packs.append((
            day["cik"].to_numpy(),
            day["mom_12_1"].fillna(0.0).to_numpy(),
            day["y_s"].to_numpy(),
            day["beta_63d"].fillna(1.0).to_numpy(),
            float(day["y_s"].mean()),
        ))

    def run_rule(perm_rng: np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        r_base, r_fix1, net_dol, mkt = [], [], [], []
        prev_b, prev_f = {}, {}
        for ciks, p_orig, y_s, beta, ew in day_packs:
            p = perm_rng.permutation(p_orig) if perm_rng is not None else p_orig
            q20, q80 = np.quantile(p, [0.20, 0.80])
            lm, sm = p >= q80, p <= q20

            wb = {**{c: 0.5 / lm.sum() for c in ciks[lm]}, **{c: -0.5 / sm.sum() for c in ciks[sm]}}
            gb = 0.5 * float(np.mean(y_s[lm])) - 0.5 * float(np.mean(y_s[sm]))
            tb = _to(prev_b, wb)
            prev_b = wb
            r_base.append(gb - (2.0 * tb * COST_BPS / 10000.0))

            b_l = float(np.mean(beta[lm]))
            b_s = float(np.mean(beta[sm]))
            s_sc = float(np.clip(b_l / max(b_s, 0.2), 0.5, 1.5))
            wf = {**{c: 0.5 / lm.sum() for c in ciks[lm]}, **{c: -0.5 * s_sc / sm.sum() for c in ciks[sm]}}
            gf = 0.5 * float(np.mean(y_s[lm])) - 0.5 * s_sc * float(np.mean(y_s[sm]))
            tf = _to(prev_f, wf)
            prev_f = wf
            r_fix1.append(gf - (2.0 * tf * COST_BPS / 10000.0))
            net_dol.append(0.5 - 0.5 * s_sc)
            mkt.append(ew)
        return np.asarray(r_base), np.asarray(r_fix1), np.asarray(net_dol), np.asarray(mkt)

    r_base, r_fix1, net_dol, mkt = run_rule(None)
    st_base = _stats(r_base)
    st_fix1 = _stats(r_fix1)

    # 1. 200-draw shuffled-signal placebo
    rng = np.random.default_rng(202612)
    null_cums, null_shs = [], []
    for _ in range(N_DRAWS):
        _rb, rf, _nd, _mk = run_rule(rng)
        s = _stats(rf)
        null_cums.append(s["cum_pct"])
        null_shs.append(s["sharpe"])
    nc = np.asarray(null_cums)
    ns = np.asarray(null_shs)
    k_cum = int(np.sum(nc >= st_fix1["cum_pct"]))
    k_sh = int(np.sum(ns >= st_fix1["sharpe"]))
    p_cum = float((k_cum + 1) / (N_DRAWS + 1))
    p_sh = float((k_sh + 1) / (N_DRAWS + 1))

    # 2. Market regression on EW291
    reg_base = _ols_alpha_beta(r_base, mkt)
    reg_fix1 = _ols_alpha_beta(r_fix1, mkt)

    # 3. Paired 90% date-block bootstrap CI for Fix 1 - Base
    diff = r_fix1 - r_base
    lo, hi = _block_ci90(diff)

    print("\n=== FIX 1 AUDIT REPORT (174 dates, 2012-2026, 20 bps real turnover) ===")
    print(f"Avg net dollar exposure (Long - Short): {np.mean(net_dol)*100:+.2f}% (min={np.min(net_dol)*100:+.1f}%, max={np.max(net_dol)*100:+.1f}%)")
    print(f"\n[1. 200-DRAW SHUFFLED-SIGNAL PLACEBO FOR FIX 1]")
    print(f"  REAL Fix 1 : Cum={st_fix1['cum_pct']:+6.2f}% | Sharpe={st_fix1['sharpe']:+.2f}")
    print(f"  NULL mean  : Cum={np.mean(nc):+6.2f}% (std={np.std(nc, ddof=1):.2f}%, p95={np.quantile(nc, 0.95):+.2f}%)")
    print(f"  NULL Sharpe: mean={np.mean(ns):+.2f} (p95={np.quantile(ns, 0.95):+.2f})")
    print(f"  k(>=REAL)  : cum={k_cum}/{N_DRAWS} (p={p_cum:.4f}) | sharpe={k_sh}/{N_DRAWS} (p={p_sh:.4f})")

    print(f"\n[2. MARKET REGRESSION ON EW291 (per 63d tranche)]")
    print(f"  Base : alpha={reg_base['alpha_tranche_bps']:+6.1f} bps (t={reg_base['alpha_t']:+.2f}) | beta={reg_base['beta']:+.3f} (t={reg_base['beta_t']:+.2f}) | R2={reg_base['r2']:.3f}")
    print(f"  Fix1 : alpha={reg_fix1['alpha_tranche_bps']:+6.1f} bps (t={reg_fix1['alpha_t']:+.2f}) | beta={reg_fix1['beta']:+.3f} (t={reg_fix1['beta_t']:+.2f}) | R2={reg_fix1['r2']:.3f}")

    print(f"\n[3. PAIRED 90% BLOCK BOOTSTRAP (Fix 1 - Base)]")
    print(f"  Delta: {np.mean(diff)*10000:+.1f} bps/tranche | 90%CI=[{lo*10000:+.1f}, {hi*10000:+.1f}] bps | contains_zero={lo <= 0 <= hi}")

    OUT_PATH.write_text(
        json.dumps(
            {
                "executed_at_utc": datetime.now(timezone.utc).isoformat(),
                "n_dates": len(dates),
                "avg_net_dollar_exposure_pct": float(np.mean(net_dol)) * 100.0,
                "real_base": st_base,
                "real_fix1": st_fix1,
                "placebo_200": {
                    "null_cum_mean_pct": float(np.mean(nc)),
                    "null_cum_std_pct": float(np.std(nc, ddof=1)),
                    "null_cum_p95_pct": float(np.quantile(nc, 0.95)),
                    "null_sharpe_mean": float(np.mean(ns)),
                    "null_sharpe_p95": float(np.quantile(ns, 0.95)),
                    "k_cum": k_cum,
                    "p_cum": p_cum,
                    "k_sharpe": k_sh,
                    "p_sharpe": p_sh,
                },
                "market_regression": {"base": reg_base, "fix1": reg_fix1},
                "paired_diff_fix1_minus_base": {
                    "mean_bps": float(np.mean(diff)) * 10000.0,
                    "ci90_bps": [lo * 10000.0, hi * 10000.0],
                    "contains_zero": bool(lo <= 0.0 <= hi),
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
