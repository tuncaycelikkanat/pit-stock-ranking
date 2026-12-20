"""Fama-French 3 / 5 (+ Momentum) factor-adjusted alpha check on Base 1.00 (12-1 Momentum).

Downloads official free Ken French daily CSV zip files to ``data/raw/macro/``
(no API key required), aligns each 63-session holding tranche ``(d, td]`` to
exact compounded factor returns, and runs Newey-West OLS with BOTH ``lag=4``
and ``lag=8`` sensitivity.
"""

from __future__ import annotations

import io
import json
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.lab.features import PRICES_PATH

ROOT = Path(__file__).resolve().parents[2]
PANEL_PATH = ROOT / "data" / "processed" / "panel_full.parquet"
QUOTES_2026_PATH = ROOT / "data" / "interim" / "prospective_2026_v1" / "quotes.parquet"
FF_CACHE_DIR = ROOT / "data" / "raw" / "macro"
OUT_PATH = ROOT / "artifacts" / "lab" / "ff_alpha_check_report.json"

FF5_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_5_Factors_2x3_daily_CSV.zip"
MOM_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Momentum_Factor_daily_CSV.zip"

HORIZON = 63
COST_BPS = 20.0
PERIODS_PER_YEAR = 4.0


def _download_and_parse_ff(url: str, cache_name: str, expected_cols: list[str]) -> pd.DataFrame:
    cache_path = FF_CACHE_DIR / cache_name
    if not cache_path.exists():
        FF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "finml-safiml/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            cache_path.write_bytes(resp.read())

    with zipfile.ZipFile(cache_path) as zf:
        csv_name = zf.namelist()[0]
        raw = zf.read(csv_name).decode("latin-1")

    rows = []
    for line in raw.splitlines():
        s = line.strip()
        if not s:
            continue
        parts = [p.strip() for p in s.split(",")]
        if len(parts[0]) == 8 and parts[0].isdigit() and len(parts) >= len(expected_cols) + 1:
            try:
                vals = [float(parts[i + 1]) / 100.0 for i in range(len(expected_cols))]
            except ValueError:
                continue
            rows.append([parts[0]] + vals)

    df = pd.DataFrame(rows, columns=["date_str"] + expected_cols)
    df["date"] = pd.to_datetime(df["date_str"], format="%Y%m%d").dt.normalize()
    return df.drop(columns=["date_str"]).sort_values("date").reset_index(drop=True)


def _nw_ols(y: np.ndarray, X_raw: np.ndarray, factor_names: list[str], lags: int) -> dict:
    n = len(y)
    X = np.column_stack([np.ones(n), X_raw])
    XtX_inv = np.linalg.inv(X.T @ X)
    coef = XtX_inv @ (X.T @ y)
    e = y - X @ coef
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
    alpha_ann = float(coef[0]) * PERIODS_PER_YEAR * 100.0
    rv_ann = float(np.std(e, ddof=X.shape[1])) * np.sqrt(PERIODS_PER_YEAR) * 100.0
    ir_ann = float(alpha_ann / rv_ann) if rv_ann > 0 else 0.0

    betas = {
        nm: {"coef": float(coef[i + 1]), "nw_t": float(coef[i + 1] / se[i + 1])}
        for i, nm in enumerate(factor_names)
    }
    return {
        "lags": lags,
        "alpha_tranche_bps": float(coef[0]) * 10000.0,
        "alpha_ann_pct": alpha_ann,
        "alpha_nw_t": float(coef[0] / se[0]),
        "r2": r2,
        "resid_vol_ann_pct": rv_ann,
        "info_ratio_ann": ir_ann,
        "betas": betas,
    }


def _to(prev_w: dict[str, float], curr_w: dict[str, float]) -> float:
    if not prev_w:
        return 1.0
    keys = set(prev_w) | set(curr_w)
    return 0.5 * sum(abs(curr_w.get(k, 0.0) - prev_w.get(k, 0.0)) for k in keys)


def main() -> None:
    print("Downloading/loading Ken French FF5 + Momentum daily CSVs...")
    ff5 = _download_and_parse_ff(
        FF5_URL, "ff5_daily.zip", ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"]
    )
    mom = _download_and_parse_ff(MOM_URL, "mom_daily.zip", ["Mom"])
    ff = ff5.merge(mom, on="date", how="inner").sort_values("date").reset_index(drop=True)
    print(f"Ken French daily range: {ff['date'].min().date()} -> {ff['date'].max().date()} ({len(ff)} rows)")

    # Build Base 1.00 (dollar-neutral 12-1 Momentum, 20 bps real turnover)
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
    parts = []
    for _c, grp in pa.groupby("cik", sort=False):
        g = grp.sort_values("date").reset_index(drop=True)
        lp = g["lp"].shift(1)
        g["mom_12_1"] = (lp - lp.shift(252)) - (lp - lp.shift(21))
        parts.append(g[g["date"].isin(dset)][["date", "cik", "mom_12_1"]])
    df = pd.concat(parts, ignore_index=True)

    adj_piv = pa.pivot(index="date", columns="cik", values="adj_close")
    ff_idx = ff.set_index("date")
    f_cols = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]

    prev_w: dict[str, float] = {}
    rows = []
    for d in grid:
        td = pd.Timestamp(cal[d2i[d] + HORIZON])
        p0, p1 = adj_piv.loc[d], adj_piv.loc[td]
        r_vec = np.expm1(np.log((p1 / p0).where((p0 > 0) & (p1 > 0))))
        day = df[df["date"] == d].copy()
        day["y_s"] = day["cik"].map(r_vec)
        day = day[np.isfinite(day["y_s"])]
        if len(day) < 25:
            continue

        # Compound FF factors strictly over (d, td]
        ff_win = ff_idx.loc[(ff_idx.index > d) & (ff_idx.index <= td)]
        if len(ff_win) < 40:
            continue

        p = day["mom_12_1"].fillna(0.0).to_numpy()
        y_s = day["y_s"].to_numpy()
        ciks = day["cik"].to_numpy()
        q20, q80 = np.quantile(p, [0.20, 0.80])
        lm, sm = p >= q80, p <= q20
        w = {**{c: 0.5 / lm.sum() for c in ciks[lm]}, **{c: -0.5 / sm.sum() for c in ciks[sm]}}
        tv = _to(prev_w, w)
        prev_w = w
        gross = 0.5 * float(np.mean(y_s[lm])) - 0.5 * float(np.mean(y_s[sm]))
        net = gross - (2.0 * tv * COST_BPS / 10000.0)

        rec = {"date": d, "target_date": td, "net": net, "ew_mkt": float(np.mean(y_s))}
        for fc in f_cols:
            rec[fc] = float(np.prod(1.0 + ff_win[fc].to_numpy()) - 1.0)
        rows.append(rec)

    ts = pd.DataFrame(rows)
    y = ts["net"].to_numpy(dtype="float64")
    print(f"\nMatched tranches with Ken French daily factors: {len(ts)} ({ts['date'].min().date()} -> {ts['date'].max().date()})")

    specs = [
        ("CAPM (Mkt-RF)", ["Mkt-RF"]),
        ("FF3 (Mkt-RF, SMB, HML)", ["Mkt-RF", "SMB", "HML"]),
        ("FF5 (Mkt-RF, SMB, HML, RMW, CMA)", ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]),
        ("FF5 + UMD (Momentum)", ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]),
    ]

    report: dict = {"n_tranches": int(len(ts)), "date_range": f"{ts['date'].min().date()} -> {ts['date'].max().date()}", "models": {}}
    print("\n=== FACTOR-ADJUSTED ALPHA ON BASE 1.00 (12-1 MOM, 20 bps REAL TURNOVER) ===")
    for lbl, cols in specs:
        X = ts[cols].to_numpy(dtype="float64")
        r4 = _nw_ols(y, X, cols, lags=4)
        r8 = _nw_ols(y, X, cols, lags=8)
        report["models"][lbl] = {"nw_lag4": r4, "nw_lag8": r8}
        print(
            f"  {lbl:34s} | alpha={r4['alpha_ann_pct']:+5.2f}%/y | "
            f"NW-t(lag4)={r4['alpha_nw_t']:+5.2f} | NW-t(lag8)={r8['alpha_nw_t']:+5.2f} | "
            f"R2={r4['r2']:.3f} | IR={r4['info_ratio_ann']:+.2f}"
        )

    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
