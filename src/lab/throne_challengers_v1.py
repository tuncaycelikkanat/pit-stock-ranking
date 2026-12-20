"""Throne Challengers v1 — 6 published, zero-ML anomalies tested against FF5 + UMD.

Uses the EXACT brutal bar:
  - 2012-2025 (159 tranches; 2026 excluded for OHLCV/fundamental uniformity)
  - 20 bps REAL one-way turnover L/S (top/bottom 20%, equal weight)
  - Beta/Vol/Sector-neutral Rank IC across 2012-16, 2017-22, 2023-25
  - Official Ken French FF5 + UMD (Momentum) alpha and Newey-West t-stat (lag=4)

Pre-registered 6 challengers (vs Leader: 12-1 Momentum):
  1. FIP (Frog-in-the-Pan, Da-Gurun-Warachka 2014): sign(mom_12_1) * (%pos - %neg days)
  2. Trend R^2 Momentum: 252d log-price linear slope / residual std (t-stat of trend)
  3. Overnight Momentum (Lou-Polk-Skouras 2019): 12-1 cumulative log(Open/PrevClose)
  4. Intraday Reversal (Lou-Polk-Skouras 2019): -12-1 cumulative log(Close/Open)
  5. Clean QMJ (Profitability+Safety, Asness-Frazzini-Pedersen): z(GP, ROA, FCFM, -Accruals, -NetDebt)
  6. QMJ + FIP Composite: 50% z(QMJ) + 50% z(FIP) — orthogonal quality + smooth momentum
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.lab.deney1_macro_placebo import _daily_ic
from src.lab.ff_alpha_check import _download_and_parse_ff, _nw_ols, FF5_URL, MOM_URL
from src.lab.features import load_lab_dataset
from src.lab.verify_alpha_v3 import _add_causal_alpha_features_full

ROOT = Path(__file__).resolve().parents[2]
OHLCV_PATH = ROOT / "data" / "interim" / "ohlcv_full.parquet"
OUT_PATH = ROOT / "artifacts" / "lab" / "throne_challengers_v1_report.json"

HORIZON = 63
COST_BPS = 20.0


def _to(prev_w: dict[str, float], curr_w: dict[str, float]) -> float:
    if not prev_w:
        return 1.0
    keys = set(prev_w) | set(curr_w)
    return 0.5 * sum(abs(curr_w.get(k, 0.0) - prev_w.get(k, 0.0)) for k in keys)


def _compute_price_challengers(dates_grid: set[pd.Timestamp]) -> pd.DataFrame:
    """Strictly causal (<= t-1) FIP, Trend t-stat, Overnight Mom, Intraday Rev."""
    ohlcv = pd.read_parquet(OHLCV_PATH)
    ohlcv["date"] = pd.to_datetime(ohlcv["date"]).dt.normalize()
    ohlcv["cik"] = ohlcv["cik"].astype(str)
    ohlcv = ohlcv.sort_values(["cik", "date"])

    t_idx = np.arange(252, dtype="float64")
    t_centered = t_idx - t_idx.mean()
    t_denom = float(np.sum(t_centered ** 2))

    parts = []
    for _c, grp in ohlcv.groupby("cik", sort=False):
        g = grp.sort_values("date").reset_index(drop=True)
        o = pd.to_numeric(g["open"], errors="coerce").shift(1)
        c = pd.to_numeric(g["close"], errors="coerce").shift(1)
        adj = pd.to_numeric(g["adj_close"], errors="coerce").shift(1)
        prev_c = c.shift(1)
        prev_adj = adj.shift(1)

        lr = np.log((adj / prev_adj).where((adj > 0) & (prev_adj > 0))).clip(-0.3, 0.3)
        lp = np.log(adj.where(adj > 0))
        mom_12_1 = (lp - lp.shift(252)) - (lp - lp.shift(21))

        # 1. Frog-in-the-Pan (Da-Gurun-Warachka 2014)
        pos_day = (lr > 0).astype("float64").where(lr.notna(), np.nan)
        neg_day = (lr < 0).astype("float64").where(lr.notna(), np.nan)
        id_raw = neg_day.rolling(252, min_periods=126).mean() - pos_day.rolling(252, min_periods=126).mean()
        # High score = strong positive momentum with MANY small positive days (low discreteness)
        fip = np.sign(mom_12_1) * (-id_raw)

        # 2. Trend t-stat (slope / SE of linear fit of log-price over trailing 252d)
        lp_arr = lp.to_numpy(dtype="float64")
        trend_t = np.full(len(g), np.nan, dtype="float64")
        for i in range(251, len(g)):
            w = lp_arr[i - 251 : i + 1]
            if np.isfinite(w).sum() < 200:
                continue
            ok = np.isfinite(w)
            xc = t_centered[ok]
            yw = w[ok] - w[ok].mean()
            denom = float(np.sum(xc ** 2))
            if denom <= 0:
                continue
            slope = float(np.sum(xc * yw) / denom)
            resid = yw - slope * xc
            se = float(np.sqrt(np.sum(resid ** 2) / max(ok.sum() - 2, 1) / denom))
            trend_t[i] = slope / se if se > 0 else 0.0

        # 3. Overnight Momentum & 4. Intraday Reversal (Lou-Polk-Skouras 2019)
        on_lr = np.log((o / prev_c).where((o > 0) & (prev_c > 0))).clip(-0.25, 0.25)
        id_lr = np.log((c / o).where((c > 0) & (o > 0))).clip(-0.25, 0.25)
        on_mom = on_lr.rolling(252, min_periods=126).sum() - on_lr.rolling(21, min_periods=10).sum()
        id_rev = -(id_lr.rolling(252, min_periods=126).sum() - id_lr.rolling(21, min_periods=10).sum())

        g["sig_fip"] = fip
        g["sig_trend_t"] = trend_t
        g["sig_overnight_mom"] = on_mom
        g["sig_intraday_rev"] = id_rev
        g["sig_mom_12_1"] = mom_12_1
        parts.append(
            g[g["date"].isin(dates_grid)][
                ["date", "cik", "sig_mom_12_1", "sig_fip", "sig_trend_t", "sig_overnight_mom", "sig_intraday_rev"]
            ]
        )

    return pd.concat(parts, ignore_index=True)


def _eval_challenger(
    df: pd.DataFrame,
    ff_idx: pd.DataFrame,
    col: str,
    dates: list[pd.Timestamp],
) -> dict:
    # Neutral IC by era
    ics = {}
    for el, y0, y1 in [("2012-16", 2012, 2016), ("2017-22", 2017, 2022), ("2023-25", 2023, 2025)]:
        sub = df[(df["year"] >= y0) & (df["year"] <= y1)]
        ics[el] = float(_daily_ic(sub, col, neutral=True).mean())
    ic_all = float(_daily_ic(df, col, neutral=True).mean())

    # 20 bps REAL turnover L/S + FF5 + UMD regression
    prev_w: dict[str, float] = {}
    net_rets, tos, ff_rows = [], [], []
    for d in dates:
        day = df[df["date"] == d]
        td = pd.Timestamp(day["lab_target_date"].iloc[0])
        ff_win = ff_idx.loc[(ff_idx.index > d) & (ff_idx.index <= td)]
        if len(ff_win) < 40 or len(day) < 25:
            continue
        p = day[col].fillna(0.0).to_numpy(dtype="float64")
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
        net = gross - (2.0 * tv * COST_BPS / 10000.0)
        net_rets.append(net)
        tos.append(tv)
        ff_rows.append([float(np.prod(1.0 + ff_win[fc].to_numpy()) - 1.0) for fc in ("Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom")])

    arr = np.asarray(net_rets, dtype="float64")
    X_ff5 = np.asarray(ff_rows, dtype="float64")[:, :5]
    X_ff5m = np.asarray(ff_rows, dtype="float64")
    nav = np.cumprod(1.0 + arr / 3.0)
    cum = float(nav[-1] - 1.0) * 100.0
    sd = float(np.std(arr, ddof=1))
    sh = float((np.mean(arr) / sd) * 2.0) if sd > 0 else 0.0
    peak = np.maximum.accumulate(np.concatenate([[1.0], nav]))[1:]
    mdd = float(np.min((nav / peak) - 1.0)) * 100.0

    r_ff5 = _nw_ols(arr, X_ff5, ["Mkt-RF", "SMB", "HML", "RMW", "CMA"], lags=4)
    r_ff5m = _nw_ols(arr, X_ff5m, ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"], lags=4)

    return {
        "neutral_ic_all": ic_all,
        "neutral_ic_eras": ics,
        "avg_to_pct": float(np.mean(tos[1:])) * 100.0,
        "cum_net_20bps_pct": cum,
        "sharpe": sh,
        "max_dd_pct": mdd,
        "ff5_alpha_ann_pct": r_ff5["alpha_ann_pct"],
        "ff5_nw_t": r_ff5["alpha_nw_t"],
        "ff5_mom_alpha_ann_pct": r_ff5m["alpha_ann_pct"],
        "ff5_mom_nw_t": r_ff5m["alpha_nw_t"],
        "ff5_mom_r2": r_ff5m["r2"],
    }


def main() -> None:
    print("Loading 2012-2025 dataset, OHLCV, and Ken French FF5+Mom...")
    base = load_lab_dataset(horizon=HORIZON, max_date=None)
    df = _add_causal_alpha_features_full(base)
    df["y_raw"] = df["lab_target_raw"].to_numpy(dtype="float64")
    df["year"] = df["date"].dt.year

    price_ch = _compute_price_challengers(set(df["date"].unique()))
    df = df.merge(price_ch, on=["date", "cik"], how="left", validate="one_to_one")

    # 5. Clean QMJ (Profitability + Safety, zero-ML composite)
    def zs(col: str, sign: float = 1.0) -> pd.Series:
        s = sign * pd.to_numeric(df[col], errors="coerce")
        g = s.groupby(df["date"])
        return ((s - g.transform("mean")) / g.transform("std").replace(0.0, np.nan)).clip(-4.0, 4.0).fillna(0.0)

    df["sig_qmj"] = (
        zs("gross_profitability", +1.0)
        + zs("roa", +1.0)
        + zs("fcf_margin", +1.0)
        + zs("accruals_gap", -1.0)
        + zs("net_debt_to_assets", -1.0)
    ) / 5.0

    # 6. QMJ + FIP Composite (50/50 equal weight)
    df["sig_qmj_fip"] = 0.5 * zs("sig_qmj", +1.0) + 0.5 * zs("sig_fip", +1.0)

    ff5 = _download_and_parse_ff(FF5_URL, "ff5_daily.zip", ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"])
    mom = _download_and_parse_ff(MOM_URL, "mom_daily.zip", ["Mom"])
    ff_idx = ff5.merge(mom, on="date", how="inner").set_index("date").sort_index()

    dates = sorted(df["date"].unique())
    cands = [
        ("Leader: 12-1 Momentum", "sig_mom_12_1"),
        ("1. FIP (Frog-in-the-Pan)", "sig_fip"),
        ("2. Trend t-stat (252d)", "sig_trend_t"),
        ("3. Overnight Mom (12-1)", "sig_overnight_mom"),
        ("4. Intraday Rev (12-1)", "sig_intraday_rev"),
        ("5. Clean QMJ (Qual+Safe)", "sig_qmj"),
        ("6. QMJ + FIP (50/50)", "sig_qmj_fip"),
    ]

    print(f"\n=== THRONE CHALLENGERS v1 (2012-2025, {len(dates)} dates, 20 bps REAL TO, FF5+UMD) ===")
    print(f"{'Aday':26s} | {'NeutIC':>6s} | {'Net%':>7s} | {'Sh':>5s} | {'MDD%':>7s} | {'FF5 α (t)':>15s} | {'FF5+M α (t)':>15s} | {'R2':>5s}")
    print("-" * 108)
    results = {}
    for lbl, col in cands:
        r = _eval_challenger(df, ff_idx, col, dates)
        results[lbl] = r
        print(
            f"{lbl:26s} | {r['neutral_ic_all']:+6.4f} | {r['cum_net_20bps_pct']:+6.2f}% | {r['sharpe']:+5.2f} | "
            f"{r['max_dd_pct']:+6.2f}% | {r['ff5_alpha_ann_pct']:+5.2f}% ({r['ff5_nw_t']:+5.2f}) | "
            f"{r['ff5_mom_alpha_ann_pct']:+5.2f}% ({r['ff5_mom_nw_t']:+5.2f}) | {r['ff5_mom_r2']:.3f}"
        )

    OUT_PATH.write_text(
        json.dumps({"executed_at_utc": datetime.now(timezone.utc).isoformat(), "results": results}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
