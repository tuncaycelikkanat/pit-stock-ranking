"""Strictly Causal Exhibit 99.1 Ortho Check + B1+Ex99 Real-TO Portfolio Test.

Addresses the single methodological caveat from exhibit99_torture_test.py:
  - In Check 4, pred_ortho previously fit the CAR[-1,+1] slope inside each test year.
    Here, the slope is fit STRICTLY on the expanding training fold (<= Y-1 minus
    84 bday embargo) and applied out-of-sample to year Y!
  - Evaluates B1, Ex99-only, Ex99-ortho-only, and 0.75*B1 + 0.25*Ex99 on the
    2017-2025 21d rebalance grid (63d horizon) with:
      * beta/vol/sector-neutral Rank IC & paired 90% block-bootstrap CI
      * 20 bps REAL one-way turnover L/S (net return, Sharpe, MaxDD, turnover)
      * Official Ken French FF5 + UMD annualized alpha & Newey-West t (lag=4,8)

Outputs artifacts/lab/exhibit99_causal_portfolio_report.json and logs +1 to trials.jsonl.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

from src.lab.channel_a_full_study import EMBARGO_BDAYS, FULL_TEXT_PATH, PANEL_PATH, PRICES_PATH, _month_clustered_spread
from src.lab.channel_a_pilot import _align_event_idx
from src.lab.deney1_macro_placebo import _block_ci90, _daily_ic
from src.lab.ff_alpha_check import FF5_URL, MOM_URL, _download_and_parse_ff, _nw_ols
from src.lab.features import load_lab_dataset
from src.lab.throne_challengers_v1 import _compute_price_challengers, _to
from src.lab.verify_alpha_v3 import _add_causal_alpha_features_full

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "artifacts" / "lab" / "exhibit99_causal_portfolio_report.json"
TRIALS_PATH = ROOT / "artifacts" / "lab" / "trials.jsonl"

HORIZON = 63
COST_BPS = 20.0


def _eval_arm(df: pd.DataFrame, col: str, ff_idx: pd.DataFrame) -> dict[str, Any]:
    ic_raw = _daily_ic(df, col, neutral=False)
    ic_neu = _daily_ic(df, col, neutral=True)
    ic_m = float(ic_neu.mean())
    ic_s = float(ic_neu.std(ddof=1)) if len(ic_neu) > 1 else 0.0
    icir = float(ic_m / ic_s) if ic_s > 0 else 0.0

    prev_w: dict[str, float] = {}
    net_rets, tos, ff_rows = [], [], []
    for d in sorted(df["date"].unique()):
        day = df[df["date"] == d]
        td = pd.Timestamp(day["lab_target_date"].iloc[0])
        ff_win = ff_idx.loc[(ff_idx.index > d) & (ff_idx.index <= td)]
        if len(ff_win) < 40 or len(day) < 25:
            continue
        p = day[col].to_numpy(dtype="float64")
        y_s = np.expm1(day["y_raw"].to_numpy(dtype="float64"))
        ciks = day["cik"].to_numpy()
        q20, q80 = np.quantile(p, [0.20, 0.80])
        lm, sm = p >= q80, p <= q20
        if not lm.any() or not sm.any():
            continue
        w = {**{c: 0.5 / float(lm.sum()) for c in ciks[lm]}, **{c: -0.5 / float(sm.sum()) for c in ciks[sm]}}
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
        "raw_ic": float(ic_raw.mean()),
        "neutral_ic": ic_m,
        "neutral_icir": icir,
        "avg_to_pct": float(np.mean(tos[1:])) * 100.0 if len(tos) > 1 else 0.0,
        "cum_net_20bps_pct": cum,
        "sharpe": sh,
        "max_dd_pct": mdd,
        "ff5_mom_alpha_ann_pct": r4["alpha_ann_pct"],
        "ff5_mom_nw_t_lag4": r4["alpha_nw_t"],
        "ff5_mom_nw_t_lag8": r8["alpha_nw_t"],
        "ff5_mom_r2": r4["r2"],
        "_ic_neu": ic_neu,
    }


def main() -> None:
    t0 = time.monotonic()
    print("Loading Exhibit 99.1 archive, prices, and Ken French FF5+UMD...", flush=True)
    txt = pd.read_parquet(FULL_TEXT_PATH)
    txt = txt[txt["status"] == "ok"].copy()

    panel_meta = pd.read_parquet(PANEL_PATH, columns=["cik", "sic_2digit"]).drop_duplicates("cik")
    panel_meta["cik"] = panel_meta["cik"].astype(str)
    cik10_to_cik = {str(c).zfill(10): str(c) for c in panel_meta["cik"].unique()}
    txt["cik"] = txt["cik10"].map(cik10_to_cik)
    txt = txt[txt["cik"].notna()].merge(panel_meta, on="cik", how="left")

    px = pd.read_parquet(PRICES_PATH, columns=["date", "cik", "adj_close"])
    px["date"] = pd.to_datetime(px["date"]).dt.normalize()
    px["cik"] = px["cik"].astype(str)
    piv = px.pivot(index="date", columns="cik", values="adj_close").sort_index()
    daily_lr = np.log(piv.where(piv > 0)).diff().clip(-0.35, 0.35)
    abn_lr = daily_lr.sub(daily_lr.mean(axis=1), axis=0)
    cal = list(abn_lr.index)
    d2i = {d: i for i, d in enumerate(cal)}

    rows = []
    for r in txt.itertuples(index=False):
        idx = _align_event_idx(str(r.acceptance_datetime), cal, d2i)
        if idx is None or r.cik not in abn_lr.columns:
            continue
        col_arr = abn_lr[r.cik].to_numpy(dtype="float64")
        def _win(a: int, b: int) -> float:
            if idx + a < 0 or idx + b >= len(col_arr):
                return np.nan
            s = col_arr[idx + a : idx + b + 1]
            return float(np.nansum(s)) if np.isfinite(s).sum() >= max(1, (b - a + 1) // 2) else np.nan
        dt = cal[idx]
        rows.append(
            {
                "cik": r.cik,
                "ev_date": dt,
                "year": int(dt.year),
                "car_m1_p1": _win(-1, +1),
                "car_p2_p21": _win(+2, +21),
                "car_p2_p60": _win(+2, +60),
                "text": str(r.text),
            }
        )

    ev = pd.DataFrame(rows).sort_values("ev_date").reset_index(drop=True)
    test_years = sorted(int(y) for y in ev["year"].unique() if y >= 2015)

    # Strictly causal expanding walk-forward: fit TF-IDF, Ridge, AND ortho slope ONLY on train fold!
    oof_parts = []
    for yr in test_years:
        test_start = pd.Timestamp(f"{yr}-01-01")
        tr_cutoff = pd.Timestamp(np.busday_offset(test_start.date(), -EMBARGO_BDAYS, roll="backward"))
        tr = ev[(ev["ev_date"] <= tr_cutoff) & np.isfinite(ev["car_m1_p1"])]
        va = ev[ev["year"] == yr].copy()
        if len(tr) < 500 or len(va) < 50:
            continue

        vec = TfidfVectorizer(
            max_features=5000, ngram_range=(1, 1), min_df=5, max_df=0.85,
            sublinear_tf=True, stop_words="english", dtype=np.float32,
        )
        X_tr = vec.fit_transform(tr["text"])
        X_va = vec.transform(va["text"])
        y_tr = tr["car_m1_p1"].to_numpy(dtype="float64")

        reg = Ridge(alpha=15.0)
        reg.fit(X_tr, y_tr)
        p_tr = reg.predict(X_tr)
        p_va = reg.predict(X_va)

        # Causal orthogonalization slope: p_hat = a + b * realized_CAR[-1,+1] (fit strictly on train!)
        y_c = y_tr - np.mean(y_tr)
        slope = float(np.dot(y_c, p_tr - np.mean(p_tr)) / (np.dot(y_c, y_c) + 1e-12))
        intercept = float(np.mean(p_tr) - slope * np.mean(y_tr))
        va_out = va.drop(columns=["text"]).copy()
        va_out["pred"] = p_va
        va_out["pred_ortho_causal"] = np.where(
            np.isfinite(va_out["car_m1_p1"].to_numpy(dtype="float64")),
            p_va - (intercept + slope * va_out["car_m1_p1"].to_numpy(dtype="float64")),
            p_va,
        )
        oof_parts.append(va_out)

    oof = pd.concat(oof_parts, ignore_index=True)

    print(f"\n=== STRICTLY CAUSAL ORTHO CHECK (2015-2025 OOS, n={len(oof)}, slope fit on train only) ===")
    ortho_res: dict[str, Any] = {}
    for pcol, rcol, lbl in [
        ("pred", "car_p2_p21", "Raw pred -> CAR[+2,+21]"),
        ("pred_ortho_causal", "car_p2_p21", "Causal ortho -> CAR[+2,+21]"),
        ("pred", "car_p2_p60", "Raw pred -> CAR[+2,+60]"),
        ("pred_ortho_causal", "car_p2_p60", "Causal ortho -> CAR[+2,+60]"),
    ]:
        sub = oof[np.isfinite(oof[pcol]) & np.isfinite(oof[rcol])]
        sp = spearmanr(sub[pcol], sub[rcol])
        spr = _month_clustered_spread(sub, pcol, rcol)
        by_yr = [float(spearmanr(g[pcol], g[rcol]).statistic) for _, g in sub.groupby("year") if len(g) >= 50]
        pos_y = sum(1 for v in by_yr if v > 0)
        ortho_res[lbl] = {
            "n": int(len(sub)),
            "spearman": float(sp.statistic),
            "p_value": float(sp.pvalue),
            "gross_q4_q1_pct": spr["spread_pct"],
            "net20_q4_q1_pct": spr["spread_pct"] - 0.40,
            "t_stat": spr["t_stat"],
            "positive_years": f"{pos_y}/{len(by_yr)}",
        }
        print(
            f"  {lbl:30s} | Sp={sp.statistic:+.4f} (p={sp.pvalue:.4g}) | "
            f"Gross={spr['spread_pct']:+.3f}% | Net20={spr['spread_pct']-0.40:+.3f}% | "
            f"t={spr['t_stat']:+.2f} | yrs={pos_y}/{len(by_yr)}"
        )

    # Real-TO 20 bps Portfolio Test on 2017-2025 21d grid (63d horizon)
    print("\nLoading 2017-2025 panel & Ken French FF5+UMD for real-TO portfolio test...", flush=True)
    base = load_lab_dataset(horizon=HORIZON, max_date=None)
    df = _add_causal_alpha_features_full(base)
    df["y_raw"] = df["lab_target_raw"].to_numpy(dtype="float64")
    df = df[df["date"] >= "2017-01-01"].copy()
    price_ch = _compute_price_challengers(set(df["date"].unique()))
    df = df.merge(price_ch[["date", "cik", "sig_mom_12_1", "sig_overnight_mom"]], on=["date", "cik"], how="left")

    def zs(s: pd.Series, sign: float = 1.0) -> pd.Series:
        x = sign * pd.to_numeric(s, errors="coerce")
        g = x.groupby(df["date"])
        return ((x - g.transform("mean")) / g.transform("std").replace(0.0, np.nan)).clip(-4.0, 4.0).fillna(0.0)

    df["sig_qmj"] = (
        zs(df["gross_profitability"], +1.0) + zs(df["roa"], +1.0) + zs(df["fcf_margin"], +1.0)
        + zs(df["accruals_gap"], -1.0) + zs(df["net_debt_to_assets"], -1.0)
    ) / 5.0

    # Strictly causal join: ex_date = ev_date + 2 business days (so CAR[-1,+1] is fully realized for ortho!)
    ex_s = oof[["ev_date", "cik", "pred", "pred_ortho_causal"]].copy()
    ex_s["date"] = pd.to_datetime([np.busday_offset(d.date(), 2, roll="forward") for d in ex_s["ev_date"]]).as_unit("ns")
    df["date"] = df["date"].dt.as_unit("ns")
    df = pd.merge_asof(
        df.sort_values("date"),
        ex_s[["date", "cik", "pred", "pred_ortho_causal"]].sort_values("date"),
        on="date",
        by="cik",
        direction="backward",
        tolerance=pd.Timedelta(days=95),
    )

    def qr(col: str) -> pd.Series:
        return (2.0 * df.groupby("date")[col].rank(pct=True, method="average") - 1.0).fillna(0.0)

    df["B1"] = (qr("sig_mom_12_1") + qr("sig_overnight_mom") + qr("sig_qmj")) / 3.0
    df["Ex99"] = qr("pred")
    df["Ex99_ortho"] = qr("pred_ortho_causal")
    df["B1_Ex99"] = 0.75 * df["B1"] + 0.25 * df["Ex99"]
    df["B1_Ex99_ortho"] = 0.75 * df["B1"] + 0.25 * df["Ex99_ortho"]

    ff5 = _download_and_parse_ff(FF5_URL, "ff5_daily.zip", ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"])
    mom = _download_and_parse_ff(MOM_URL, "mom_daily.zip", ["Mom"])
    ff_idx = ff5.merge(mom, on="date", how="inner").set_index("date").sort_index()

    arms = [
        ("B1", "B1: 12-1 + Overnight + QMJ"),
        ("Ex99", "Ex99 only (raw text)"),
        ("Ex99_ortho", "Ex99 causal ortho only"),
        ("B1_Ex99", "0.75*B1 + 0.25*Ex99"),
        ("B1_Ex99_ortho", "0.75*B1 + 0.25*Ex99_ortho"),
    ]
    print(f"\n=== 2017-2025 REAL-TO 20 BPS PORTFOLIO TEST ({df['date'].nunique()} dates, 63d horizon) ===")
    print(f"{'Arm':30s} | {'RawIC':>6s} | {'NeutIC':>6s} | {'TO%':>5s} | {'Net%':>7s} | {'Sh':>5s} | {'MDD%':>7s} | {'FF5+M α (t4/t8)':>19s}")
    print("-" * 108)
    port_res: dict[str, Any] = {}
    raw_res: dict[str, dict[str, Any]] = {}
    for key, lbl in arms:
        r = _eval_arm(df, key, ff_idx)
        raw_res[key] = r
        port_res[key] = {k: v for k, v in r.items() if not k.startswith("_")}
        print(
            f"{lbl:30s} | {r['raw_ic']:+6.4f} | {r['neutral_ic']:+6.4f} | {r['avg_to_pct']:5.1f} | "
            f"{r['cum_net_20bps_pct']:+6.2f}% | {r['sharpe']:+5.2f} | {r['max_dd_pct']:+6.2f}% | "
            f"{r['ff5_mom_alpha_ann_pct']:+5.2f}% ({r['ff5_mom_nw_t_lag4']:+4.2f}/{r['ff5_mom_nw_t_lag8']:+4.2f})"
        )

    diffs = {}
    for k in ("B1_Ex99", "B1_Ex99_ortho"):
        d_arr = (raw_res[k]["_ic_neu"] - raw_res["B1"]["_ic_neu"]).to_numpy(dtype="float64")
        lo, hi = _block_ci90(d_arr)
        diffs[f"{k}_minus_B1"] = {
            "delta_neutral_ic": float(np.mean(d_arr)),
            "ci90": [float(lo), float(hi)],
            "pct_pos": float(np.mean(d_arr > 0) * 100.0),
        }
        print(f"  Paired NeutIC {k} - B1: Δ={np.mean(d_arr):+.4f}  90%CI=[{lo:+.4f}, {hi:+.4f}]  pos={np.mean(d_arr>0)*100:.1f}%")

    out = {
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "causal_ortho_event_study": ortho_res,
        "portfolio_2017_2025": port_res,
        "paired_neutral_ic_diffs": diffs,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved: {OUT_PATH} (elapsed={time.monotonic()-t0:.1f}s)")

    with TRIALS_PATH.open("a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {
                    "ts_utc": datetime.now(timezone.utc).isoformat(),
                    "experiment": "exhibit99_causal_portfolio",
                    "configs_tried": 1,
                    "notes": "Strictly causal train-fit ortho slope check + B1+Ex99 20 bps real-TO portfolio test",
                    "b1_ex99_net_pct": port_res["B1_Ex99"]["cum_net_20bps_pct"],
                    "b1_ex99_ortho_delta_ic": diffs["B1_Ex99_ortho_minus_B1"]["delta_neutral_ic"],
                }
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
