"""Exhibit 99.1 Day-by-Day Decay Curve (2015-2025 OOS, strict PIT TF-IDF + Ridge).

Uses the exact same fast once-per-year TF-IDF vectorization (train <= Y-1 minus
84 bday embargo) and trains on CAR[-1,+1] to measure WHEN the text information
actually decays across individual days and post-announcement windows:
  - Individual abnormal returns: day -1, 0, +1, +2, +3, +4, +5
  - Tradable post-event cumulative windows: CAR[+1,+1], CAR[+1,+2], CAR[+1,+5], CAR[+2,+5], CAR[+2,+10], CAR[+2,+21]
  - Month-clustered Q4-Q1 spread + t-stat for every single slice.

Outputs artifacts/lab/exhibit99_decay_curve_report.json.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

from src.lab.channel_a_full_study import EMBARGO_BDAYS, FULL_TEXT_PATH, PANEL_PATH, PRICES_PATH, _month_clustered_spread
from src.lab.channel_a_pilot import _align_event_idx

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "artifacts" / "lab" / "exhibit99_decay_curve_report.json"

SLICES: list[tuple[str, int, int]] = [
    ("day_m1", -1, -1),
    ("day_0", 0, 0),
    ("day_p1", +1, +1),
    ("day_p2", +2, +2),
    ("day_p3", +3, +3),
    ("day_p4", +4, +4),
    ("day_p5", +5, +5),
    ("CAR_m1_p1", -1, +1),
    ("CAR_p1_p2", +1, +2),
    ("CAR_p1_p5", +1, +5),
    ("CAR_p2_p5", +2, +5),
    ("CAR_p2_p10", +2, +10),
    ("CAR_p2_p21", +2, +21),
]


def main() -> None:
    t0 = time.monotonic()
    print("Loading Exhibit 99.1 full archive and prices...", flush=True)
    txt = pd.read_parquet(FULL_TEXT_PATH)
    txt = txt[txt["status"] == "ok"].copy()
    panel = pd.read_parquet(PANEL_PATH, columns=["cik"]).drop_duplicates()
    cik10_to_cik = {str(c).zfill(10): str(c) for c in panel["cik"].unique()}
    txt["cik"] = txt["cik10"].map(cik10_to_cik)
    txt = txt[txt["cik"].notna()].copy()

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
        rec = {"cik": r.cik, "ev_date": cal[idx], "year": int(cal[idx].year), "text": str(r.text)}
        for name, a, b in SLICES:
            if idx + a < 0 or idx + b >= len(col_arr):
                rec[name] = np.nan
            else:
                s = col_arr[idx + a : idx + b + 1]
                rec[name] = float(np.nansum(s)) if np.isfinite(s).sum() >= max(1, (b - a + 1) // 2) else np.nan
        rows.append(rec)

    ev = pd.DataFrame(rows).sort_values("ev_date").reset_index(drop=True)
    test_years = sorted(int(y) for y in ev["year"].unique() if y >= 2015)

    # Train TF-IDF + Ridge strictly on CAR[-1,+1] (the verified working text signal!)
    oof_parts = []
    for yr in test_years:
        test_start = pd.Timestamp(f"{yr}-01-01")
        tr_cutoff = pd.Timestamp(np.busday_offset(test_start.date(), -EMBARGO_BDAYS, roll="backward"))
        tr = ev[(ev["ev_date"] <= tr_cutoff) & np.isfinite(ev["CAR_m1_p1"])]
        va = ev[(ev["year"] == yr)].copy()
        if len(tr) < 500 or len(va) < 50:
            continue
        vec = TfidfVectorizer(
            max_features=5000, ngram_range=(1, 1), min_df=5, max_df=0.85,
            sublinear_tf=True, stop_words="english", dtype=np.float32,
        )
        X_tr = vec.fit_transform(tr["text"])
        X_va = vec.transform(va["text"])
        reg = Ridge(alpha=15.0)
        reg.fit(X_tr, tr["CAR_m1_p1"].to_numpy(dtype="float64"))
        va["pred"] = reg.predict(X_va)
        oof_parts.append(va.drop(columns=["text"]))

    oof = pd.concat(oof_parts, ignore_index=True)

    print(f"\n=== EXHIBIT 99.1 DECAY CURVE (2015-2025 OOS, n={len(oof)}, model trained on CAR[-1,+1]) ===")
    print(f"{'Window':12s} | {'n':>5s} | {'Spearman':>8s} | {'p-val':>9s} | {'Q4-Q1%':>7s} | {'t-stat':>6s} | {'PosYrs':>6s}")
    print("-" * 70)
    results = {}
    for name, _a, _b in SLICES:
        sub = oof[np.isfinite(oof[name])]
        sp = spearmanr(sub["pred"], sub[name])
        spr = _month_clustered_spread(sub, "pred", name)
        by_yr = [float(spearmanr(g["pred"], g[name]).statistic) for _, g in sub.groupby("year") if len(g) >= 20]
        pos_y = sum(1 for v in by_yr if v > 0)
        results[name] = {
            "n": int(len(sub)),
            "spearman": float(sp.statistic),
            "p_value": float(sp.pvalue),
            "q4_minus_q1_pct": spr["spread_pct"],
            "t_stat": spr["t_stat"],
            "n_months": spr["n_months"],
            "positive_years": f"{pos_y}/{len(by_yr)}",
        }
        print(
            f"{name:12s} | {len(sub):5d} | {sp.statistic:+8.4f} | {sp.pvalue:9.2e} | "
            f"{spr['spread_pct']:+6.3f}% | {spr['t_stat']:+6.2f} | {pos_y:2d}/{len(by_yr):2d}"
        )

    out = {
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "n_oos": int(len(oof)),
        "slices": results,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
