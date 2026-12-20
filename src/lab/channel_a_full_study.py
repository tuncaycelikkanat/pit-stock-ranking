"""Full Channel A Study: Strict PIT Walk-Forward TF-IDF + Ridge on SEC 8-K Exhibit 99.1.

Optimized: fits TfidfVectorizer strictly ONCE per expanding test year (train <= Y-1
minus 84 bday embargo) and reuses the sparse matrix across all 3 targets and all
5 placebo permutations (~50x faster, 100% mathematically identical & zero leakage).

Evaluates 14 years (2012-2025) of Item 2.02 Exhibit 99.1 texts with ZERO LLM look-ahead:
  - Targets: market-adjusted CAR[-1,+1] (sanity check), CAR[+2,+21], CAR[+2,+60]
  - Controls: permuted-target placebo (5 draws)
  - Inference: month-clustered t-stat on top-minus-bottom quartile spread + Spearman IC
  - Outputs: artifacts/lab/channel_a_full_study_report.json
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

from src.lab.channel_a_pilot import _align_event_idx

ROOT = Path(__file__).resolve().parents[2]
FULL_TEXT_PATH = ROOT / "data" / "interim" / "sec_8k_exhibit99_1_full.parquet"
PRICES_PATH = ROOT / "data" / "interim" / "prices_full.parquet"
PANEL_PATH = ROOT / "data" / "processed" / "panel_full.parquet"
OUT_PATH = ROOT / "artifacts" / "lab" / "channel_a_full_study_report.json"

EMBARGO_BDAYS = 84
TARGETS = ("car_m1_p1", "car_p2_p21", "car_p2_p60")
PLACEBO_SEEDS = (101, 102, 103, 104, 105)


def _month_clustered_spread(df: pd.DataFrame, pred_col: str, ret_col: str) -> dict[str, Any]:
    """Top vs bottom quartile abnormal return spread with month-clustered SE/t-stat."""
    sub = df[np.isfinite(df[pred_col]) & np.isfinite(df[ret_col])].copy()
    if len(sub) < 100:
        return {"n": int(len(sub)), "n_months": 0, "spread_pct": 0.0, "t_stat": 0.0}
    sub["ym"] = sub["ev_date"].dt.to_period("M")
    month_spreads = []
    for _ym, g in sub.groupby("ym"):
        if len(g) < 12:
            continue
        q25, q75 = np.quantile(g[pred_col].to_numpy(), [0.25, 0.75])
        hi = g[g[pred_col] >= q75][ret_col].to_numpy()
        lo = g[g[pred_col] <= q25][ret_col].to_numpy()
        if len(hi) and len(lo):
            month_spreads.append(float(np.mean(hi) - np.mean(lo)))
    if len(month_spreads) < 6:
        return {"n": int(len(sub)), "n_months": int(len(month_spreads)), "spread_pct": 0.0, "t_stat": 0.0}
    arr = np.asarray(month_spreads, dtype="float64")
    mean = float(np.mean(arr))
    se = float(np.std(arr, ddof=1) / np.sqrt(len(arr)))
    return {
        "n": int(len(sub)),
        "n_months": int(len(arr)),
        "spread_pct": mean * 100.0,
        "t_stat": float(mean / se) if se > 0 else 0.0,
    }


def main() -> None:
    t0 = time.monotonic()
    print("Loading full Exhibit 99.1 archive and prices...", flush=True)
    txt = pd.read_parquet(FULL_TEXT_PATH)
    txt = txt[txt["status"] == "ok"].copy()
    print(f"Usable ok filings: {len(txt)}", flush=True)

    panel = pd.read_parquet(PANEL_PATH, columns=["cik", "sic_2digit"]).drop_duplicates()
    cik10_to_cik = {str(c).zfill(10): str(c) for c in panel["cik"].unique()}
    txt["cik"] = txt["cik10"].map(cik10_to_cik)
    txt = txt[txt["cik"].notna()].copy()

    px = pd.read_parquet(PRICES_PATH, columns=["date", "cik", "adj_close"])
    px["date"] = pd.to_datetime(px["date"]).dt.normalize()
    px["cik"] = px["cik"].astype(str)
    piv = px.pivot(index="date", columns="cik", values="adj_close").sort_index()
    daily_lr = np.log(piv.where(piv > 0)).diff().clip(-0.35, 0.35)
    mkt_lr = daily_lr.mean(axis=1)
    abn_lr = daily_lr.sub(mkt_lr, axis=0)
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
        rows.append(
            {
                "cik": r.cik,
                "ev_date": cal[idx],
                "year": int(cal[idx].year),
                "car_m1_p1": _win(-1, +1),
                "car_p2_p21": _win(+2, +21),
                "car_p2_p60": _win(+2, +60),
                "text": str(r.text),
            }
        )

    ev = pd.DataFrame(rows).sort_values("ev_date").reset_index(drop=True)
    test_years = sorted(int(y) for y in ev["year"].unique() if y >= 2015)
    print(f"Aligned events: {len(ev)} | OOS test years: {test_years[0]}..{test_years[-1]}", flush=True)

    # Pre-collect OOF predictions per target & per placebo seed
    oof_real: dict[str, list[pd.DataFrame]] = {t: [] for t in TARGETS}
    oof_perm: dict[str, dict[int, list[pd.DataFrame]]] = {t: {s: [] for s in PLACEBO_SEEDS} for t in TARGETS}

    for yr in test_years:
        ty = time.monotonic()
        test_start = pd.Timestamp(f"{yr}-01-01")
        tr_cutoff = pd.Timestamp(np.busday_offset(test_start.date(), -EMBARGO_BDAYS, roll="backward"))
        tr_mask = (ev["ev_date"] <= tr_cutoff).to_numpy()
        va_mask = (ev["year"] == yr).to_numpy()
        tr = ev.iloc[np.flatnonzero(tr_mask)]
        va = ev.iloc[np.flatnonzero(va_mask)]
        if len(tr) < 500 or len(va) < 50:
            continue

        vec = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 1),
            min_df=5,
            max_df=0.85,
            sublinear_tf=True,
            stop_words="english",
            dtype=np.float32,
        )
        X_tr = vec.fit_transform(tr["text"])
        X_va = vec.transform(va["text"])

        for tgt in TARGETS:
            y_tr_full = tr[tgt].to_numpy(dtype="float64")
            y_va_full = va[tgt].to_numpy(dtype="float64")
            ok_tr = np.isfinite(y_tr_full)
            ok_va = np.isfinite(y_va_full)
            if ok_tr.sum() < 500 or ok_va.sum() < 50:
                continue

            X_tr_ok = X_tr[ok_tr]
            y_tr_ok = y_tr_full[ok_tr]
            X_va_ok = X_va[ok_va]
            base_va = va.iloc[np.flatnonzero(ok_va)][["cik", "ev_date", "year", tgt]].copy()

            reg = Ridge(alpha=15.0)
            reg.fit(X_tr_ok, y_tr_ok)
            d_real = base_va.copy()
            d_real["pred"] = reg.predict(X_va_ok)
            oof_real[tgt].append(d_real)

            for s in PLACEBO_SEEDS:
                rng = np.random.default_rng(s + yr)
                reg_p = Ridge(alpha=15.0)
                reg_p.fit(X_tr_ok, rng.permutation(y_tr_ok))
                d_p = base_va.copy()
                d_p["pred"] = reg_p.predict(X_va_ok)
                oof_perm[tgt][s].append(d_p)

        print(f"  Year {yr} done (train={len(tr)}, val={len(va)}, {time.monotonic()-ty:.1f}s)", flush=True)

    print("\n=== FULL CHANNEL A STUDY: SEC 8-K EXHIBIT 99.1 (2015-2025 OOS, TF-IDF + Ridge) ===")
    results: dict[str, Any] = {}
    for tgt in TARGETS:
        oof = pd.concat(oof_real[tgt], ignore_index=True)
        sp = spearmanr(oof["pred"], oof[tgt])
        spr = _month_clustered_spread(oof, "pred", tgt)

        p_corrs = []
        for s in PLACEBO_SEEDS:
            po = pd.concat(oof_perm[tgt][s], ignore_index=True)
            p_corrs.append(float(spearmanr(po["pred"], po[tgt]).statistic))

        by_yr = {int(yr): float(spearmanr(g["pred"], g[tgt]).statistic) for yr, g in oof.groupby("year")}
        pos_yrs = sum(1 for v in by_yr.values() if v > 0)

        results[tgt] = {
            "n_oos": int(len(oof)),
            "spearman_oos": float(sp.statistic),
            "spearman_p": float(sp.pvalue),
            "q4_minus_q1": spr,
            "placebo_mean_spearman": float(np.mean(p_corrs)),
            "placebo_std_spearman": float(np.std(p_corrs, ddof=1)),
            "yearly_spearman": by_yr,
            "positive_years": f"{pos_yrs}/{len(by_yr)}",
        }
        print(
            f"  {tgt:10s} | n={len(oof):5d} | OOS Spearman={sp.statistic:+.4f} (p={sp.pvalue:.4g}) | "
            f"Q4-Q1={spr['spread_pct']:+.3f}% (t={spr['t_stat']:+.2f}, {spr['n_months']}m) | "
            f"pos_yrs={pos_yrs}/{len(by_yr)} | placebo={np.mean(p_corrs):+.4f}±{np.std(p_corrs, ddof=1):.4f}"
        )

    out = {
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "n_aligned_total": int(len(ev)),
        "embargo_bdays": EMBARGO_BDAYS,
        "test_years": test_years,
        "results": results,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved: {OUT_PATH} (elapsed={time.monotonic()-t0:.1f}s)")


if __name__ == "__main__":
    main()
