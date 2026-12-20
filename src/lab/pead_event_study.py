"""High-power PEAD / EAR Event Study on all SEC 8-K Item 2.02 earnings releases (2009-2025).

Single-shot, zero-tuning diagnostic:
  - Uses full historical archive ``data/interim/sec_8k_full_archive.parquet``
    and daily ``adj_close`` from ``data/interim/prices_full.parquet``.
  - Assigns reaction day ``r`` using ``acceptanceDateTime`` in ``America/New_York``:
    if accepted >= 16:00 ET, reaction starts on the next trading day.
  - Computes initial announcement abnormal return ``EAR_3d = CAR[r-1, r+1]``
    (issuer log return minus equal-weight universe market log return).
  - Measures post-announcement drift over 3 non-overlapping/nested windows:
      +2 -> +21 trading days (~1m)
      +2 -> +42 trading days (~2m)
      +2 -> +60 trading days (~3m)
  - Reports Q4 (top quartile positive surprise) minus Q1 (bottom quartile
    negative surprise) mean abnormal drift, with **calendar-month-clustered**
    standard errors and t-statistics, across the FULL sample and 4 sub-eras
    (2009-2012, 2013-2016, 2017-2020, 2021-2025).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE_PATH = ROOT / "data" / "interim" / "sec_8k_full_archive.parquet"
PRICES_PATH = ROOT / "data" / "interim" / "prices_full.parquet"
OUT_PATH = ROOT / "artifacts" / "lab" / "pead_event_study_report.json"

HORIZONS = (21, 42, 60)


def _clustered_tstat(df_ev: pd.DataFrame, val_col: str, cluster_col: str = "ym") -> dict[str, float]:
    """Compute Q4 - Q1 difference using calendar-month-clustered SE."""
    q4 = df_ev[df_ev["quartile"] == 4].groupby(cluster_col)[val_col].mean()
    q1 = df_ev[df_ev["quartile"] == 1].groupby(cluster_col)[val_col].mean()
    common = q4.index.intersection(q1.index)
    diffs = (q4.loc[common] - q1.loc[common]).to_numpy(dtype="float64")
    if len(diffs) < 3:
        return {"spread_pct": 0.0, "se_pct": 0.0, "t_stat": 0.0, "n_months": int(len(diffs))}
    mean = float(np.mean(diffs))
    se = float(np.std(diffs, ddof=1) / np.sqrt(len(diffs)))
    t_stat = float(mean / se) if se > 0 else 0.0
    return {
        "q4_mean_pct": float(q4.loc[common].mean()) * 100.0,
        "q1_mean_pct": float(q1.loc[common].mean()) * 100.0,
        "spread_pct": mean * 100.0,
        "se_pct": se * 100.0,
        "t_stat": t_stat,
        "n_months": int(len(diffs)),
        "n_events_q4": int((df_ev["quartile"] == 4).sum()),
        "n_events_q1": int((df_ev["quartile"] == 1).sum()),
    }


def main() -> None:
    prices = pd.read_parquet(PRICES_PATH, columns=["date", "cik", "adj_close"])
    prices["date"] = pd.to_datetime(prices["date"]).dt.normalize()
    prices["cik10"] = prices["cik"].astype(str).str.zfill(10)
    prices = prices.sort_values(["cik10", "date"])
    prices["adj_c"] = pd.to_numeric(prices["adj_close"], errors="coerce").where(lambda s: s > 0, np.nan)
    prices["lp"] = np.log(prices["adj_c"])
    prices["lr"] = prices.groupby("cik10")["lp"].diff().clip(-0.35, 0.35)
    mkt_lr = prices.groupby("date")["lr"].mean().rename("mkt_lr")
    prices = prices.merge(mkt_lr, on="date", how="left")
    prices["abn_lr"] = (prices["lr"] - prices["mkt_lr"]).fillna(0.0)

    # Index per issuer
    pmap: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for c10, grp in prices.groupby("cik10", sort=False):
        dts = grp["date"].dt.as_unit("ns").astype("int64").to_numpy()
        cum = np.concatenate([[0.0], np.cumsum(grp["abn_lr"].to_numpy(dtype="float64"))])
        pmap[str(c10)] = (dts, cum)

    # Load all Item 2.02 filings (2009-2025)
    arch = pd.read_parquet(ARCHIVE_PATH)
    e202 = arch[arch["items"].str.contains("2.02", na=False)].copy()
    e202["filing_date"] = pd.to_datetime(e202["filing_date"]).dt.normalize()
    e202 = e202[(e202["filing_date"] >= "2009-02-01") & (e202["filing_date"] <= "2025-10-01")].copy()

    acc = pd.to_datetime(e202["acceptance_datetime"], errors="coerce", utc=True)
    acc_et = acc.dt.tz_convert("America/New_York")
    after_hours = (acc_et.dt.hour >= 16).fillna(False)
    e202["reaction_date"] = e202["filing_date"] + pd.to_timedelta(after_hours.astype(int), unit="D")
    # Deduplicate same issuer same reaction date
    e202 = e202.drop_duplicates(subset=["cik10", "reaction_date"], keep="first")

    ns_day = 86_400_000_000_000
    rows = []
    for c10, r_dt in zip(e202["cik10"].astype(str), e202["reaction_date"]):
        pm = pmap.get(c10)
        if pm is None:
            continue
        p_dts, p_cum = pm
        r_ns = int(r_dt.as_unit("ns").value)
        r_idx = int(np.searchsorted(p_dts, r_ns, side="left"))
        if r_idx < 1 or r_idx + 61 >= len(p_cum):
            continue
        ear_3d = float(p_cum[r_idx + 2] - p_cum[r_idx - 1])
        if not np.isfinite(ear_3d):
            continue
        rec = {
            "cik10": c10,
            "reaction_date": r_dt,
            "year": int(r_dt.year),
            "ym": f"{r_dt.year}-{r_dt.month:02d}",
            "ear_3d": ear_3d,
        }
        for h in HORIZONS:
            # Strictly post-announcement drift: day +2 through day +h (zero overlap with EAR_3d!)
            rec[f"drift_2_{h}"] = float(p_cum[r_idx + h + 1] - p_cum[r_idx + 2])
        rows.append(rec)

    df_ev = pd.DataFrame(rows)
    # Assign quartiles within each calendar year (strictly no future multi-year ranking leak)
    df_ev["quartile"] = df_ev.groupby("year")["ear_3d"].transform(
        lambda s: pd.qcut(s.rank(method="first"), 4, labels=[1, 2, 3, 4]).astype(int)
    )

    print(f"\n=== HIGH-POWER PEAD / EAR EVENT STUDY (2009-2025) ===")
    print(f"Total valid Item 2.02 events: {len(df_ev):,} | Issuers: {df_ev['cik10'].nunique()} | Months: {df_ev['ym'].nunique()}")
    print(f"EAR_3d quartile cutoffs (mean): Q1={df_ev[df_ev['quartile']==1]['ear_3d'].mean()*100:+.2f}% | Q4={df_ev[df_ev['quartile']==4]['ear_3d'].mean()*100:+.2f}%")

    full_results = {}
    print("\n[FULL SAMPLE 2009-2025 — Q4 minus Q1 Post-Earnings Drift (month-clustered SE)]")
    for h in HORIZONS:
        st = _clustered_tstat(df_ev, f"drift_2_{h}")
        full_results[f"drift_2_{h}"] = st
        print(
            f"  +2 -> +{h:2d}d | Q4={st['q4_mean_pct']:+.3f}% | Q1={st['q1_mean_pct']:+.3f}% | "
            f"Q4-Q1={st['spread_pct']:+.3f}% (SE={st['se_pct']:.3f}%, t={st['t_stat']:+.2f}, months={st['n_months']})"
        )

    eras = [
        ("2009-2012", 2009, 2012),
        ("2013-2016", 2013, 2016),
        ("2017-2020", 2017, 2020),
        ("2021-2025", 2021, 2025),
    ]
    era_results = {}
    print("\n[BY ERA — Q4 minus Q1 (+2 -> +60d drift, month-clustered SE)]")
    for lbl, y0, y1 in eras:
        sub = df_ev[(df_ev["year"] >= y0) & (df_ev["year"] <= y1)]
        st21 = _clustered_tstat(sub, "drift_2_21")
        st60 = _clustered_tstat(sub, "drift_2_60")
        era_results[lbl] = {"drift_2_21": st21, "drift_2_60": st60, "n_events": int(len(sub))}
        print(
            f"  {lbl} (n={len(sub):5d}) | +2..+21d: {st21['spread_pct']:+.3f}% (t={st21['t_stat']:+.2f}) | "
            f"+2..+60d: {st60['spread_pct']:+.3f}% (t={st60['t_stat']:+.2f})"
        )

    report = {
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_events": int(len(df_ev)),
        "n_issuers": int(df_ev["cik10"].nunique()),
        "n_months": int(df_ev["ym"].nunique()),
        "full_sample": full_results,
        "by_era": era_results,
    }
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
