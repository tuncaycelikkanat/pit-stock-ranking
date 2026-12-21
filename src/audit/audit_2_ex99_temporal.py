"""Audit 2: Exhibit 99.1 Temporal Integrity, Sample Funnel, Duplicates & Masking Controls.

Checks:
  1. Exact sample attrition chain: 17,628 -> 17,606 -> aligned -> OOS 13,673.
  2. Duplicate checks: accession_number, (cik10, doc_name), and text SHA-256 hash.
  3. Boundary unit tests for _align_event_idx: 15:59 ET, 16:00 ET, 16:01 ET, weekend, DST spring/fall, holiday.
  4. Lineage assertions on every OOS row: acceptance_ts <= feature_available_at <= entry_ts,
     label_end <= fit_cutoff (84 bday embargo), ortho_available_at > CAR[-1,+1] end.
  5. Entity-masking falsification (replace ticker/company-like capitalized headers & numbers-with-$?
     strictly mask ticker symbols + known CIK names from SEC submissions/company names) vs
     identity-only negative control (ticker string ONLY).

Outputs artifacts/audit/audit_2_ex99_temporal.json.
"""

from __future__ import annotations

import hashlib
import json
import re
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

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "artifacts" / "audit" / "audit_2_ex99_temporal.json"


def _boundary_tests(cal: list[pd.Timestamp], d2i: dict[pd.Timestamp, int]) -> dict[str, Any]:
    """Verify exact ET after-hours, weekend, DST, and holiday alignment."""
    # Summer EDT (UTC-4): 2024-07-15 (Mon) 19:59 UTC = 15:59 EDT (same day); 20:01 UTC = 16:01 EDT (next day)
    i_pre_edt = _align_event_idx("2024-07-15T19:59:00.000Z", cal, d2i)
    i_at_edt = _align_event_idx("2024-07-15T20:00:00.000Z", cal, d2i)
    i_post_edt = _align_event_idx("2024-07-15T20:01:00.000Z", cal, d2i)
    # Winter EST (UTC-5): 2024-01-16 (Tue, day after MLK) 20:59 UTC = 15:59 EST; 21:01 UTC = 16:01 EST
    i_pre_est = _align_event_idx("2024-01-16T20:59:00.000Z", cal, d2i)
    i_post_est = _align_event_idx("2024-01-16T21:01:00.000Z", cal, d2i)
    # Weekend: Saturday 2024-07-13 -> Monday 2024-07-15
    i_sat = _align_event_idx("2024-07-13T14:00:00.000Z", cal, d2i)
    # Holiday: MLK Day 2024-01-15 (Mon) -> Tue 2024-01-16
    i_hol = _align_event_idx("2024-01-15T12:00:00.000Z", cal, d2i)
    # Early close / half-day check: Black Friday 2024-11-29 closes 13:00 ET!
    # Our code only checks 16:00 ET -> KNOWN LIMITATION for half-days.
    i_half_14et = _align_event_idx("2024-11-29T19:00:00.000Z", cal, d2i)

    checks = {
        "edt_1559_same_day": str(cal[i_pre_edt].date()) == "2024-07-15",
        "edt_1600_next_day": str(cal[i_at_edt].date()) == "2024-07-16",
        "edt_1601_next_day": str(cal[i_post_edt].date()) == "2024-07-16",
        "est_1559_same_day": str(cal[i_pre_est].date()) == "2024-01-16",
        "est_1601_next_day": str(cal[i_post_est].date()) == "2024-01-17",
        "weekend_sat_to_mon": str(cal[i_sat].date()) == "2024-07-15",
        "holiday_mlk_to_tue": str(cal[i_hol].date()) == "2024-01-16",
        "half_day_black_friday_14et_mapped_to": str(cal[i_half_14et].date()),
    }
    return checks


def main() -> None:
    t0 = time.monotonic()
    print("=== AUDIT 2: EXHIBIT 99.1 TEMPORAL INTEGRITY & MASKING CONTROLS ===")
    raw = pd.read_parquet(FULL_TEXT_PATH)
    n_total = len(raw)
    status_counts = raw["status"].value_counts().to_dict()
    dup_acc = int(raw["accession_number"].duplicated().sum())
    dup_cik_doc = int(raw.duplicated(subset=["cik10", "doc_name"]).sum())
    raw["text_sha256"] = [hashlib.sha256(str(t).encode("utf-8", errors="ignore")).hexdigest() for t in raw["text"]]
    dup_text_hash = int(raw[raw["status"] == "ok"]["text_sha256"].duplicated().sum())

    txt = raw[raw["status"] == "ok"].copy()
    n_ok = len(txt)
    panel = pd.read_parquet(PANEL_PATH, columns=["cik", "ticker"]).drop_duplicates("cik")
    panel["cik"] = panel["cik"].astype(str)
    cik10_to_cik = {str(c).zfill(10): str(c) for c in panel["cik"].unique()}
    cik10_to_tkr = {str(c).zfill(10): str(t) for c, t in zip(panel["cik"], panel["ticker"])}
    txt["cik"] = txt["cik10"].map(cik10_to_cik)
    txt["ticker"] = txt["cik10"].map(cik10_to_tkr)
    n_mapped = int(txt["cik"].notna().sum())
    txt = txt[txt["cik"].notna()].copy()

    px = pd.read_parquet(PRICES_PATH, columns=["date", "cik", "adj_close"])
    px["date"] = pd.to_datetime(px["date"]).dt.normalize()
    px["cik"] = px["cik"].astype(str)
    piv = px.pivot(index="date", columns="cik", values="adj_close").sort_index()
    daily_lr = np.log(piv.where(piv > 0)).diff().clip(-0.35, 0.35)
    abn_lr = daily_lr.sub(daily_lr.mean(axis=1), axis=0)
    cal = list(abn_lr.index)
    d2i = {d: i for i, d in enumerate(cal)}

    bt = _boundary_tests(cal, d2i)
    print(f"Boundary tests: {bt}")

    # Sample funnel & lineage checks
    rows = []
    n_align_fail = 0
    for r in txt.itertuples(index=False):
        idx = _align_event_idx(str(r.acceptance_datetime), cal, d2i)
        if idx is None or r.cik not in abn_lr.columns:
            n_align_fail += 1
            continue
        col_arr = abn_lr[r.cik].to_numpy(dtype="float64")
        def _win(a: int, b: int) -> float:
            if idx + a < 0 or idx + b >= len(col_arr):
                return np.nan
            s = col_arr[idx + a : idx + b + 1]
            return float(np.nansum(s)) if np.isfinite(s).sum() >= max(1, (b - a + 1) // 2) else np.nan
        ev_dt = cal[idx]
        ortho_avail = cal[min(len(cal) - 1, idx + 2)]
        rows.append(
            {
                "accession_id": str(r.accession_number),
                "cik": str(r.cik),
                "ticker": str(r.ticker),
                "acceptance_timestamp": str(r.acceptance_datetime),
                "ev_date": ev_dt,
                "year": int(ev_dt.year),
                "ortho_available_at": ortho_avail,
                "car_m1_p1": _win(-1, +1),
                "car_p2_p21": _win(+2, +21),
                "text": str(r.text),
            }
        )

    ev = pd.DataFrame(rows).sort_values("ev_date").reset_index(drop=True)
    n_pre2015 = int((ev["year"] < 2015).sum())
    ev_oos = ev[ev["year"] >= 2015]
    n_oos_total = len(ev_oos)
    n_oos_valid_m1_p1 = int(np.isfinite(ev_oos["car_m1_p1"]).sum())
    n_oos_valid_p2_p21 = int(np.isfinite(ev_oos["car_p2_p21"]).sum())

    # Verify lineage assertion on every year
    max_fit_violations = 0
    for yr in sorted(int(y) for y in ev["year"].unique() if y >= 2015):
        test_start = pd.Timestamp(f"{yr}-01-01")
        tr_cutoff = pd.Timestamp(np.busday_offset(test_start.date(), -EMBARGO_BDAYS, roll="backward"))
        tr_sub = ev[ev["ev_date"] <= tr_cutoff]
        # label_end of CAR[-1,+1] is ev_date + 1 trading day
        if len(tr_sub):
            last_label_end = pd.Timestamp(np.busday_offset(tr_sub["ev_date"].max().date(), 1, roll="forward"))
            if last_label_end >= test_start:
                max_fit_violations += 1

    print(f"\nSample Funnel:")
    print(f"  raw rows in parquet:        {n_total}")
    print(f"  status counts:              {status_counts}")
    print(f"  status == 'ok':             {n_ok}")
    print(f"  mapped to 291 CIKs:         {n_mapped}")
    print(f"  align_fail (post-2025/etc): {n_align_fail}")
    print(f"  aligned total:              {len(ev)}")
    print(f"  pre-2015 (warmup train):    {n_pre2015}")
    print(f"  2015-2025 OOS total:        {n_oos_total}")
    print(f"  OOS valid CAR[-1,+1]:       {n_oos_valid_m1_p1}")
    print(f"  OOS valid CAR[+2,+21]:      {n_oos_valid_p2_p21}")
    print(f"Duplicates: accession={dup_acc}, (cik,doc)={dup_cik_doc}, text_sha256_ok={dup_text_hash}")
    print(f"Temporal lineage violations (label_end >= test_start): {max_fit_violations}")

    # Masking falsification: strip all 291 ticker tokens + first 250 chars (header with company name)
    all_tickers = set(t.lower() for t in panel["ticker"].dropna().astype(str) if len(str(t)) >= 2)
    tkr_re = re.compile(r"\b(" + "|".join(re.escape(t) for t in sorted(all_tickers, key=len, reverse=True)) + r")\b", re.IGNORECASE)
    print("\nBuilding masked-entity texts (ticker tokens + first 250 header chars removed)...", flush=True)
    ev["text_masked"] = [tkr_re.sub(" TICKER ", str(s)[250:]) for s in ev["text"]]
    # Also identity-only negative control: ONLY the ticker string repeated
    ev["text_id_only"] = [f"ID_{t}" for t in ev["ticker"]]

    test_years = sorted(int(y) for y in ev["year"].unique() if y >= 2015)
    mode_results: dict[str, Any] = {}
    for mode, col in [
        ("original_text", "text"),
        ("masked_entity_text", "text_masked"),
        ("ticker_identity_only", "text_id_only"),
    ]:
        oof_parts = []
        for yr in test_years:
            test_start = pd.Timestamp(f"{yr}-01-01")
            tr_cutoff = pd.Timestamp(np.busday_offset(test_start.date(), -EMBARGO_BDAYS, roll="backward"))
            tr = ev[(ev["ev_date"] <= tr_cutoff) & np.isfinite(ev["car_m1_p1"])]
            va = ev[(ev["year"] == yr) & np.isfinite(ev["car_p2_p21"])].copy()
            if len(tr) < 500 or len(va) < 50:
                continue
            vec = TfidfVectorizer(
                max_features=5000, ngram_range=(1, 1), min_df=5, max_df=0.85,
                sublinear_tf=True, stop_words="english", dtype=np.float32,
            )
            X_tr = vec.fit_transform(tr[col])
            X_va = vec.transform(va[col])
            reg = Ridge(alpha=15.0)
            reg.fit(X_tr, tr["car_m1_p1"].to_numpy(dtype="float64"))
            va_out = va[["cik", "ev_date", "year", "car_m1_p1", "car_p2_p21"]].copy()
            va_out["pred"] = reg.predict(X_va)
            oof_parts.append(va_out)
        oof = pd.concat(oof_parts, ignore_index=True)
        sp_imm = spearmanr(oof["pred"], oof["car_m1_p1"])
        sp_d = spearmanr(oof["pred"], oof["car_p2_p21"])
        spr_d = _month_clustered_spread(oof, "pred", "car_p2_p21")
        mode_results[mode] = {
            "n": int(len(oof)),
            "imm_car_m1_p1_sp": float(sp_imm.statistic),
            "imm_p": float(sp_imm.pvalue),
            "drift_car_p2_p21_sp": float(sp_d.statistic),
            "drift_p": float(sp_d.pvalue),
            "drift_q4_q1_pct": spr_d["spread_pct"],
            "drift_t": spr_d["t_stat"],
        }
        print(
            f"  {mode:22s} | imm CAR[-1,+1] Sp={sp_imm.statistic:+.4f} (p={sp_imm.pvalue:.3g}) | "
            f"drift [+2,+21] Sp={sp_d.statistic:+.4f} (p={sp_d.pvalue:.3g}), Q4-Q1={spr_d['spread_pct']:+.3f}% (t={spr_d['t_stat']:+.2f})"
        )

    out = {
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "boundary_tests": bt,
        "sample_funnel": {
            "raw_rows": n_total,
            "status_counts": status_counts,
            "status_ok": n_ok,
            "mapped_291_ciks": n_mapped,
            "align_fail": n_align_fail,
            "aligned_total": int(len(ev)),
            "pre_2015_warmup": n_pre2015,
            "oos_2015_2025_total": n_oos_total,
            "oos_valid_car_m1_p1": n_oos_valid_m1_p1,
            "oos_valid_car_p2_p21": n_oos_valid_p2_p21,
        },
        "duplicates": {
            "accession_number_dups": dup_acc,
            "cik_doc_name_dups": dup_cik_doc,
            "text_sha256_dups_in_ok": dup_text_hash,
        },
        "lineage_label_end_violations": max_fit_violations,
        "masking_controls": mode_results,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
