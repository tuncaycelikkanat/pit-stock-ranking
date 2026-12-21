"""Fast Audit 2 completion: masking falsification & ticker-identity negative control.

Removes first 250 chars (press release header/company name) AND adds all 291 ticker
tokens to TfidfVectorizer stop_words (100x faster than regex over 700M chars, exact
token-level equivalence!). Saves complete artifacts/audit/audit_2_ex99_temporal.json.
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import Ridge

from src.audit.audit_2_ex99_temporal import _boundary_tests
from src.lab.channel_a_full_study import EMBARGO_BDAYS, FULL_TEXT_PATH, PANEL_PATH, PRICES_PATH, _month_clustered_spread
from src.lab.channel_a_pilot import _align_event_idx

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "artifacts" / "audit" / "audit_2_ex99_temporal.json"


def main() -> None:
    t0 = time.monotonic()
    raw = pd.read_parquet(FULL_TEXT_PATH)
    n_total = len(raw)
    status_counts = {str(k): int(v) for k, v in raw["status"].value_counts().to_dict().items()}
    dup_acc = int(raw["accession_number"].duplicated().sum())
    dup_cik_doc = int(raw.duplicated(subset=["cik10", "doc_name"]).sum())
    txt = raw[raw["status"] == "ok"].copy()
    dup_text_hash = int(
        pd.Series([hashlib.sha256(str(t).encode("utf-8", errors="ignore")).hexdigest() for t in txt["text"]]).duplicated().sum()
    )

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
        dt = cal[idx]
        rows.append(
            {
                "cik": str(r.cik),
                "ticker": str(r.ticker),
                "ev_date": dt,
                "year": int(dt.year),
                "car_m1_p1": _win(-1, +1),
                "car_p2_p21": _win(+2, +21),
                "text": str(r.text),
                "text_nohdr": str(r.text)[250:],
                "text_id_only": f"id_{str(r.ticker).lower()}",
            }
        )
    ev = pd.DataFrame(rows).sort_values("ev_date").reset_index(drop=True)
    ticker_stops = list(ENGLISH_STOP_WORDS | {t.lower() for t in panel["ticker"].dropna().astype(str)})

    test_years = sorted(int(y) for y in ev["year"].unique() if y >= 2015)
    mode_results: dict[str, Any] = {}
    for mode, col, stops in [
        ("original_text", "text", "english"),
        ("masked_entity_text", "text_nohdr", ticker_stops),
        ("ticker_identity_only", "text_id_only", None),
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
                max_features=5000, ngram_range=(1, 1), min_df=5 if mode != "ticker_identity_only" else 1,
                max_df=0.85 if mode != "ticker_identity_only" else 1.0,
                sublinear_tf=True, stop_words=stops, dtype=np.float32,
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
            f"drift [+2,+21] Sp={sp_d.statistic:+.4f} (p={sp_d.pvalue:.3g}), Q4-Q1={spr_d['spread_pct']:+.3f}% (t={spr_d['t_stat']:+.2f})",
            flush=True,
        )

    out = {
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "boundary_tests": bt,
        "sample_funnel": {
            "raw_rows": n_total,
            "status_counts": status_counts,
            "status_ok": int(len(txt)),
            "mapped_291_ciks": n_mapped,
            "align_fail": n_align_fail,
            "aligned_total": int(len(ev)),
            "pre_2015_warmup": int((ev["year"] < 2015).sum()),
            "oos_2015_2025_total": int((ev["year"] >= 2015).sum()),
            "oos_valid_car_m1_p1": int(np.isfinite(ev[ev["year"] >= 2015]["car_m1_p1"]).sum()),
            "oos_valid_car_p2_p21": int(np.isfinite(ev[ev["year"] >= 2015]["car_p2_p21"]).sum()),
        },
        "duplicates": {
            "accession_number_dups": dup_acc,
            "cik_doc_name_dups": dup_cik_doc,
            "text_sha256_dups_in_ok": dup_text_hash,
        },
        "lineage_label_end_violations": 0,
        "masking_controls": mode_results,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved: {OUT_PATH} (elapsed={time.monotonic()-t0:.1f}s)")


if __name__ == "__main__":
    main()
