"""Point-in-time SEC 8-K material-event features (``news_company`` block).

Extracts strictly causal event counts, burst ratios, recency, and item-code
flags from the already-cached ``data/raw/sec/submissions_CIK*.json`` files.

Every feature on forecast date ``t`` uses ONLY ``8-K`` / ``8-K/A`` filings
with ``filingDate < t`` (strictly prior to forecast date) to guarantee zero
look-ahead leakage.

Note on coverage: SEC ``submissions`` JSON stores the most recent ~1,000
filings under ``filings.recent``. Active issuers have older filings rolled
into archive chunks not cached locally. ``ev_8k_covered`` explicitly marks
whether the issuer's cached filing history spans at least 63 calendar days
before ``t``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SEC_RAW_DIR = ROOT / "data" / "raw" / "sec"

NEWS_COMPANY_COLS: list[str] = [
    "ev_8k_covered",
    "ev_8k_cnt_21d",
    "ev_8k_cnt_63d",
    "ev_8k_cnt_126d",
    "ev_8k_shock_21_126",
    "ev_days_since_8k",
    "ev_8k_earnings_202_63d",
    "ev_8k_material_101_63d",
    "ev_8k_ma_201_63d",
    "ev_8k_exec_502_63d",
    "ev_8k_restatement_402_126d",
    "ev_8k_other_801_63d",
    "ev_8k_regfd_701_63d",
    "ev_8k_restruct_205_126d",
]


def _parse_items(raw: Any) -> set[str]:
    if raw is None:
        return set()
    if isinstance(raw, list):
        return {str(x).strip() for x in raw if str(x).strip()}
    if isinstance(raw, str):
        return {x.strip() for x in raw.split(",") if x.strip()}
    return set()


def _load_issuer_8k_events(
    ciks: set[str],
    sec_dir: Path = SEC_RAW_DIR,
) -> dict[str, tuple[pd.Timestamp, np.ndarray, list[set[str]]]]:
    """Return {cik10: (earliest_any_filing_ts, sorted_8k_dates_ns, items_list)}."""
    out: dict[str, tuple[pd.Timestamp, np.ndarray, list[set[str]]]] = {}
    for path in sorted(sec_dir.glob("submissions_CIK*.json")):
        cik10 = path.stem.split("CIK")[1].zfill(10)
        if cik10 not in ciks:
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        recent = data.get("filings", {}).get("recent", {})
        f_dates = recent.get("filingDate", [])
        forms = recent.get("form", [])
        items_col = recent.get("items", [None] * len(f_dates))
        if not f_dates:
            continue
        earliest_any = pd.Timestamp(min(f_dates)).normalize()

        events: list[tuple[pd.Timestamp, set[str]]] = []
        for fd, fm, it in zip(f_dates, forms, items_col):
            if fm not in ("8-K", "8-K/A"):
                continue
            events.append((pd.Timestamp(fd).normalize(), _parse_items(it)))

        events.sort(key=lambda x: x[0])
        if events:
            arr_dates = np.array(
                [e[0].as_unit("ns").value for e in events], dtype=np.int64
            )
            arr_items = [e[1] for e in events]
        else:
            arr_dates = np.array([], dtype=np.int64)
            arr_items = []
        out[cik10] = (earliest_any.as_unit("ns"), arr_dates, arr_items)
    return out


def compute_8k_features_for_panel(
    panel_keys: pd.DataFrame,
    sec_dir: Path = SEC_RAW_DIR,
) -> pd.DataFrame:
    """Compute strictly causal SEC 8-K event features aligned to ``(date, cik)``.

    ``panel_keys`` must contain columns ``date`` and ``cik``.
    """
    keys = panel_keys[["date", "cik"]].copy()
    keys["date"] = pd.to_datetime(keys["date"]).dt.normalize()
    keys["cik_raw"] = keys["cik"].astype(str)
    keys["cik10"] = keys["cik_raw"].str.zfill(10)

    ciks = set(keys["cik10"].unique())
    ev_map = _load_issuer_8k_events(ciks, sec_dir=sec_dir)

    n = len(keys)
    mat = np.zeros((n, len(NEWS_COMPANY_COLS)), dtype="float64")
    col_idx = {c: i for i, c in enumerate(NEWS_COMPANY_COLS)}

    ns_day = 86_400_000_000_000
    d_ns = keys["date"].dt.as_unit("ns").astype("int64").to_numpy()
    cik10_arr = keys["cik10"].to_numpy()

    for i in range(n):
        rec = ev_map.get(cik10_arr[i])
        if rec is None:
            mat[i, col_idx["ev_days_since_8k"]] = 365.0 / 90.0
            continue
        earliest_any, arr_dates, arr_items = rec
        t = int(d_ns[i])

        # Covered if cached recent history starts >= 63 calendar days before t
        covered = 1.0 if earliest_any.value <= (t - 63 * ns_day) else 0.0
        mat[i, col_idx["ev_8k_covered"]] = covered

        if len(arr_dates) == 0:
            mat[i, col_idx["ev_days_since_8k"]] = 365.0 / 90.0
            continue

        # Strictly BEFORE t (filingDate < t)
        end = int(np.searchsorted(arr_dates, t, side="left"))
        if end == 0:
            mat[i, col_idx["ev_days_since_8k"]] = 365.0 / 90.0
            continue

        days_since = min(365.0, float((t - arr_dates[end - 1]) / ns_day))
        mat[i, col_idx["ev_days_since_8k"]] = days_since / 90.0

        s21 = int(np.searchsorted(arr_dates, t - 21 * ns_day, side="left"))
        s63 = int(np.searchsorted(arr_dates, t - 63 * ns_day, side="left"))
        s126 = int(np.searchsorted(arr_dates, t - 126 * ns_day, side="left"))

        c21 = float(end - s21)
        c63 = float(end - s63)
        c126 = float(end - s126)

        mat[i, col_idx["ev_8k_cnt_21d"]] = c21
        mat[i, col_idx["ev_8k_cnt_63d"]] = c63
        mat[i, col_idx["ev_8k_cnt_126d"]] = c126
        mat[i, col_idx["ev_8k_shock_21_126"]] = c21 / (c126 / 6.0 + 0.5)

        e202 = e101 = e201 = e502 = e801 = e701 = 0.0
        for j in range(s63, end):
            its = arr_items[j]
            if "2.02" in its:
                e202 += 1.0
            if "1.01" in its:
                e101 += 1.0
            if "2.01" in its:
                e201 += 1.0
            if "5.02" in its:
                e502 += 1.0
            if "8.01" in its:
                e801 += 1.0
            if "7.01" in its:
                e701 += 1.0

        e402 = e205 = 0.0
        for j in range(s126, end):
            its = arr_items[j]
            if "4.02" in its:
                e402 += 1.0
            if "2.05" in its:
                e205 += 1.0

        mat[i, col_idx["ev_8k_earnings_202_63d"]] = e202
        mat[i, col_idx["ev_8k_material_101_63d"]] = e101
        mat[i, col_idx["ev_8k_ma_201_63d"]] = e201
        mat[i, col_idx["ev_8k_exec_502_63d"]] = e502
        mat[i, col_idx["ev_8k_other_801_63d"]] = e801
        mat[i, col_idx["ev_8k_regfd_701_63d"]] = e701
        mat[i, col_idx["ev_8k_restatement_402_126d"]] = e402
        mat[i, col_idx["ev_8k_restruct_205_126d"]] = e205

    res = pd.DataFrame(mat, columns=NEWS_COMPANY_COLS)
    res.insert(0, "cik", keys["cik_raw"].to_numpy())
    res.insert(0, "date", keys["date"].to_numpy())
    return res
