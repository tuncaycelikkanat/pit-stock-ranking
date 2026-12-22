"""Download full historical SEC submissions archive pages for the 291 frozen CIKs.

Reads ``filings.files`` from each cached ``data/raw/sec/submissions_CIK*.json``,
downloads missing archive JSONs from ``https://data.sec.gov/submissions/{name}``
at a polite rate (<= 8 req/sec) using ``SEC_USER_AGENT`` from ``.env``, and
consolidates ALL ``8-K`` / ``8-K/A`` filings (including ``acceptanceDateTime``
for proper after-hours PIT reaction timing) into
``data/interim/sec_8k_full_archive.parquet``.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PANEL_PATH = ROOT / "data" / "processed" / "panel_full.parquet"
SEC_DIR = ROOT / "data" / "raw" / "sec"
ARCHIVE_DIR = SEC_DIR / "archives"
OUT_PARQUET = ROOT / "data" / "interim" / "sec_8k_full_archive.parquet"
ENV_PATH = ROOT / ".env"

MIN_INTERVAL_SEC = 0.13  # ~7.7 req/sec, safely below SEC 10 req/sec limit


def _load_user_agent() -> str:
    ua = os.environ.get("SEC_USER_AGENT", "").strip()
    if ua:
        return ua
    if ENV_PATH.exists():
        for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == "SEC_USER_AGENT":
                return v.strip().strip('"').strip("'")
    raise SystemExit("SEC_USER_AGENT not found in environment or .env")


def _extract_8k_rows(cik10: str, obj: dict, source: str) -> list[dict]:
    f_dates = obj.get("filingDate", [])
    forms = obj.get("form", [])
    items_col = obj.get("items", [None] * len(f_dates))
    acc_dt = obj.get("acceptanceDateTime", [""] * len(f_dates))
    acc_no = obj.get("accessionNumber", [""] * len(f_dates))
    rows = []
    for fd, fm, it, adt, ano in zip(f_dates, forms, items_col, acc_dt, acc_no):
        if fm not in ("8-K", "8-K/A"):
            continue
        if isinstance(it, list):
            it_str = ",".join(str(x).strip() for x in it if str(x).strip())
        elif isinstance(it, str):
            it_str = it
        else:
            it_str = ""
        rows.append(
            {
                "cik10": cik10,
                "accession_number": str(ano),
                "form": str(fm),
                "filing_date": str(fd),
                "acceptance_datetime": str(adt or ""),
                "items": it_str,
                "source": source,
            }
        )
    return rows


def main() -> None:
    ua = _load_user_agent()
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)

    panel = pd.read_parquet(PANEL_PATH, columns=["cik"])
    ciks = sorted(panel["cik"].astype(str).str.zfill(10).unique())
    ciks_set = set(ciks)

    # Collect archive file names per CIK
    todo: list[tuple[str, str]] = []
    for cik10 in ciks:
        sub_path = SEC_DIR / f"submissions_CIK{cik10}.json"
        if not sub_path.exists():
            continue
        data = json.loads(sub_path.read_text(encoding="utf-8"))
        for entry in data.get("filings", {}).get("files", []):
            name = entry.get("name", "")
            if name:
                todo.append((cik10, name))

    print(f"Found {len(todo)} archive JSON files across {len(ciks_set)} CIKs.")
    downloaded = 0
    skipped = 0
    failed = 0
    last_req = 0.0

    for idx, (cik10, name) in enumerate(todo, start=1):
        out_path = ARCHIVE_DIR / name
        if out_path.exists() and out_path.stat().st_size > 10:
            skipped += 1
            continue

        wait = MIN_INTERVAL_SEC - (time.monotonic() - last_req)
        if wait > 0:
            time.sleep(wait)

        url = f"https://data.sec.gov/submissions/{name}"
        req = urllib.request.Request(
            url,
            headers={"User-Agent": ua, "Accept-Encoding": "identity"},
        )
        ok = False
        for attempt in range(3):
            try:
                last_req = time.monotonic()
                with urllib.request.urlopen(req, timeout=20) as resp:
                    payload = resp.read()
                out_path.write_bytes(payload)
                downloaded += 1
                ok = True
                break
            except (urllib.error.URLError, TimeoutError, OSError):
                time.sleep(0.5 * (attempt + 1))
        if not ok:
            failed += 1
        if idx % 100 == 0 or idx == len(todo):
            print(
                f"  Progress {idx}/{len(todo)} | downloaded={downloaded} "
                f"cached={skipped} failed={failed}",
                flush=True,
            )

    # Consolidate ALL 8-K filings (recent + archives)
    all_rows: list[dict] = []
    for cik10 in ciks:
        sub_path = SEC_DIR / f"submissions_CIK{cik10}.json"
        if not sub_path.exists():
            continue
        data = json.loads(sub_path.read_text(encoding="utf-8"))
        recent = data.get("filings", {}).get("recent", {})
        all_rows.extend(_extract_8k_rows(cik10, recent, "recent"))
        for entry in data.get("filings", {}).get("files", []):
            name = entry.get("name", "")
            arch_path = ARCHIVE_DIR / name
            if arch_path.exists() and arch_path.stat().st_size > 10:
                try:
                    arch = json.loads(arch_path.read_text(encoding="utf-8"))
                    all_rows.extend(_extract_8k_rows(cik10, arch, name))
                except Exception:
                    pass

    df = pd.DataFrame(all_rows)
    df = df.drop_duplicates(subset=["cik10", "accession_number"], keep="first")
    df["filing_date"] = pd.to_datetime(df["filing_date"]).dt.normalize()
    df = df.sort_values(["cik10", "filing_date"]).reset_index(drop=True)
    OUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_PARQUET, index=False)

    e202 = df[df["items"].str.contains("2.02", na=False)]
    print(
        f"\nSaved: {OUT_PARQUET} | total_8k={len(df)} | item_202={len(e202)} | "
        f"ciks={df['cik10'].nunique()} | "
        f"min_date={df['filing_date'].min().date()} | max_date={df['filing_date'].max().date()}"
    )


if __name__ == "__main__":
    main()
