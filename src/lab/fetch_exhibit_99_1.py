"""Fast, polite, resumable fetcher for SEC 8-K Item 2.02 Exhibit 99.1 press release texts.

Uses thread-local requests.Session (HTTP keep-alive pooling) + ThreadPoolExecutor
under a shared thread-safe rate limiter (default <= 7.5 req/sec, safely below
SEC's 10 req/sec fair-access cap). Strips HTML into clean text (capped at 40k chars)
and saves incrementally to parquet so it can be paused/resumed anytime.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

from src.lab.fetch_sec_8k_archive import _load_user_agent

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE_PATH = ROOT / "data" / "interim" / "sec_8k_full_archive.parquet"
DEFAULT_OUT = ROOT / "data" / "interim" / "sec_8k_exhibit99_1_sample.parquet"

MAX_TEXT_CHARS = 40000

_TAG_RE = re.compile(r"<(script|style).*?>.*?</\1>", re.IGNORECASE | re.DOTALL)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_EX99_RE = re.compile(r"(ex[-_]?99[-_.]?1|exhibit[-_]?99[-_.]?1|99[-_.]?1|ex991|er|earnings)", re.IGNORECASE)

_TLS = threading.local()


class _RateLimiter:
    """Thread-safe minimum-interval rate limiter."""

    def __init__(self, max_rps: float) -> None:
        self._interval = 1.0 / max(max_rps, 0.5)
        self._lock = threading.Lock()
        self._next_ts = time.monotonic()

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            if now < self._next_ts:
                sleep_for = self._next_ts - now
                self._next_ts += self._interval
            else:
                sleep_for = 0.0
                self._next_ts = now + self._interval
        if sleep_for > 0:
            time.sleep(sleep_for)


def _get_session(ua: str) -> requests.Session:
    sess = getattr(_TLS, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update({"User-Agent": ua, "Accept-Encoding": "gzip, deflate"})
        adapter = requests.adapters.HTTPAdapter(pool_connections=4, pool_maxsize=4)
        sess.mount("https://", adapter)
        _TLS.session = sess
    return sess


def _strip_html(raw: str) -> str:
    txt = _TAG_RE.sub(" ", raw)
    txt = _HTML_TAG_RE.sub(" ", txt)
    txt = html.unescape(txt)
    txt = _WS_RE.sub(" ", txt).strip()
    return txt[:MAX_TEXT_CHARS]


def _pick_exhibit_doc(items: list[dict]) -> str | None:
    """Choose the best Exhibit 99.1 HTML/TXT document from EDGAR index.json."""
    candidates = []
    for it in items:
        name = str(it.get("name", ""))
        low = name.lower()
        if not low.endswith((".htm", ".html", ".txt")):
            continue
        if "index" in low or low.endswith("index.htm"):
            continue
        size = int(it.get("size") or 0)
        if size < 1000:
            continue
        score = 0
        if "99-1" in low or "99_1" in low or "99.1" in low or "991" in low:
            score += 10
        elif "99" in low:
            score += 5
        elif _EX99_RE.search(low):
            score += 3
        if low.endswith((".htm", ".html")):
            score += 1
        candidates.append((score, size, name))
    if not candidates:
        return None
    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return candidates[0][2]


def _fetch_text(url: str, ua: str, limiter: _RateLimiter, timeout: float = 20.0) -> str | None:
    sess = _get_session(ua)
    for attempt in range(3):
        limiter.wait()
        try:
            resp = sess.get(url, timeout=timeout)
            if resp.status_code == 200:
                return resp.text
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (attempt + 1))
                continue
            return None
        except requests.RequestException:
            time.sleep(1.0 * (attempt + 1))
    return None


def _process_one(row_tuple: tuple, ua: str, limiter: _RateLimiter) -> dict:
    cik10, accession_number, filing_date, acceptance_datetime = row_tuple
    cik_int = str(int(str(cik10)))
    acc_nodash = str(accession_number).replace("-", "")
    base_url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_nodash}"

    idx_txt = _fetch_text(f"{base_url}/index.json", ua, limiter)
    doc_name = None
    text = ""
    status = "index_fail"
    if idx_txt:
        try:
            items = json.loads(idx_txt).get("directory", {}).get("item", [])
            doc_name = _pick_exhibit_doc(items)
        except json.JSONDecodeError:
            doc_name = None
        if doc_name:
            doc_txt = _fetch_text(f"{base_url}/{doc_name}", ua, limiter)
            if doc_txt:
                text = _strip_html(doc_txt)
                status = "ok" if len(text) >= 200 else "too_short"
            else:
                status = "doc_fail"
        else:
            status = "no_exhibit"

    return {
        "cik10": str(cik10),
        "accession_number": str(accession_number),
        "filing_date": pd.Timestamp(filing_date),
        "acceptance_datetime": str(acceptance_datetime),
        "doc_name": doc_name or "",
        "status": status,
        "n_chars": len(text),
        "text": text,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-date", default="2024-01-01")
    ap.add_argument("--end-date", default="2025-12-31")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-rps", type=float, default=7.5)
    ap.add_argument("--flush-every", type=int, default=100)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()

    ua = _load_user_agent()
    out_path = Path(args.out)

    arch = pd.read_parquet(ARCHIVE_PATH)
    m = arch["items"].fillna("").str.contains("2.02")
    sub = arch[
        m & (arch["filing_date"] >= pd.Timestamp(args.start_date)) & (arch["filing_date"] <= pd.Timestamp(args.end_date))
    ].sort_values("filing_date", ascending=False)

    existing_keys: set[str] = set()
    rows: list[dict] = []
    if out_path.exists():
        prev = pd.read_parquet(out_path)
        existing_keys = set(prev["accession_number"].astype(str))
        rows = prev.to_dict(orient="records")

    todo_df = sub[~sub["accession_number"].astype(str).isin(existing_keys)].head(args.limit)
    tasks = list(
        zip(
            todo_df["cik10"].astype(str),
            todo_df["accession_number"].astype(str),
            todo_df["filing_date"],
            todo_df["acceptance_datetime"].astype(str),
        )
    )
    print(
        f"Target 2.02 filings: {len(sub)}, already cached: {len(existing_keys)}, "
        f"fetching now: {len(tasks)} (workers={args.workers}, max_rps={args.max_rps})",
        flush=True,
    )
    if not tasks:
        return

    limiter = _RateLimiter(args.max_rps)
    t0 = time.monotonic()
    ok_cnt = 0
    miss_cnt = 0
    done = 0

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_process_one, t, ua, limiter) for t in tasks]
        for fut in as_completed(futures):
            res = fut.result()
            rows.append(res)
            done += 1
            if res["status"] == "ok":
                ok_cnt += 1
            else:
                miss_cnt += 1

            if done % args.flush_every == 0 or done == len(tasks):
                elapsed = max(time.monotonic() - t0, 1e-3)
                rate = done / elapsed
                eta_min = (len(tasks) - done) / max(rate, 1e-6) / 60.0
                out_path.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(rows).to_parquet(out_path, index=False)
                print(
                    f"  [{done}/{len(tasks)}] ok={ok_cnt}, miss={miss_cnt} | "
                    f"{rate:.2f} filings/s | ETA={eta_min:.1f} min",
                    flush=True,
                )

    print(f"Done. Saved {len(rows)} rows to {out_path}", flush=True)


if __name__ == "__main__":
    main()
