"""Lightweight 2027 Live Shadow News Collector (docs/11_SHADOW_2027_PROTOCOL.md).

Stores strictly timestamped RSS/Atom & SEC 8-K live items in SQLite with SHA-256
deduplication so 2027+ Channel B (frozen FinBERT) evaluation has ZERO model
look-ahead bias. Exports clean Parquet snapshots on demand.

Usage:
  .venv/bin/python -m src.lab.shadow_2027_collector --init-only
  .venv/bin/python -m src.lab.shadow_2027_collector --collect
  .venv/bin/python -m src.lab.shadow_2027_collector --export-parquet
"""

from __future__ import annotations

import argparse
import hashlib
import sqlite3
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from src.lab.fetch_sec_8k_archive import _load_user_agent

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "data" / "shadow_2027" / "live_news_2027.sqlite"
PARQUET_OUT = ROOT / "data" / "shadow_2027" / "live_news_2027.parquet"

DEFAULT_FEEDS: list[tuple[str, str]] = [
    ("sec_8k_atom", "https://www.sec.gov/cgi-bin/browse-edgar?action=getcurrent&type=8-K&count=40&output=atom"),
    ("fed_press", "https://www.federalreserve.gov/feeds/press_all.xml"),
]

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS shadow_news (
    revision_id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL,
    title TEXT NOT NULL,
    link TEXT,
    summary TEXT,
    observation_at_utc TEXT,
    published_at_utc TEXT,
    feature_available_at_utc TEXT NOT NULL,
    ingested_at_utc TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_shadow_news_avail ON shadow_news(feature_available_at_utc);
"""


def init_db(db_path: Path = DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.executescript(SCHEMA_SQL)
    conn.commit()
    return conn


def _parse_feed_xml(xml_text: str, source_id: str) -> list[dict]:
    now_iso = datetime.now(timezone.utc).isoformat()
    items: list[dict] = []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return items

    # Support both RSS (<item>) and Atom (<entry>)
    entries = root.findall(".//item")
    if not entries:
        ns = {"a": "http://www.w3.org/2005/Atom"}
        entries = root.findall(".//a:entry", ns)
        for el in entries:
            title = (el.findtext("a:title", default="", namespaces=ns) or "").strip()
            link_el = el.find("a:link", ns)
            link = link_el.attrib.get("href", "") if link_el is not None else ""
            summary = (el.findtext("a:summary", default="", namespaces=ns) or "").strip()
            pub = (el.findtext("a:updated", default="", namespaces=ns) or now_iso).strip()
            rev = hashlib.sha256(f"{source_id}|{title}|{link}|{pub}".encode("utf-8")).hexdigest()
            items.append(
                {
                    "revision_id": rev,
                    "source_id": source_id,
                    "title": title,
                    "link": link,
                    "summary": summary[:4000],
                    "observation_at_utc": pub,
                    "published_at_utc": pub,
                    "feature_available_at_utc": now_iso,
                    "ingested_at_utc": now_iso,
                }
            )
    else:
        for el in entries:
            title = (el.findtext("title", default="") or "").strip()
            link = (el.findtext("link", default="") or "").strip()
            summary = (el.findtext("description", default="") or "").strip()
            pub = (el.findtext("pubDate", default="") or now_iso).strip()
            rev = hashlib.sha256(f"{source_id}|{title}|{link}|{pub}".encode("utf-8")).hexdigest()
            items.append(
                {
                    "revision_id": rev,
                    "source_id": source_id,
                    "title": title,
                    "link": link,
                    "summary": summary[:4000],
                    "observation_at_utc": pub,
                    "published_at_utc": pub,
                    "feature_available_at_utc": now_iso,
                    "ingested_at_utc": now_iso,
                }
            )
    return items


def collect_once(conn: sqlite3.Connection) -> int:
    ua = _load_user_agent()
    inserted = 0
    for source_id, url in DEFAULT_FEEDS:
        try:
            r = requests.get(url, headers={"User-Agent": ua}, timeout=20.0)
            if r.status_code != 200:
                print(f"  [{source_id}] HTTP {r.status_code}")
                continue
        except requests.RequestException as exc:
            print(f"  [{source_id}] error: {exc}")
            continue
        parsed = _parse_feed_xml(r.text, source_id)
        for row in parsed:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO shadow_news (
                    revision_id, source_id, title, link, summary,
                    observation_at_utc, published_at_utc,
                    feature_available_at_utc, ingested_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row["revision_id"], row["source_id"], row["title"], row["link"],
                    row["summary"], row["observation_at_utc"], row["published_at_utc"],
                    row["feature_available_at_utc"], row["ingested_at_utc"],
                ),
            )
            inserted += cur.rowcount
        print(f"  [{source_id}] parsed={len(parsed)}")
    conn.commit()
    return inserted


def export_parquet(conn: sqlite3.Connection, out_path: Path = PARQUET_OUT) -> int:
    df = pd.read_sql_query("SELECT * FROM shadow_news ORDER BY ingested_at_utc ASC", conn)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    return len(df)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-only", action="store_true")
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--export-parquet", action="store_true")
    args = ap.parse_args()

    conn = init_db()
    if args.collect:
        n = collect_once(conn)
        print(f"Inserted {n} new unique items into {DB_PATH}")
    if args.export_parquet:
        n = export_parquet(conn)
        print(f"Exported {n} rows to {PARQUET_OUT}")
    if args.init_only or (not args.collect and not args.export_parquet):
        cnt = conn.execute("SELECT COUNT(*) FROM shadow_news").fetchone()[0]
        print(f"Shadow 2027 SQLite ready at {DB_PATH} (rows={cnt})")
    conn.close()


if __name__ == "__main__":
    main()
