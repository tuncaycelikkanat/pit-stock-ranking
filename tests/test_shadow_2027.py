"""Offline unit tests for 2027 live shadow news collector and FinBERT scorer."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

import src.pit_rank as pit_rank
from src.lab.shadow_2027_collector import _parse_feed_xml, init_db
from src.lab.shadow_2027_finbert import (
    ensure_finbert_schema,
    export_scored_parquet,
    extract_cik_from_item,
    mask_company_entities,
    score_unscored_rows,
)

runner = CliRunner()

SAMPLE_ATOM = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <title>8-K - Apple Inc. (0000320193) (Filer)</title>
    <link href="https://www.sec.gov/Archives/edgar/data/320193/000032019327000001/index.htm"/>
    <summary>Item 2.02 Results of Operations for AAPL.</summary>
    <updated>2027-01-28T21:30:00Z</updated>
  </entry>
</feed>
"""

SAMPLE_RSS = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel>
  <item>
    <title>Federal Reserve issues FOMC statement</title>
    <link>https://www.federalreserve.gov/newsevents/pressreleases/monetary20270127a.htm</link>
    <description>Interest rates held steady.</description>
    <pubDate>Wed, 27 Jan 2027 19:00:00 GMT</pubDate>
  </item>
</channel></rss>
"""


def test_shadow_db_init_and_dedup(tmp_path: Path) -> None:
    db_path = tmp_path / "live_news_2027.sqlite"
    conn = init_db(db_path)
    try:
        rows = _parse_feed_xml(SAMPLE_ATOM, "sec_8k_atom") + _parse_feed_xml(SAMPLE_RSS, "fed_press")
        assert len(rows) == 2

        for _ in range(2):
            for r in rows:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO shadow_news (
                        revision_id, source_id, title, link, summary,
                        observation_at_utc, published_at_utc,
                        feature_available_at_utc, ingested_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        r["revision_id"], r["source_id"], r["title"], r["link"],
                        r["summary"], r["observation_at_utc"], r["published_at_utc"],
                        r["feature_available_at_utc"], r["ingested_at_utc"],
                    ),
                )
        conn.commit()
        count = conn.execute("SELECT COUNT(*) FROM shadow_news").fetchone()[0]
        assert count == 2
    finally:
        conn.close()


def test_extract_cik_and_mask_entities() -> None:
    assert extract_cik_from_item("8-K - Apple Inc. (0000320193) (Filer)", "") == "0000320193"
    assert (
        extract_cik_from_item(
            "8-K Filing",
            "https://www.sec.gov/Archives/edgar/data/789019/000078901927000002/index.htm",
        )
        == "0000789019"
    )
    assert extract_cik_from_item("Federal Reserve statement", "https://www.federalreserve.gov/") is None

    masked = mask_company_entities("AAPL (0000320193) beats expectations; MSFT also noted.", ["AAPL", "MSFT"])
    assert "AAPL" not in masked
    assert "MSFT" not in masked
    assert "0000320193" not in masked
    assert "[COMPANY]" in masked


def test_finbert_scoring_pipeline_with_mock(tmp_path: Path) -> None:
    db_path = tmp_path / "live_news_2027.sqlite"
    pq_path = tmp_path / "live_news_2027_scored.parquet"
    conn = init_db(db_path)
    try:
        ensure_finbert_schema(conn)
        for r in _parse_feed_xml(SAMPLE_ATOM, "sec_8k_atom"):
            conn.execute(
                """
                INSERT INTO shadow_news (
                    revision_id, source_id, title, link, summary,
                    observation_at_utc, published_at_utc,
                    feature_available_at_utc, ingested_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    r["revision_id"], r["source_id"], r["title"], r["link"],
                    r["summary"], r["observation_at_utc"], r["published_at_utc"],
                    r["feature_available_at_utc"], r["ingested_at_utc"],
                ),
            )
        conn.commit()

        def mock_scorer(text: str) -> tuple[float, float, float]:
            if "[COMPANY]" in text:
                return (0.6, 0.2, 0.2)
            return (0.8, 0.1, 0.1)

        n1 = score_unscored_rows(
            conn,
            scorer_fn=mock_scorer,
            model_id="mock/finbert",
            model_revision="testrev",
            model_sha256="deadbeef",
            universe_map={"0000320193": "AAPL"},
        )
        assert n1 == 1

        # Idempotent: second run scores 0 new rows
        n2 = score_unscored_rows(
            conn,
            scorer_fn=mock_scorer,
            model_id="mock/finbert",
            model_revision="testrev",
            model_sha256="deadbeef",
            universe_map={"0000320193": "AAPL"},
        )
        assert n2 == 0

        exported = export_scored_parquet(conn, out_path=pq_path)
        assert exported == 1
        df = pd.read_parquet(pq_path)
        assert df.loc[0, "matched_cik"] == "0000320193"
        assert df.loc[0, "matched_ticker"] == "AAPL"
        assert df.loc[0, "score_raw"] == pytest.approx(0.7)
        assert df.loc[0, "score_masked"] == pytest.approx(0.4)
    finally:
        conn.close()


def test_cli_shadow_status_missing_and_present(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pit_rank, "ROOT", tmp_path)
    missing_res = runner.invoke(pit_rank.app, ["shadow-status"])
    assert missing_res.exit_code == 0
    assert "shadow-init" in missing_res.output

    db_path = tmp_path / "data" / "shadow_2027" / "live_news_2027.sqlite"
    conn = init_db(db_path)
    conn.close()
    present_res = runner.invoke(pit_rank.app, ["shadow-status"])
    assert present_res.exit_code == 0
    assert "Total News Items" in present_res.output
    assert "2027-01-15" in present_res.output
