"""Channel B Pinned FinBERT Scorer for 2027+ Live Shadow News.

Follows docs/11_SHADOW_2027_PROTOCOL.md:
  - Scores strictly live-ingested `shadow_news` items (zero model look-ahead).
  - Records exact model ID, revision, and SHA-256 weight fingerprint.
  - Computes a parallel `score_masked` with tickers and CIKs masked as `[COMPANY]`.
  - Exports clean joined Parquet snapshots on demand.

Usage:
  .venv/bin/python -m src.lab.shadow_2027_finbert --export-parquet
  .venv/bin/python -m src.lab.shadow_2027_finbert --limit 50 --export-parquet
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable

import pandas as pd

from src.lab.shadow_2027_collector import DB_PATH, SCHEMA_SQL

ROOT = Path(__file__).resolve().parents[2]
SCORED_PARQUET_OUT = ROOT / "data" / "shadow_2027" / "live_news_2027_scored.parquet"
DEFAULT_MODEL_ID = "ProsusAI/finbert"

FINBERT_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS finbert_scores (
    revision_id TEXT PRIMARY KEY,
    matched_cik TEXT,
    matched_ticker TEXT,
    model_id TEXT NOT NULL,
    model_revision TEXT NOT NULL,
    model_sha256 TEXT NOT NULL,
    p_pos REAL NOT NULL,
    p_neg REAL NOT NULL,
    p_neu REAL NOT NULL,
    score_raw REAL NOT NULL,
    score_masked REAL NOT NULL,
    scored_at_utc TEXT NOT NULL,
    FOREIGN KEY (revision_id) REFERENCES shadow_news(revision_id)
);
CREATE INDEX IF NOT EXISTS idx_finbert_scores_cik ON finbert_scores(matched_cik);
"""

_TITLE_CIK_RE = re.compile(r"\((\d{10})\)")
_URL_CIK_RE = re.compile(r"/Archives/edgar/data/(\d+)/")
_PAREN_CIK_RE = re.compile(r"\(\d{7,10}\)")

ScorerFn = Callable[[str], tuple[float, float, float]]


def ensure_finbert_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA_SQL)
    conn.executescript(FINBERT_SCHEMA_SQL)
    conn.commit()


def load_universe_map(root: Path = ROOT) -> dict[str, str]:
    """Return `{cik10: ticker}` from the frozen 291-company universe if present."""
    candidates = [
        root / "data" / "interim" / "phase2_frozen_universe.parquet",
        root / "data" / "interim" / "sec_metadata_full.parquet",
    ]
    for path in candidates:
        if not path.is_file():
            continue
        df = pd.read_parquet(path)
        if "cik" in df.columns and "ticker" in df.columns:
            mapping: dict[str, str] = {}
            for _, row in df[["cik", "ticker"]].dropna().iterrows():
                cik_str = str(row["cik"]).strip()
                if cik_str.isdigit():
                    mapping[cik_str.zfill(10)] = str(row["ticker"]).strip().upper()
            if mapping:
                return mapping
    return {}


def extract_cik_from_item(title: str, link: str) -> str | None:
    """Extract a 10-digit zero-padded CIK from SEC 8-K Atom title or EDGAR URL."""
    m = _TITLE_CIK_RE.search(title or "")
    if m:
        return m.group(1)
    m = _URL_CIK_RE.search(link or "")
    if m:
        return m.group(1).zfill(10)
    return None


def mask_company_entities(text: str, tickers: Iterable[str] = ()) -> str:
    """Mask parenthesized CIKs and whole-word ticker symbols with `[COMPANY]`."""
    masked = _PAREN_CIK_RE.sub("[COMPANY]", text or "")
    uniq = sorted({t.strip().upper() for t in tickers if t and len(t.strip()) >= 2}, key=len, reverse=True)
    if uniq:
        pattern = re.compile(r"\b(?:" + "|".join(re.escape(t) for t in uniq) + r")\b")
        masked = pattern.sub("[COMPANY]", masked)
    return masked


def _fingerprint_model(model: object, model_id: str, model_revision: str) -> str:
    """Compute a deterministic SHA-256 fingerprint over model config + edge tensors."""
    h = hashlib.sha256()
    h.update(f"{model_id}|{model_revision}".encode("utf-8"))
    cfg = getattr(model, "config", None)
    if cfg is not None and hasattr(cfg, "to_json_string"):
        h.update(cfg.to_json_string().encode("utf-8"))
    state_dict = model.state_dict() if hasattr(model, "state_dict") else {}
    keys = sorted(state_dict.keys())
    for k in (keys[:2] + keys[-2:] if len(keys) > 4 else keys):
        tensor = state_dict[k].detach().cpu().contiguous()
        h.update(k.encode("utf-8"))
        h.update(tensor.numpy().tobytes()[:65536])
    return h.hexdigest()


def load_finbert_scorer(model_id: str = DEFAULT_MODEL_ID) -> tuple[ScorerFn, str, str]:
    """Lazily load pinned HuggingFace FinBERT and return `(scorer_fn, revision, sha256)`."""
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "FinBERT scoring requires optional NLP dependencies. "
            'Install them with: pip install -e ".[nlp]"'
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id)
    model.eval()

    revision = str(getattr(model.config, "_commit_hash", None) or "unknown")
    sha256 = _fingerprint_model(model, model_id, revision)

    id2label = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
    pos_idx = next((i for i, lbl in id2label.items() if "pos" in lbl), 0)
    neg_idx = next((i for i, lbl in id2label.items() if "neg" in lbl), 1)
    neu_idx = next((i for i, lbl in id2label.items() if "neu" in lbl), 2)

    def _score(text: str) -> tuple[float, float, float]:
        payload = (text or "").strip() or " "
        inputs = tokenizer(payload, return_tensors="pt", truncation=True, max_length=512)
        with torch.no_grad():
            probs = torch.softmax(model(**inputs).logits, dim=-1)[0].tolist()
        return float(probs[pos_idx]), float(probs[neg_idx]), float(probs[neu_idx])

    return _score, revision, sha256


def score_unscored_rows(
    conn: sqlite3.Connection,
    scorer_fn: ScorerFn,
    model_id: str,
    model_revision: str,
    model_sha256: str,
    universe_map: dict[str, str],
    limit: int | None = None,
) -> int:
    """Score every unscored row in `shadow_news` on raw and entity-masked text."""
    ensure_finbert_schema(conn)
    sql = """
        SELECT n.revision_id, n.title, n.link, n.summary
        FROM shadow_news n
        LEFT JOIN finbert_scores f ON n.revision_id = f.revision_id
        WHERE f.revision_id IS NULL
        ORDER BY n.ingested_at_utc ASC
    """
    params: tuple[object, ...] = ()
    if limit is not None and limit > 0:
        sql += " LIMIT ?"
        params = (int(limit),)

    rows = conn.execute(sql, params).fetchall()
    if not rows:
        return 0

    tickers = list(universe_map.values())
    now_iso = datetime.now(timezone.utc).isoformat()
    inserted = 0
    for rev_id, title, link, summary in rows:
        raw_text = f"{title or ''}. {summary or ''}".strip()
        cik = extract_cik_from_item(title or "", link or "")
        ticker = universe_map.get(cik) if cik else None

        mask_list = [ticker] if ticker else tickers
        masked_text = mask_company_entities(raw_text, mask_list)

        p_pos, p_neg, p_neu = scorer_fn(raw_text)
        m_pos, m_neg, _ = scorer_fn(masked_text)

        conn.execute(
            """
            INSERT OR IGNORE INTO finbert_scores (
                revision_id, matched_cik, matched_ticker,
                model_id, model_revision, model_sha256,
                p_pos, p_neg, p_neu,
                score_raw, score_masked, scored_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                rev_id, cik, ticker,
                model_id, model_revision, model_sha256,
                float(p_pos), float(p_neg), float(p_neu),
                float(p_pos - p_neg), float(m_pos - m_neg), now_iso,
            ),
        )
        inserted += 1

    conn.commit()
    return inserted


def export_scored_parquet(conn: sqlite3.Connection, out_path: Path = SCORED_PARQUET_OUT) -> int:
    """Export `shadow_news` left-joined with `finbert_scores` to Parquet."""
    ensure_finbert_schema(conn)
    query = """
        SELECT
            n.revision_id, n.source_id, n.title, n.link,
            n.published_at_utc, n.feature_available_at_utc, n.ingested_at_utc,
            f.matched_cik, f.matched_ticker,
            f.model_id, f.model_revision, f.model_sha256,
            f.p_pos, f.p_neg, f.p_neu,
            f.score_raw, f.score_masked, f.scored_at_utc
        FROM shadow_news n
        LEFT JOIN finbert_scores f ON n.revision_id = f.revision_id
        ORDER BY n.ingested_at_utc ASC
    """
    df = pd.read_sql_query(query, conn)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    return len(df)


def main() -> None:
    ap = argparse.ArgumentParser(description="Score live 2027+ shadow news with pinned FinBERT.")
    ap.add_argument("--db-path", type=Path, default=DB_PATH)
    ap.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--export-parquet", action="store_true")
    args = ap.parse_args()

    conn = sqlite3.connect(args.db_path)
    try:
        ensure_finbert_schema(conn)
        scorer_fn, revision, sha256 = load_finbert_scorer(args.model_id)
        universe_map = load_universe_map()
        print(f"Loaded {args.model_id} (rev={revision}, sha256={sha256[:12]}..., universe={len(universe_map)})")
        n = score_unscored_rows(
            conn,
            scorer_fn=scorer_fn,
            model_id=args.model_id,
            model_revision=revision,
            model_sha256=sha256,
            universe_map=universe_map,
            limit=args.limit,
        )
        print(f"Scored {n} new row(s).")
        if args.export_parquet:
            total = export_scored_parquet(conn)
            print(f"Exported {total} row(s) to {SCORED_PARQUET_OUT}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
