# 2027 Live Shadow Protocol (`SHADOW_2027_PROTOCOL.md`)

**Status:** Drafted 2026-12-20 — **before** 2027 forward dates mature.  
**Frozen manifests (do NOT modify):**
- `configs/forward_2027_v1.json`
- `configs/forward_2027_v1_ekB.json`
- `configs/forward_2027_v1_ekC.json`
- `configs/forward_2027_v1_ekD.json`

This document defines the strict point-in-time (PIT) live collection rules for **2027+** forward evaluation — especially for the news layer (Kanal B `FinBERT` and Kanal A `SEC 8-K Exhibit 99.1`), where retroactive backtesting suffers from model look-ahead bias.

---

## 1. Prediction & Time Contract

Every external data point stored in the 2027 shadow archive must record:

| Field | Meaning |
|---|---|
| `observation_at_utc` | Event or filing period timestamp |
| `published_at_utc` | Publisher / SEC acceptance timestamp |
| `feature_available_at_utc` | Conservative timestamp after which the model may read it |
| `ingested_at_utc` | Wall-clock UTC time our collector fetched the item |
| `source_id` | Stable source + unique document/accession ID |
| `revision_id` | Content hash (SHA-256) of raw text payload |

**Hard rule:** For forecast date `t` (cutoff = `t` 09:00 ET before open, entry at `t` open, exit at `t+63` open), only rows with:

```
feature_available_at_utc <= prediction_cutoff_utc
```

are eligible. Market/technical data use strictly `<= t-1` close.

---

## 2. Two-Channel News Design

### Channel A — Strict PIT (Historical + Live)
- **Source:** `SEC 8-K Item 2.02` + `Exhibit 99.1` press release text (deterministic EDGAR archive path from `cik10` + `accession_number` in `data/interim/sec_8k_full_archive.parquet`).
- **Representation:** Fold-internal `TF-IDF + Ridge` (fit strictly on training fold dates before `t` minus 84-bday embargo) and/or version-pinned financial lexicon counts.
- **No LLM look-ahead:** Zero pretrained model weights from future dates.

### Channel B — Post-Training Frozen `FinBERT` (Live 2027+ Only)
- **Source:** Live SEC 8-K RSS/Atom feed + macro/financial RSS feeds collected daily starting Jan 2027.
- **Model pinning:** Record exact HuggingFace repo ID, commit SHA, tokenizer hash, and weight SHA-256 before the first 2027 prediction. Never swap checkpoints mid-year.
- **Rationale:** Evaluating `FinBERT` on 2027+ live-ingested text guarantees **zero model look-ahead leakage**, unlike applying it retroactively to 2012–2018 filings.
- **Ticker-masking check:** Keep a parallel score with company names/tickers masked to monitor entity-memorization artifacts.

---

## 3. Macro Layer Constraint

Cross-sectional rank normalization of pure macro series is forbidden (constant across all stocks on date `t`, carrying `0.0000` cross-sectional Rank IC). Macro variables are used strictly as:
1. Interactions with stock-specific features (e.g., `VIX × beta`, `rate × leverage`), or
2. Portfolio-level regime/exposure scalers evaluated against random-date-matched placebos.

---

## 4. Reporting & Evaluation Discipline

- **Primary metric:** Date-level beta/vol/sector-neutral Spearman Rank IC.
- **Secondary metrics:** Raw Rank IC, `20 bps` real one-way turnover (`2.0 * to * cost_bps / 10000`) L/S net return, Sharpe, MaxDD, turnover, `FF5 + UMD` alpha with Newey-West `t` (lag 4 and 8), and 90% block-bootstrap CIs.
- **Multiple-testing log:** Every new configuration must be appended to `artifacts/lab/trials.jsonl`.
- **No mid-year tuning:** Frozen 2027 arms run as-is; any new research candidate enters as a separate addendum manifest (`ekE+`) and is clearly labeled post-hoc relative to pre-2027 history.
- **Survivorship caveat:** The 291-issuer S&P 500 cohort remains surviving-only; delisted-inclusive universe expansion remains an open infrastructure requirement.
