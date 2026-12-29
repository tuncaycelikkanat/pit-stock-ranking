# `pit-stock-ranking` — Point-in-Time Stock Ranking Research

> **Status:** Frozen for 2027 live forward evaluation (`research-freeze-2027-v1` · commit `2c768cb`).  
> **Rule #1:** No peeking at the future. If a model cheats, it goes straight to detention.  
> **Presentation:** Final 10-minute slide deck: [`artifacts/presentation/pit-stock-ranking_presentation.pptx`](artifacts/presentation/pit-stock-ranking_presentation.pptx) · Charts: [`artifacts/presentation/editorial/`](artifacts/presentation/editorial/)

This project asks one simple question across **291 frozen S&P 500 companies**:

> **"Using only information that truly existed on day `t`, which stocks are most likely to beat the rest over the next 63 trading days (~3 months)?"**

It combines **four ingredients** under strict point-in-time (PIT) rules:
1. **Price & Technicals (`OHLCV`):** trend, momentum (`12-1`), overnight returns, volatility, RSI, MACD, SMA/EMA.
2. **Fundamentals (`SEC EDGAR`):** FCF, P/E, P/B, P/S, profitability, accruals, leverage (`Clean QMJ`).
3. **Macro (`ALFRED` vintages):** rates, CPI, VIX, gold, FX *(used via interactions — never ranked cross-sectionally, because macro is the same for every stock on the same day!)*.
4. **Earnings News Text (`SEC 8-K Exhibit 99.1`):** 17,606 real earnings press releases scored with zero-LLM `TF-IDF + Ridge` using exact NYSE (`XNYS`) closing bells.

---

## How the System Fits Together

```mermaid
flowchart LR
    A["Prices & OHLCV<br/>(<= t-1 close)"] --> F["PIT Feature Pipeline<br/>(84-bday embargo)"]
    B["SEC Fundamentals<br/>(filing date PIT)"] --> F
    C["Macro Vintages<br/>(ALFRED)"] --> F
    D["8-K Exhibit 99.1<br/>(XNYS real close)"] --> T["TF-IDF + Ridge<br/>(CAR[-1,+1] target)"]
    F --> M["Frozen Models<br/>B1 · B2 (LGB) · B3 (LGB+GRU)"]
    T --> E["Canonical Daily P&L<br/>(netted, 20 bps, drift)"]
    M --> E
```

---

## Final Audited Results (`2017–2025`, 102 Canonical Dates)

All numbers below come from our audited, **netted daily mark-to-market P&L engine** (`src/audit/canonical_pnl.py`, `20 bps` one-way fee, `sqrt(252)` daily Sharpe, official Ken French **daily** `FF5 + UMD` factors with Newey-West HAC `t`-stats).

| Candidate | Plain-English Recipe | Raw IC | Neut IC | Net `20 bps` | CAGR | Daily Sh | MaxDD | TO%/y | `FF5+M` α (`t5`/`t21`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`B0`** *(Benchmark)* | Classic `12-1` Momentum | `+0.0202` | `+0.0286` | `−0.45%` | `−0.05%` | `+0.05` | `−23.70%` | `367.6` | `−0.80%` (`−0.30`/`−0.38`) |
| **`B1`** *(No-ML)* | `12-1` + Overnight + Clean QMJ | `+0.0334` | `+0.0408` | `+21.74%` | `+2.23%` | `+0.27` | `−19.59%` | **`315.0`** | `+0.96%` (`+0.38`/`+0.50`) |
| **`B2`** | `50% B1 + 50% LightGBM` | `+0.0513` | `+0.0246` | `+43.40%` | `+4.12%` | `+0.49` | **`−15.08%`** | `463.1` | **`+3.63%`** (`+1.34`/`+1.39`) |
| **`B3`** | `50% B1 + 25% LGB + 25% GRU` | **`+0.0516`** | `+0.0367` | **`+45.82%`** | **`+4.32%`** | **`+0.52`** | `−15.76%` | `387.5` | `+3.46%` (`+1.34`/`+1.44`) |
| **`Ex99_raw`** | Earnings press release text only | `+0.0385` | `+0.0318` | `+12.47%` | `+1.33%` | `+0.37` | **`−6.92%`** | `329.6` | `+0.17%` (`+0.16`/`+0.18`) |
| **`Ex99_ortho`** | Text signal minus Day-0 jump | `+0.0368` | `+0.0340` | `+7.99%` | `+0.87%` | `+0.15` | `−18.04%` | `404.7` | `+0.64%` (`+0.29`/`+0.39`) |
| **`B1_Ex99_ortho`** | `75% B1 + 25% Ex99_ortho` | `+0.0434` | **`+0.0483`** | `+26.51%` | `+2.67%` | `+0.32` | `−19.92%` | `320.4` | `+1.26%` (`+0.51`/`+0.68`) |

### Two Honest Verdicts (Never Mix These Up!)
- **Technical Freeze:** **`GO`** — unit tests pass (`14/14`), temporal lineage has `0` violations, exact `XNYS` half-day calendar enforced, and earlier `arr/3` shortcut reports are explicitly marked `SUPERSEDED / INVALID ECONOMIC METRICS`.
- **Scientific Evidence:** **`INCONCLUSIVE`** *(promising point estimates)* — every candidate beat `B0` in this historical window, **but** no daily `FF5+UMD` alpha reaches `|t| ≥ 2.0`, multiple testing is real (`trials.jsonl`: 50+ logged configs), and the 291-stock universe only contains surviving companies (no delisted/bankrupt tickers). **The real tie-breaker is the frozen 2027 live forward test.**

---

## Post-Freeze Exploratory Findings (v2 Research)

> **Disclosure:** `research-freeze-2027-v1` is untouched. The experiments below were run post-freeze on the same `2017–2025` window (`102` dates) using [`src/lab/exploratory_b3_news_and_longonly.py`](src/lab/exploratory_b3_news_and_longonly.py) (saved to [`artifacts/lab/exploratory_b3_news_longonly.json`](artifacts/lab/exploratory_b3_news_longonly.json)) and are subject to multiple-testing caveats.

### 1. Adding Earnings News (`Ex99_ortho`) to Hybrid AI (`B3`) — Market-Neutral L/S
| Model | Raw IC | Neut IC | Net `20 bps` | Net `50 bps` | CAGR | Sharpe | MaxDD | TO%/y | `FF5+UMD α (t21)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`B3`** *(frozen)* | `+0.0516` | `+0.0367` | `+45.82%` | `+31.46%` | `+4.32%` | `+0.52` | `−15.76%` | `387.5` | `+3.46% (+1.44)` |
| **`B3_News_15`** (`85/15`) | `+0.0579` | `+0.0450` | `+46.83%` | `+32.21%` | `+4.40%` | `+0.54` | `−16.06%` | `391.8` | `+3.39% (+1.48)` |
| **`B3_News_20`** (`80/20`) | `+0.0589` | `+0.0467` | `+45.67%` | `+31.30%` | `+4.31%` | `+0.54` | `−16.22%` | `388.1` | `+3.26% (+1.46)` |
| **`B3_News_25`** (`75/25`) | **`+0.0595`** | **`+0.0474`** | **`+49.58%`** | **`+34.75%`** | **`+4.62%`** | **`+0.58`** | `−16.34%` | `389.8` | `+3.54% (+1.63)` |

`B3_News_25` improves IC, net return, Sharpe, and `t21` with nearly unchanged turnover, **though `t21 = +1.63` remains below `2.0` (`INCONCLUSIVE`)**.

### 2. Long-Only Top 20% vs. Equal-Weight All 291 (`20 bps` netted)
| Strategy | Cum. Net | CAGR | Vol | Sharpe | MaxDD | TO%/y |
|---|---:|---:|---:|---:|---:|---:|
| **Equal-Weight All 291** | `+177.2%` | `+12.11%` | `17.7%` | `+0.73` | `−35.6%` | `86.5%` |
| **`B0` Top 20%** | `+222.1%` | `+14.01%` | `23.2%` | `+0.68` | `−33.2%` | `371.3%` |
| **`B1` Top 20%** | `+240.2%` | `+14.71%` | `22.8%` | `+0.72` | `−32.9%` | `312.1%` |
| **`B1_Ex99_ortho` Top 20%** | `+274.6%` | `+15.96%` | `22.8%` | `+0.76` | `−33.0%` | `314.8%` |
| **`B2` Top 20%** | **`+316.4%`** | **`+17.34%`** | `23.2%` | **`+0.81`** | `−35.1%` | `491.5%` |
| **`B3` Top 20%** | `+294.6%` | `+16.64%` | `23.4%` | `+0.78` | `−34.7%` | `386.0%` |
| **`B3_News_25` Top 20%** | `+295.6%` | `+16.67%` | `23.3%` | `+0.78` | `−35.4%` | `392.7%` |

Note that news strongly lifts `B1` in Long-Only (`+240.2% → +274.6%`), while on `B3` its incremental benefit appears primarily in the market-neutral short leg.

---

## Things We Tested and Proudly Threw in the Trash
- **LSTM (60-day):** Looked like a rockstar on 2 lucky seeds, collapsed to noise on 5 seeds.
- **Macro alone (`M`):** Cross-sectional Rank IC = `0.0000` (as expected mathematically!).
- **Simple positive/negative word counting on press releases:** Pure coin flip (`p = 0.88`).
- **Weekly (`5-day`) reversal:** Trading fees ate it alive (`−13.1% / year` at `20 bps`).
- **Raw 8-K item codes (`20,831` events):** Good news and bad news canceled out to zero.
- **Our own old `arr/3` backtest shortcut:** Caught during self-audit and replaced with `canonical_pnl.py`.

---

## Repository Map (The Clean Tour)

| Folder / File | What It Does |
|---|---|
| `src/pit_rank.py` | Parameterized `pit-rank` CLI (`check-data`, `test`, `report`, `run-eval`, `run-news`, `shadow-*`) |
| `src/lab/shadow_2027_finbert.py` | Channel B pinned `FinBERT` live scorer with entity masking & SHA-256 fingerprint |
| `.github/workflows/shadow_2027_daily.yml` | Weekday automated collector archiving live news to `shadow-2027-data` branch |
| `src/audit/canonical_pnl.py` | The honest daily mark-to-market portfolio accountant (netted & un-netted) |
| `src/audit/sec_calendar.py` | Exact NYSE (`XNYS`) closing bell alignment (handles 1 PM half-days & DST) |
| `src/audit/canonical_eval_all7.py` | Reproduces the final 7-candidate table + daily `FF5+UMD` HAC regression |
| `src/lab/b0_b3_ablation.py` | Fixed-weight `B0–B3` ablation (`LGB` + 60-day late-fusion `GRU`) |
| `src/lab/fetch_exhibit_99_1.py` | Fast, polite, resumable SEC `Exhibit 99.1` press release downloader |
| `src/lab/exhibit99_causal_portfolio.py` | Zero-LLM `TF-IDF + Ridge` earnings-text pipeline |
| `src/lab/exploratory_b3_news_and_longonly.py` | Post-freeze exploratory `B3 + Ex99_ortho` & Long-Only Top 20% evaluation |
| `src/lab/two_layer_sector_arch.py` | Phase 2A two-layer sector rotation + within-sector decomposition |
| `src/lab/graph_gnn_spillover.py` | Phase 2B causal peer-graph news spillover (`p=0.0050`) & `GraphSAGE` evaluation |
| `src/live/alpaca_paper.py` | Phase 3 paper-only Alpaca executor (`long_only` / `long_short`, buffer, dry-run default) |
| `src/live/predict_live.py` | Strictly causal live signal generator (`B0`, `B1`, `B1_LiveNews`) with SHA-256 manifest |
| `src/lab/shadow_2027_collector.py` | Timestamped SQLite/Parquet collector for 2027+ live shadow news |
| `configs/forward_2027_v1*.json` | Immutable SHA-256-locked manifests for the 2027 forward test |
| `docs/11_SHADOW_2027_PROTOCOL.md` | Exact rules for 2027 live data & evaluation |
| `docs/14_FINAL_REMEDIATION_AND_FREEZE.md` | Complete final audit, remediation, and freeze report |
| `artifacts/audit/` | Machine-readable audit outputs & `freeze_2027_v1_checksums.json` |

---

## How to Run

### 1. Clone & Install
```bash
git clone https://github.com/tuncaycelikkanat/pit-stock-ranking.git
cd pit-stock-ranking
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Download & Extract the Data Package
Because `sec_8k_exhibit99_1_full.parquet` (`217 MB`) exceeds GitHub's 100 MB per-file limit, the 8 core datasets are packaged under GitHub **Releases** (`data-v1`). Download [`pit-stock-ranking_data_v1.zip`](https://github.com/tuncaycelikkanat/pit-stock-ranking/releases/tag/data-v1) (`~288 MB`) and extract it in the repository root:

```bash
unzip pit-stock-ranking_data_v1.zip
```

This restores the exact `data/processed/`, `data/interim/`, and `data/raw/macro/` layout expected by the pipeline.

### 3. Verify Data & Tests
```bash
pit-rank check-data        # Confirm all 8 core data files exist
pit-rank test              # Run the 41 verification tests (14 research + 10 CLI + 4 shadow + 3 two-layer + 3 graph + 4 paper + 3 live)
```

### 4. Inspect Audited Results (Parameterized)
```bash
pit-rank report                                  # All 7 candidates, 20 bps one-way
pit-rank report --fee-bps 50 --candidates core   # 4 deck contenders at 2.5x fees
pit-rank report --unnetted                       # Conservative un-netted upper bound
```

### 5. Reproduce Full Experiments
```bash
pit-rank run-eval          # Re-run canonical evaluation for all 7 candidates
pit-rank run-news          # Re-run Exhibit 99.1 study & ticker-masking test
```

### 6. 2027 Live Shadow News Automation (Channel B)
A weekday GitHub Actions workflow (`.github/workflows/shadow_2027_daily.yml`) runs every Mon–Fri at `22:30 UTC` to fetch live SEC 8-K Atom and Fed RSS feeds into the dedicated `shadow-2027-data` branch (never touching `main`). Set an optional repository secret `SEC_USER_AGENT` (e.g., `YourName your@email.com`) in **Settings → Secrets and variables → Actions**.

```bash
pit-rank shadow-init       # Initialize local SQLite archive
pit-rank shadow-collect    # Fetch live feeds & export Parquet locally
pit-rank shadow-status     # Inspect archive counts & countdown to 2027-01-15

# Optional: score live 2027+ items with pinned FinBERT (zero look-ahead)
pip install -e ".[nlp]"
pit-rank shadow-score --limit 50
```

### 7. Paper Trading (`Alpaca Paper`, Dry-Run Default)
Locked strictly to `https://paper-api.alpaca.markets` (live endpoints are rejected). Add free paper API keys (`APCA_API_KEY_ID`, `APCA_API_SECRET_KEY`) to `.env` only when ready to submit paper orders.

```bash
# 1. Generate fresh strictly-causal (< today) rankings + SHA-256 manifest
pit-rank predict-live --as-of 2027-01-15

# 2. Check Alpaca Paper account & preview / execute orders
pit-rank paper-status
pit-rank paper-plan --signals data/live_signals/2027-01-15.parquet --score-col B1 --mode long_only
pit-rank paper-plan --signals data/live_signals/2027-01-15.parquet --score-col B1 --mode long_short --execute
```
