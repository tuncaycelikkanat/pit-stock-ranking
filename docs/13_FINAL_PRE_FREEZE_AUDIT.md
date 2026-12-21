# Final Pre-Freeze Audit (`docs/13_FINAL_PRE_FREEZE_AUDIT.md`)

**Date:** 2026-12-21  
**HEAD Commit:** `58424e98b5f5289f0fe1ab0491ca2b44e0ccc829` (branch `exp/news-and-alpha`)  
**Frozen manifests:** UNMODIFIED (`v1`, `ekB`, `ekC`, `ekD`, `ekE` tracked; `ekF` untracked pending user commit outside read-only `.git` sandbox)  
**Production code:** UNMODIFIED  
**Machine-readable artifacts:**
- [audit_1_b1_parity.json](file:///home/tuncay/Projects/finml-safiml/artifacts/audit/audit_1_b1_parity.json)
- [audit_3_4_stats_and_econ.json](file:///home/tuncay/Projects/finml-safiml/artifacts/audit/audit_3_4_stats_and_econ.json)
- [audit_2_ex99_temporal.json](file:///home/tuncay/Projects/finml-safiml/artifacts/audit/audit_2_ex99_temporal.json)

---

## Executive Summary of Findings

| # | Audit Area | Class | Summary |
|---|---|---|---|
| 1.1 | `B1` cross-script formula parity (`102` common dates, `29,682` rows) | **VERIFIED PASS** | `max \|B1_105_subset - B1_102\| = 0.000e+00`. Exact bit-for-bit match. |
| 1.2 | `B1` `+30.45%` (`102d`) vs `+22.61%` (`105d`) discrepancy | **VERIFIED PASS** | 100% explained by 3 Q4-2022 boundary dates (`2022-10-07: -4.83%`, `2022-11-07: -9.73%`, `2022-12-07: -3.87%`) excluded by `_make_splits` (`lab_target_date >= 2023-01-01`). |
| 1.3 | Synthetic L/S accounting checks (entry, drift, flip, cost, gross exp) | **VERIFIED PASS** | All 5 deterministic assertions passed (`1e-12`). |
| 1.4 | Portfolio simulator (`arr/3` tranche approximation vs true daily realized P&L) | **CONFIRMED BUG** | Existing `b0_b3_ablation.py`, `exhibit99_causal_portfolio.py`, `throne_challengers_v1.py`, `k1_k4_hybrid.py` average 63d tranche returns divided by 3 and charge only overlapping monthly rebalance turnover (`~19.5%`). True un-netted daily realized P&L (3 overlapping 63d tranches, drifting weights, full entry+exit notional `~776–799%/y`) cuts `B1` net20 from **`+30.45% → +12.14%` (`Sh +0.52 → +0.18`, `MDD -5.51% → -19.69%`)** on `102d`, and **`+22.61% → +4.91%` (`Sh +0.37 → +0.10`, `MDD -10.09% → -24.87%`)** on `105d`. *(Note: a netted single-book simulator would lie between the two, because offsetting trades across tranches save cost.)* |
| 2.1 | `Exhibit 99.1` sample attrition funnel | **VERIFIED PASS** | `17,628` raw → `-16 too_short`, `-4 index_fail`, `-2 doc_fail` → `17,606 ok` (all mapped to 291 CIKs, `align_fail=0`) → `-3,933` (`2012–2014` warmup) → **`13,673` OOS (`2015–2025`)** (`13,648` valid `CAR[+2,+21]`). |
| 2.2 | Duplicate check (`accession_number`, `(cik,doc_name)`, `text_sha256`) | **VERIFIED PASS** | `0` duplicate `accession_number`; `9` duplicate `text_sha256` (`0.05%`); `1,528` reused generic `(cik, doc_name)` filenames across distinct quarters (normal). |
| 2.3 | Temporal lineage (`label_end < test_start`, 84 bday embargo) | **VERIFIED PASS** | `0` violations across all 11 test years (`2015–2025`). |
| 2.4 | ET boundary alignment (`15:59/16:00/16:01` EDT & EST, weekend, MLK holiday) | **VERIFIED PASS** | All 7 DST/weekend/holiday boundary tests passed. |
| 2.5 | Early-close half-days (e.g., Black Friday `13:00 ET`) | **KNOWN LIMITATION** | `_align_event_idx` checks `16:00 ET` only (`2024-11-29 14:00 ET` mapped to same day instead of next trading day). |
| 2.6 | Entity-masking falsification & ticker-identity negative control | **VERIFIED PASS** | Original: imm `Sp=+0.0598`, drift `[+2,+21]` `Sp=+0.0185`, `Q4-Q1=+0.678% (t=+2.52)`. Masked (first 250 header chars + all 291 ticker tokens removed): imm **`Sp=+0.0573`**, drift **`Sp=+0.0180`**, `Q4-Q1=+0.662% (t=+2.45)` (**~97% retained!**). Ticker-identity-only negative control: imm `Sp=+0.0145 (p=0.091)`, drift `Sp=+0.0112 (p=0.193)`, `Q4-Q1=+0.155% (t=+0.53)` (noise). Signal is NOT entity memorization. |
| 3.1 | `Exhibit 99.1` 1,999-draw within-year permutation test | **VERIFIED PASS** | `pred → Neut[+2,+21]`: **`Sp=+0.0304`, `k=0/1999`, `p=0.0005`**. `pred_ortho → Neut[+2,+21]`: **`Sp=+0.0326`, `k=0/1999`, `p=0.0005`**. `pred_ortho → Neut[+2,+60]`: **`Sp=+0.0230`, `k=9/1999`, `p=0.0050`**. |
| 3.2 | `B1_Ex99_ortho − B1` block CIs (`3, 6, 12`) & 3 non-overlapping 63d phases | **STATISTICAL WEAKNESS** | `mean Δ=+0.0075`. `3/3` phases positive (`p0: +0.0120, t=+2.19`; `p1: +0.0047, t=+0.76`; `p2: +0.0058, t=+1.08`). `90% CI` marginally >0 on `block_3`/`block_12` (`[+0.0003, +0.0148]` / `[+0.0003, +0.0163]`) and includes 0 on `block_6` (`[-0.0006, +0.0145]`). **`95% CI` crosses zero on ALL block lengths (`3, 6, 12`).** |
| 3.3 | `B1 − B0` block CIs (`3, 6, 12`) & 3 non-overlapping 63d phases | **STATISTICAL WEAKNESS** | `mean Δ=+0.0122`. All `90%` and `95%` CIs cross zero (`block_3 90%: [-0.0044, +0.0254]`). |
| 3.4 | Multiple testing (`trials.jsonl`) | **STATISTICAL WEAKNESS** | `47` log entries (`50` logged configs in JSONL; `~150+` cumulative including earlier lab runs). Two-sided Bonferroni `0.05` threshold **`z ≥ 3.29`** (at 50 configs). Neither `B1 − B0`, `B1_Ex99_ortho − B1`, nor `B3 − B2` clears Bonferroni. Only the `Exhibit 99.1` event-study `1,999`-draw test (`p=0.0005`) clears Bonferroni. |
| 4.1 | Matched-sample (`102` canonical dates) true daily realized P&L (`0/10/20/50 bps`) | **VERIFIED PASS** | Full table below. Relative ranking preserved (`B1_Ex99_ortho > B1 > Ex99_raw > Ex99_ortho > B0`), though **all arms lose money at `50 bps` and `B0` loses money already at `10 bps`**. |
| 4.2 | `2027` live freeze & maturity dates | **KNOWN LIMITATION** | `configs/forward_2027_v1_ekF.json` is currently untracked (`??`) due to read-only `.git` sandbox; user must commit it outside sandbox before live `2027` runs. First `2027-01-15` 63d forecast matures ~`2027-04-14`; last `2027-12-15` matures ~`2028-03-13`. |
| 4.3 | Surviving 291-issuer universe (survivorship bias) | **KNOWN LIMITATION** | Delisted/bankrupt S&P 500 issuers are absent; affects both long and short legs in unknown net magnitude. |

---

## Matched-Sample Daily Realized P&L (`102` Canonical Dates, `2,248` Sessions, `2017–2025`)

*(Independent un-netted 3 overlapping 63d tranches, daily drifting weights, full entry+exit notional cost)*

| Arm | NeutIC | Gross% | `0 bps` Sh | `10 bps` Net% | **`20 bps` Net% (Daily Sh, MDD)** | `50 bps` Net% | GrossExp / NetExp |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B0` (`12-1 Mom`) | `+0.0286` | `+6.29%` | `+0.12` | `−0.82%` | **`−7.47%` (`−0.02`, `−24.58%`)** | `−24.87%` | `0.962` / `+0.002` |
| `B1` (`12-1+ON+QMJ`) | `+0.0408` | `+28.78%` | `+0.33` | `+20.17%` | **`+12.14%` (`+0.18`, `−19.69%`)** | `−8.91%` | `0.966` / `+0.004` |
| `Ex99_raw` | `+0.0318` | `+19.23%` | **`+0.55`** | `+11.25%` | `+3.81%` (`+0.13`, **`−8.38%`**) | `−15.69%` | — |
| `Ex99_ortho` | `+0.0339` | `+16.03%` | `+0.26` | `+8.26%` | `+1.00%` (`+0.05`, `−18.09%`) | `−18.01%` | — |
| **`B1_Ex99_ortho`** | **`+0.0483`** | **`+34.01%`** | `+0.38` | **`+25.05%`** | **`+16.68%` (`+0.23`, `−19.98%`)** | **`−5.24%`** | — |

---

## Final Verdicts

1. **Technical Freeze:** **`NO-GO` (conditional)** — Do **NOT** freeze the old `tranche-approx` (`arr/3`) performance numbers as canonical. First commit `configs/forward_2027_v1_ekF.json` outside the sandbox and adopt the **daily mark-to-market netted-book simulator** as the single reporting engine for `2027+`. Model signals, parity (`max diff = 0.000e+00`), and temporal lineage (`0` violations) are technically **`GO`**.
2. **Scientific Evidence Level:**
   - **Portfolio-level (`B1`, `B3`, `B1_Ex99_ortho` vs `B0`):** **`PROMISING` / `INCONCLUSIVE`** — point estimates consistently favor `B1_Ex99_ortho > B1 > B0` across all 3 non-overlapping phases, but `95%` block CIs cross zero and none clear Bonferroni `z ≥ 3.29` under `50–150+` cumulative trials; true daily Sharpes are modest (`+0.18` to `+0.23`).
   - **Event-study (`Exhibit 99.1` `CAR[-1,+1]`-trained `TF-IDF+Ridge` → Neutral `CAR[+2,+21]`):** **`PROMISING`** — passes `1,999`-draw within-year permutation (`k=0/1999, p=0.0005`) AND entity-masking falsification (`~97%` signal retained, ticker-only control `p=0.193`).
   - **Overall across the entire repo:** **`INCONCLUSIVE`** until `2027` live forward evaluation and delisted-inclusive universe expansion.
