# Final Remediation & Freeze Gate (`docs/14_FINAL_REMEDIATION_AND_FREEZE.md`)

**Date:** 2026-12-21  
**HEAD Commit:** `58424e98b5f5289f0fe1ab0491ca2b44e0ccc829` (branch `exp/news-and-alpha`)  
**Frozen manifests (UNMODIFIED):** `v1`, `ekB`, `ekC`, `ekD`, `ekE` (tracked); `ekF` (untracked pending user `git commit` outside read-only `.git` sandbox)  
**Remediation addendum:** [remediation_manifest_v1.json](file:///home/tuncay/Projects/finml-safiml/artifacts/audit/remediation_manifest_v1.json)  
**Canonical results JSON:** [canonical_eval_all7.json](file:///home/tuncay/Projects/finml-safiml/artifacts/audit/canonical_eval_all7.json)

---

## 1. Canonical Daily P&L Engine & Superseded Reports

- **New canonical engine:** [canonical_pnl.py](file:///home/tuncay/Projects/finml-safiml/src/audit/canonical_pnl.py) (`netted=True` default single-book overlapping tranches; `netted=False` conservative upper-bound cost also recorded).
- **Unit tests:** [test_canonical_pnl.py](file:///home/tuncay/Projects/finml-safiml/tests/test_canonical_pnl.py) — **4/4 PASS** (non-overlapping/overlapping tranches, daily weight drift, netting cost savings, missing-price NaN safety, final liquidation to `0.0` exposure, zero future-return look-ahead).
- **Superseded reports (kept intact, NOT deleted):**
  - `artifacts/lab/b0_b3_ablation_report.json` → `SUPERSEDED / INVALID ECONOMIC METRICS`
  - `artifacts/lab/exhibit99_causal_portfolio_report.json` → `SUPERSEDED / INVALID ECONOMIC METRICS`
  - `artifacts/lab/throne_challengers_v1_report.json` → `SUPERSEDED / INVALID ECONOMIC METRICS`
  - `artifacts/lab/k1_k4_report.json` → `SUPERSEDED / INVALID ECONOMIC METRICS`

---

## 2. Canonical Evaluation of ALL 7 Existing Candidates (No Weight/Param Changes)

**Units:**
- `Sharpe`: Daily realized net P&L annualized by `sqrt(252)`.
- `FF5+M α`: Daily regression intercept `× 252 × 100` (`%/year`) against official Ken French **daily** `FF5 + UMD`, Newey-West HAC `t`-stats (`lag=5` and `lag=21` trading days).
- `TO%/y`: Annualized one-way traded notional (`netted=True` single aggregate book).
- `Cost`: `20 bps` one-way on actual daily traded notional (`0/10/20/50 bps` full sensitivity saved in [canonical_eval_all7.json](file:///home/tuncay/Projects/finml-safiml/artifacts/audit/canonical_eval_all7.json)).

### A) Canonical `102` Dates (`2017–2025`, `_make_splits`, ALL 7 Arms)

| Arm | RawIC | NeutIC | Gross% | **Net20%** | CAGR% | **Daily Sh** | MDD% | TO%/y | Daily `FF5+M` α (`t5`/`t21`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0` (`12-1 Mom`) | `+0.0202` | `+0.0286` | `+6.29%` | **`−0.45%`** | `−0.05%` | `+0.05` | `−23.70%` | `367.6` | `−0.80%` (`−0.30`/`−0.38`) |
| `B1` (`12-1+ON+QMJ`) | `+0.0334` | `+0.0408` | `+28.78%` | **`+21.74%`** | `+2.23%` | `+0.27` | `−19.59%` | **`315.0`** | `+0.96%` (`+0.38`/`+0.50`) |
| `B2` (`0.5×B1+0.5×LGB`) | `+0.0513` | `+0.0246` | `+55.75%` | **`+43.40%`** | `+4.12%` | `+0.49` | **`−15.08%`** | `463.1` | **`+3.63%`** (`+1.34`/`+1.39`) |
| `B3` (`0.5×B1+0.25×LGB+0.25×GRU`) | **`+0.0516`** | `+0.0367` | **`+56.26%`** | **`+45.82%`** | **`+4.32%`** | **`+0.52`** | `−15.76%` | `387.5` | `+3.46%` (`+1.34`/`+1.44`) |
| `Ex99_raw` | `+0.0385` | `+0.0318` | `+19.29%` | `+12.47%` | `+1.33%` | `+0.37` | **`−6.92%`** | `329.6` | `+0.17%` (`+0.16`/`+0.18`) |
| `Ex99_ortho` | `+0.0368` | `+0.0340` | `+16.08%` | `+7.99%` | `+0.87%` | `+0.15` | `−18.04%` | `404.7` | `+0.64%` (`+0.29`/`+0.39`) |
| `B1_Ex99_ortho` | `+0.0434` | **`+0.0483`** | `+33.95%` | **`+26.51%`** | `+2.67%` | `+0.32` | `−19.92%` | `320.4` | `+1.26%` (`+0.51`/`+0.68`) |

### B) Full `105` Dates (`date >= 2017-01-01`; includes Q4-2022 boundary `2022-10-07, 11-07, 12-07`)

*(Note: `B2` and `B3` are excluded because `_make_splits` defines the model fit/maturity cutoff `lab_target_date < 2023-01-01`, so no OOF `LGB`/`GRU` predictions exist for those 3 Q4-2022 dates.)*

| Arm | RawIC | NeutIC | Gross% | **Net20%** | CAGR% | **Daily Sh** | MDD% | TO%/y | Daily `FF5+M` α (`t5`/`t21`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0` | `+0.0102` | `+0.0236` | `+0.56%` | `−5.73%` | `−0.66%` | `+0.00` | `−23.70%` | `362.3` | `−1.33%` (`−0.50`/`−0.65`) |
| `B1` | `+0.0227` | `+0.0349` | `+20.97%` | `+14.55%` | `+1.53%` | `+0.20` | `−22.92%` | `305.9` | `+0.34%` (`+0.13`/`+0.17`) |
| `Ex99_raw` | `+0.0364` | `+0.0304` | `+18.59%` | `+11.91%` | `+1.27%` | `+0.35` | `−6.92%` | `324.5` | `+0.10%` (`+0.09`/`+0.10`) |
| `Ex99_ortho` | `+0.0360` | `+0.0330` | `+15.57%` | `+7.53%` | `+0.82%` | `+0.15` | `−18.04%` | `404.0` | `+0.58%` (`+0.26`/`+0.35`) |
| `B1_Ex99_ortho` | `+0.0336` | **`+0.0430`** | `+27.59%` | **`+20.66%`** | `+2.13%` | `+0.26` | `−20.26%` | `313.0` | `+0.77%` (`+0.31`/`+0.41`) |

*(Note: Un-netted `netted=False` upper-bound cost results are saved alongside in `canonical_eval_all7.json`. On `102d`, `B1` netted `+21.74%` vs un-netted `+12.14%` vs deprecated `arr/3` `+30.45%`.)*

---

## 3. SEC Exchange Session Calendar Remediation

- **Fix:** [sec_calendar.py](file:///home/tuncay/Projects/finml-safiml/src/audit/sec_calendar.py) using `exchange_calendars` (`XNYS`) actual session close UTC timestamps (handles `13:00 ET` half-days, holidays, weekends, DST).
- **Regression tests:** [test_sec_calendar.py](file:///home/tuncay/Projects/finml-safiml/tests/test_sec_calendar.py) — **4/4 PASS**.
- **Impact across `17,606` OK filings:** **EXACTLY `1` filing affected (`0.0057%`)**:
  - `0000320187-18-000065` (`2018-07-03T18:31:40.000Z` = `14:31 EDT`, July 3 early close): old `2018-07-03` → corrected `2018-07-05`.
- `canonical_eval_all7.py` uses the corrected `XNYS` alignment directly.

---

## 4. Statistical Reporting Clarifications (No New Strategy Selection)

1. **`1,999`-draw within-year permutation limitation:** Permuting realized returns *within each calendar year* preserves annual drift/vol regimes but does **NOT** preserve firm-level autocorrelation across consecutive quarters or same-day cross-sectional clustering. It should therefore be interpreted as an approximate null, not an exact structural permutation test.
2. **Exact provenance of `t=+4.64` vs `p=2.47e-12`:** Both came from the **`CAR[-1,+1]` immediate-reaction sanity check** in `channel_a_full_study.py` (`n=13,673` OOS events): `t=+4.64` is the **month-clustered `Q4−Q1` spread `t`-stat** (`132` months), whereas `p=2.47e-12` is the **unclustered individual-event Spearman `p`-value** (anti-conservative under cross-sectional correlation). Neither refers to the tradable `CAR[+2,+21]` drift.
3. **Exact `trials.jsonl` hypothesis count:** `artifacts/lab/trials.jsonl` contains **47 log entries** summing to **`50` explicitly logged `configs_tried`** (two-sided Bonferroni `0.05` `z ≥ 3.29`). Earlier pre-JSONL ablation/feature experiments were not individually itemized in JSONL, so `50` is a **strict lower bound**, not the exact total.
4. **Entity-masking nuance:** Removing the first 250 header chars and the 291 ticker tokens retained `~97%` of the `Exhibit 99.1` signal (`Sp=+0.0573` imm / `+0.0180` drift), while `ticker_identity_only` fell to noise (`p=0.193`). However, subtle company-specific vocabulary (product/segment names) can still remain inside the body, so this is **strong evidence against crude ticker/header memorization**, NOT proof that company identity is 100% removed.

---

## 5. Freeze Gate & Final Verdicts

- **2027 manifest status:** `v1`, `ekB`, `ekC`, `ekD`, `ekE` are frozen and tracked at `HEAD = 58424e98b5f5289f0fe1ab0491ca2b44e0ccc829`. `ekF` (`configs/forward_2027_v1_ekF.json`) is created and hashed (`261c0435...`), pending one manual `git commit` outside the read-only `.git` sandbox before live `2027` collection begins.
- **2027 maturity schedule:** First `2027-01-15` 63-session forecast matures ~`2027-04-14`; last `2027-12-15` forecast matures ~`2028-03-13`.
- **Research development freeze:** No further model, feature, factor, ensemble, or hyperparameter tuning will be performed on `2012–2026` history.

### Final Decisions

1. **TECHNICAL FREEZE:** **`GO`** *(conditioned only on committing `ekF` + `artifacts/audit/` + `docs/14_FINAL_REMEDIATION_AND_FREEZE.md` outside the read-only `.git` sandbox).* Canonical daily P&L engine (`4/4` unit tests), `XNYS` SEC calendar (`4/4` regression tests), lineage/parity checks (`0` violations, `max |B1 diff| = 0.000e+00`), and remediation addendum are complete.
2. **SCIENTIFIC EVIDENCE:** **`INCONCLUSIVE`** *(with `PROMISING` point estimates).* Under daily `FF5+UMD` HAC regressions, **zero candidates achieve `|t| ≥ 2.0`** (highest `t21 = +1.44` for `B3`, `+0.68` for `B1_Ex99_ortho`, `+0.50` for `B1`), `95%` block CIs cross zero, and survivorship bias (291 surviving issuers) remains unmeasured. Only **`2027+` live forward evaluation** resolves scientific significance.
