"""Channel A Pilot: Strict PIT text tone test on 500 SEC 8-K Item 2.02 Exhibit 99.1 filings.

Tests two zero-LLM, strictly PIT signals:
  1. Simple polarity lexicon tone: (pos - neg) / (pos + neg + 1)
  2. Time-split TF-IDF + Ridge (trained on earlier filings only, tested out-of-sample on later filings)

Aligned to ET acceptance_datetime (after 16:00 ET -> next trading session) and
measured against equal-weight 291-stock market-adjusted abnormal returns:
  - CAR[-1, +1]  (immediate price reaction sanity check: does text match the reaction?)
  - CAR[+2, +21] (1-month post-announcement drift)
  - CAR[+2, +60] (3-month post-announcement drift)

Saves report to artifacts/lab/channel_a_pilot_report.json.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[2]
SAMPLE_PATH = ROOT / "data" / "interim" / "sec_8k_exhibit99_1_sample.parquet"
PRICES_PATH = ROOT / "data" / "interim" / "prices_full.parquet"
PANEL_PATH = ROOT / "data" / "processed" / "panel_full.parquet"
OUT_PATH = ROOT / "artifacts" / "lab" / "channel_a_pilot_report.json"

POS_WORDS = {
    "record", "growth", "grew", "increased", "increase", "strong", "higher", "exceeded",
    "outperformed", "beat", "expansion", "expanded", "improved", "improvement", "raised",
    "positive", "favorable", "momentum", "robust", "accelerated", "profit", "profitable",
    "gain", "gains", "success", "ahead", "upgrade", "confidence", "confident",
}
NEG_WORDS = {
    "decline", "declined", "decreased", "decrease", "lower", "weak", "loss", "losses",
    "shortfall", "missed", "pressure", "headwinds", "headwind", "challenging", "uncertain",
    "uncertainty", "negative", "unfavorable", "reduced", "reduction", "down", "impairment",
    "restructuring", "charge", "charges", "lawsuit", "litigation", "risk", "risks", "slow",
    "slower", "delay", "delays", "downturn",
}
_WORD_RE = re.compile(r"[a-z]+")


def _lexicon_tone(text: str) -> tuple[float, float]:
    words = _WORD_RE.findall(text.lower())
    n = max(len(words), 1)
    pos = sum(1 for w in words if w in POS_WORDS)
    neg = sum(1 for w in words if w in NEG_WORDS)
    polarity = (pos - neg) / float(pos + neg + 1)
    density = (pos - neg) / float(n) * 100.0
    return polarity, density


def _align_event_idx(acc_utc_str: str, cal: list[pd.Timestamp], d2i: dict[pd.Timestamp, int]) -> int | None:
    try:
        ts = pd.Timestamp(acc_utc_str)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        et = ts.tz_convert("America/New_York")
        ev_date = pd.Timestamp(et.date())
        # After 16:00 ET -> reaction is on the NEXT trading session
        shift_after_close = (et.hour > 16) or (et.hour == 16 and et.minute >= 0)
    except Exception:
        return None
    if ev_date in d2i:
        idx = d2i[ev_date]
        return idx + 1 if shift_after_close else idx
    # Map to next available trading day
    pos = np.searchsorted(cal, ev_date)
    return int(pos) if pos < len(cal) else None


def _corr_stat(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 15:
        return {"n": int(ok.sum()), "spearman": 0.0, "p_value": 1.0}
    res = spearmanr(x[ok], y[ok])
    return {"n": int(ok.sum()), "spearman": float(res.statistic), "p_value": float(res.pvalue)}


def main() -> None:
    print("Loading Exhibit 99.1 pilot sample and price panel...")
    sample = pd.read_parquet(SAMPLE_PATH)
    sample = sample[sample["status"] == "ok"].copy()
    print(f"Usable ok filings: {len(sample)}")

    panel = pd.read_parquet(PANEL_PATH, columns=["cik", "ticker"]).drop_duplicates()
    cik10_to_cik = {str(c).zfill(10): str(c) for c in panel["cik"].unique()}
    sample["cik"] = sample["cik10"].map(cik10_to_cik)
    sample = sample[sample["cik"].notna()].copy()

    px = pd.read_parquet(PRICES_PATH, columns=["date", "cik", "adj_close"])
    px["date"] = pd.to_datetime(px["date"]).dt.normalize()
    px["cik"] = px["cik"].astype(str)
    piv = px.pivot(index="date", columns="cik", values="adj_close").sort_index()
    log_p = np.log(piv.where(piv > 0))
    daily_lr = log_p.diff().clip(-0.35, 0.35)
    mkt_lr = daily_lr.mean(axis=1)
    abn_lr = daily_lr.sub(mkt_lr, axis=0)
    cal = list(abn_lr.index)
    d2i = {d: i for i, d in enumerate(cal)}

    rows = []
    for r in sample.itertuples(index=False):
        idx = _align_event_idx(str(r.acceptance_datetime), cal, d2i)
        if idx is None or r.cik not in abn_lr.columns:
            continue
        if idx < 2 or idx + 61 >= len(cal):
            # Still include if short horizon fits, NaN for long horizon
            pass
        col_arr = abn_lr[r.cik].to_numpy(dtype="float64")
        def _win(a: int, b: int) -> float:
            if idx + a < 0 or idx + b >= len(col_arr):
                return np.nan
            s = col_arr[idx + a : idx + b + 1]
            return float(np.nansum(s)) if np.isfinite(s).sum() >= max(1, (b - a + 1) // 2) else np.nan

        pol, dens = _lexicon_tone(str(r.text))
        rows.append(
            {
                "cik": r.cik,
                "filing_date": pd.Timestamp(r.filing_date),
                "ev_date": cal[idx],
                "polarity": pol,
                "density": dens,
                "car_m1_p1": _win(-1, +1),
                "car_p2_p21": _win(+2, +21),
                "car_p2_p60": _win(+2, +60),
                "text": str(r.text),
            }
        )

    ev = pd.DataFrame(rows).sort_values("ev_date").reset_index(drop=True)
    print(f"Aligned events with price windows: {len(ev)}")

    # 1. Lexicon tone correlations
    lex_res = {}
    for sig in ("polarity", "density"):
        lex_res[sig] = {
            h: _corr_stat(ev[sig].to_numpy(), ev[h].to_numpy())
            for h in ("car_m1_p1", "car_p2_p21", "car_p2_p60")
        }

    # 2. Strict chronological split TF-IDF + Ridge (first 60% train, last 40% test)
    split_i = int(len(ev) * 0.60)
    tr = ev.iloc[:split_i].copy()
    va = ev.iloc[split_i:].copy()
    vec = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), min_df=3, max_df=0.90, sublinear_tf=True, stop_words="english")
    X_tr = vec.fit_transform(tr["text"])
    X_va = vec.transform(va["text"])

    tfidf_res = {}
    for target in ("car_m1_p1", "car_p2_p21", "car_p2_p60"):
        ok_tr = np.isfinite(tr[target].to_numpy())
        ok_va = np.isfinite(va[target].to_numpy())
        if ok_tr.sum() < 50 or ok_va.sum() < 20:
            tfidf_res[target] = {"n": int(ok_va.sum()), "spearman": 0.0, "p_value": 1.0}
            continue
        reg = Ridge(alpha=10.0)
        reg.fit(X_tr[ok_tr], tr[target].to_numpy()[ok_tr])
        preds = reg.predict(X_va[ok_va])
        tfidf_res[target] = _corr_stat(preds, va[target].to_numpy()[ok_va])

    print("\n=== CHANNEL A PILOT: SEC 8-K EXHIBIT 99.1 (2024-2025) ===")
    print(f"Aligned events: {len(ev)} | TF-IDF split: train={len(tr)} ({tr['ev_date'].min().date()}..{tr['ev_date'].max().date()}), test={len(va)} ({va['ev_date'].min().date()}..{va['ev_date'].max().date()})")
    print("\n1. Lexicon Tone (Spearman vs market-adjusted CAR):")
    for sig, d in lex_res.items():
        print(f"  {sig:10s} | CAR[-1,+1]={d['car_m1_p1']['spearman']:+.4f} (p={d['car_m1_p1']['p_value']:.3f}, n={d['car_m1_p1']['n']}) | "
              f"CAR[+2,+21]={d['car_p2_p21']['spearman']:+.4f} (p={d['car_p2_p21']['p_value']:.3f}, n={d['car_p2_p21']['n']}) | "
              f"CAR[+2,+60]={d['car_p2_p60']['spearman']:+.4f} (p={d['car_p2_p60']['p_value']:.3f}, n={d['car_p2_p60']['n']})")

    print("\n2. Chronological TF-IDF + Ridge (OOS Spearman):")
    for h, st in tfidf_res.items():
        print(f"  {h:10s} | spearman={st['spearman']:+.4f} (p={st['p_value']:.3f}, n={st['n']})")

    out = {
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_aligned": int(len(ev)),
        "lexicon": lex_res,
        "tfidf_ridge_oos": tfidf_res,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
