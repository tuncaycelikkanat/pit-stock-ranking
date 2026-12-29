"""Strictly Causal Live Signal Generator (`pit-rank predict-live`).

Generates fresh `B0` (12-1 Momentum), `B1` (12-1 + Overnight + Clean QMJ), and
`B1_LiveNews` (+ live scored `shadow_2027` Channel B FinBERT news when available)
signals for any `as_of` date, enforcing strict `< as_of` causality on all inputs.

Outputs:
  - `data/live_signals/<YYYY-MM-DD>.parquet`
  - `data/live_signals/<YYYY-MM-DD>.manifest.json` (includes SHA-256 lock + Top/Bottom 10)
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LIVE_SIGNALS_DIR = ROOT / "data" / "live_signals"
QMJ_COLS = ["gross_profitability", "roa", "fcf_margin", "accruals_gap", "net_debt_to_assets"]


def load_frozen_universe(root: Path = ROOT) -> pd.DataFrame:
    """Load the frozen 291-company `(cik, ticker)` universe table."""
    p1 = root / "data" / "interim" / "phase2_frozen_universe.parquet"
    if p1.is_file():
        u = pd.read_parquet(p1, columns=["cik", "symbol"]).dropna().copy()
        u["cik"] = u["cik"].astype(str).str.strip().str.zfill(10)
        u["ticker"] = u["symbol"].astype(str).str.strip().str.upper()
        return u[["cik", "ticker"]].drop_duplicates(subset=["cik"]).reset_index(drop=True)

    p2 = root / "data" / "interim" / "sec_metadata_full.parquet"
    if p2.is_file():
        u = pd.read_parquet(p2, columns=["cik", "ticker"]).dropna().copy()
        u["cik"] = u["cik"].astype(str).str.strip().str.zfill(10)
        u["ticker"] = u["ticker"].astype(str).str.strip().str.upper()
        return u[["cik", "ticker"]].drop_duplicates(subset=["cik"]).reset_index(drop=True)

    raise FileNotFoundError(f"Frozen universe file not found under {root / 'data' / 'interim'}.")


def fetch_recent_ohlcv(
    tickers: list[str],
    as_of: pd.Timestamp,
    lookback_cal_days: int = 440,
    batch_size: int = 100,
) -> pd.DataFrame:
    """Fetch strictly historical (`< as_of`) daily OHLCV via batched `yfinance`."""
    import yfinance as yf

    as_of_ts = pd.Timestamp(as_of).normalize()
    start_str = (as_of_ts - pd.Timedelta(days=lookback_cal_days)).strftime("%Y-%m-%d")
    end_str = as_of_ts.strftime("%Y-%m-%d")  # yfinance `end` is exclusive, plus we double-filter `< as_of`.

    frames: list[pd.DataFrame] = []
    uniq = sorted({t.strip().upper() for t in tickers if t})
    for i in range(0, len(uniq), batch_size):
        batch = uniq[i : i + batch_size]
        raw = yf.download(
            batch,
            start=start_str,
            end=end_str,
            auto_adjust=False,
            progress=False,
            group_by="ticker",
            threads=True,
        )
        if raw.empty:
            continue
        if isinstance(raw.columns, pd.MultiIndex):
            lvl0 = set(raw.columns.get_level_values(0))
            for t in batch:
                if t not in lvl0:
                    continue
                sub = raw[t].copy()
                if not {"Open", "Close", "Adj Close"}.issubset(sub.columns):
                    continue
                out = pd.DataFrame(
                    {
                        "date": pd.to_datetime(sub.index).tz_localize(None).normalize(),
                        "ticker": t,
                        "open": pd.to_numeric(sub["Open"], errors="coerce"),
                        "close": pd.to_numeric(sub["Close"], errors="coerce"),
                        "adj_close": pd.to_numeric(sub["Adj Close"], errors="coerce"),
                    }
                ).dropna(subset=["adj_close"])
                frames.append(out)
        else:
            t = batch[0]
            if {"Open", "Close", "Adj Close"}.issubset(raw.columns):
                out = pd.DataFrame(
                    {
                        "date": pd.to_datetime(raw.index).tz_localize(None).normalize(),
                        "ticker": t,
                        "open": pd.to_numeric(raw["Open"], errors="coerce"),
                        "close": pd.to_numeric(raw["Close"], errors="coerce"),
                        "adj_close": pd.to_numeric(raw["Adj Close"], errors="coerce"),
                    }
                ).dropna(subset=["adj_close"])
                frames.append(out)

    if not frames:
        return pd.DataFrame(columns=["date", "ticker", "open", "close", "adj_close"])
    combined = pd.concat(frames, ignore_index=True)
    return combined[combined["date"] < as_of_ts].sort_values(["ticker", "date"]).reset_index(drop=True)


def load_offline_ohlcv(
    root: Path,
    universe_df: pd.DataFrame,
    as_of: pd.Timestamp,
    lookback_cal_days: int = 440,
) -> pd.DataFrame:
    """Load strictly `< as_of` trailing OHLCV from local `data/interim/ohlcv_full.parquet`."""
    path = root / "data" / "interim" / "ohlcv_full.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"Offline OHLCV cache not found: {path}")
    as_of_ts = pd.Timestamp(as_of).normalize()
    start_ts = as_of_ts - pd.Timedelta(days=lookback_cal_days)

    df = pd.read_parquet(path, columns=["date", "cik", "open", "close", "adj_close"])
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df[(df["date"] >= start_ts) & (df["date"] < as_of_ts)].copy()
    df["cik"] = df["cik"].astype(str).str.strip().str.zfill(10)
    cik_to_ticker = dict(zip(universe_df["cik"], universe_df["ticker"]))
    df["ticker"] = df["cik"].map(cik_to_ticker)
    df = df.dropna(subset=["ticker", "adj_close"])
    return df[["date", "ticker", "open", "close", "adj_close"]].sort_values(["ticker", "date"]).reset_index(drop=True)


def compute_live_price_signals(ohlcv_df: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    """Compute strictly causal (`< as_of`) 12-1 Momentum and Overnight Momentum per ticker."""
    as_of_ts = pd.Timestamp(as_of).normalize()
    hist = ohlcv_df.copy()
    hist["date"] = pd.to_datetime(hist["date"]).dt.normalize()
    hist = hist[hist["date"] < as_of_ts].sort_values(["ticker", "date"])

    rows: list[dict[str, Any]] = []
    for ticker, grp in hist.groupby("ticker", sort=True):
        adj = grp["adj_close"].to_numpy(dtype="float64")
        opn = grp["open"].to_numpy(dtype="float64")
        cls = grp["close"].to_numpy(dtype="float64")
        dts = grp["date"].to_numpy()
        n = len(adj)
        if n < 60:
            continue

        mom_12_1 = np.nan
        if n >= 253 and adj[-22] > 0.0 and adj[-253] > 0.0:
            mom_12_1 = float(np.log(adj[-22] / adj[-253]))

        ov_mom = np.nan
        if n >= 253:
            # Overnight log returns over sessions [-252:-21] (skip last 21 sessions)
            prev_c = cls[-253:-22]
            curr_o = opn[-252:-21]
            ok = (prev_c > 0.0) & (curr_o > 0.0) & np.isfinite(prev_c) & np.isfinite(curr_o)
            if ok.sum() >= 120:
                ov_rets = np.log(curr_o[ok] / prev_c[ok])
                ov_mom = float(np.sum(ov_rets))

        rows.append(
            {
                "ticker": str(ticker).upper(),
                "last_price_date": pd.Timestamp(dts[-1]).strftime("%Y-%m-%d"),
                "n_sessions": int(n),
                "sig_mom_12_1": mom_12_1,
                "sig_overnight_mom": ov_mom,
            }
        )
    return pd.DataFrame(rows)


def load_latest_qmj(as_of: pd.Timestamp, root: Path = ROOT) -> pd.DataFrame:
    """Compute Clean QMJ from the latest strictly `< as_of` SEC fundamentals per CIK."""
    path = root / "data" / "processed" / "panel_full.parquet"
    if not path.is_file():
        return pd.DataFrame(columns=["cik", "sig_qmj"])
    as_of_ts = pd.Timestamp(as_of).normalize()
    df = pd.read_parquet(path, columns=["date", "cik"] + QMJ_COLS)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df[df["date"] < as_of_ts].sort_values(["cik", "date"])
    if df.empty:
        return pd.DataFrame(columns=["cik", "sig_qmj"])

    latest = df.groupby("cik", as_index=False).last()
    latest["cik"] = latest["cik"].astype(str).str.strip().str.zfill(10)

    def _zs(col: str, sign: float) -> pd.Series:
        x = sign * pd.to_numeric(latest[col], errors="coerce")
        sd = float(x.std(ddof=1)) if x.notna().sum() > 1 else 0.0
        if not np.isfinite(sd) or sd <= 1e-12:
            return pd.Series(0.0, index=latest.index)
        return ((x - x.mean()) / sd).clip(-4.0, 4.0).fillna(0.0)

    latest["sig_qmj"] = (
        _zs("gross_profitability", +1.0)
        + _zs("roa", +1.0)
        + _zs("fcf_margin", +1.0)
        + _zs("accruals_gap", -1.0)
        + _zs("net_debt_to_assets", -1.0)
    ) / 5.0
    return latest[["cik", "sig_qmj"]].reset_index(drop=True)


def load_live_shadow_news(as_of: pd.Timestamp, root: Path = ROOT, lookback_days: int = 95) -> pd.DataFrame:
    """Load masked FinBERT live scores strictly available `< as_of` if present."""
    path = root / "data" / "shadow_2027" / "live_news_2027_scored.parquet"
    if not path.is_file():
        return pd.DataFrame(columns=["cik", "live_news_score"])
    df = pd.read_parquet(path)
    if df.empty or "matched_cik" not in df.columns or "score_masked" not in df.columns:
        return pd.DataFrame(columns=["cik", "live_news_score"])
    as_of_utc = pd.Timestamp(as_of).normalize().tz_localize("UTC")
    start_utc = as_of_utc - pd.Timedelta(days=lookback_days)
    avail = pd.to_datetime(df["feature_available_at_utc"], utc=True, errors="coerce")
    sub = df[(avail >= start_utc) & (avail < as_of_utc)].dropna(subset=["matched_cik", "score_masked"]).copy()
    if sub.empty:
        return pd.DataFrame(columns=["cik", "live_news_score"])
    sub["cik"] = sub["matched_cik"].astype(str).str.strip().str.zfill(10)
    return sub.groupby("cik", as_index=False)["score_masked"].mean().rename(columns={"score_masked": "live_news_score"})


def build_live_signals(
    universe_df: pd.DataFrame,
    ohlcv_df: pd.DataFrame,
    qmj_df: pd.DataFrame,
    as_of: pd.Timestamp,
    news_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Combine strictly causal price, QMJ, and optional live news signals into `B0`, `B1`, `B1_LiveNews`."""
    as_of_ts = pd.Timestamp(as_of).normalize()
    px_sig = compute_live_price_signals(ohlcv_df, as_of_ts)

    out = universe_df[["cik", "ticker"]].copy()
    out["cik"] = out["cik"].astype(str).str.strip().str.zfill(10)
    out["ticker"] = out["ticker"].astype(str).str.strip().str.upper()
    out = out.merge(px_sig, on="ticker", how="inner")
    out = out.merge(qmj_df[["cik", "sig_qmj"]], on="cik", how="left")
    if news_df is not None and not news_df.empty:
        out = out.merge(news_df[["cik", "live_news_score"]], on="cik", how="left")
    else:
        out["live_news_score"] = np.nan

    def _qr(col: str) -> pd.Series:
        s = pd.to_numeric(out[col], errors="coerce")
        if s.notna().sum() < 2:
            return pd.Series(0.0, index=out.index)
        return (2.0 * s.rank(pct=True, method="average") - 1.0).fillna(0.0)

    out["date"] = as_of_ts
    out["sig_qmj"] = out["sig_qmj"].fillna(0.0)
    out["B0"] = _qr("sig_mom_12_1")
    out["B1"] = (_qr("sig_mom_12_1") + _qr("sig_overnight_mom") + _qr("sig_qmj")) / 3.0
    if out["live_news_score"].notna().sum() >= 5:
        out["B1_LiveNews"] = 0.75 * out["B1"] + 0.25 * _qr("live_news_score")
    else:
        out["B1_LiveNews"] = out["B1"]

    cols = [
        "date", "cik", "ticker", "last_price_date", "n_sessions",
        "sig_mom_12_1", "sig_overnight_mom", "sig_qmj", "live_news_score",
        "B0", "B1", "B1_LiveNews",
    ]
    return out[cols].sort_values("B1", ascending=False).reset_index(drop=True)


def save_live_signals(
    df: pd.DataFrame,
    as_of: pd.Timestamp,
    out_dir: Path = LIVE_SIGNALS_DIR,
) -> tuple[Path, Path]:
    """Save timestamped signal parquet + SHA-256 locked manifest JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = pd.Timestamp(as_of).normalize().strftime("%Y-%m-%d")
    pq_path = out_dir / f"{stamp}.parquet"
    mf_path = out_dir / f"{stamp}.manifest.json"
    df.to_parquet(pq_path, index=False)

    h = hashlib.sha256()
    with pq_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)

    max_px = str(df["last_price_date"].max()) if not df.empty else "-"
    top10 = df.sort_values("B1", ascending=False).head(10)[["ticker", "B1", "B0"]].to_dict(orient="records")
    bot10 = df.sort_values("B1", ascending=True).head(10)[["ticker", "B1", "B0"]].to_dict(orient="records")
    manifest = {
        "as_of_date": stamp,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "max_price_date_used": max_px,
        "n_tickers": int(len(df)),
        "n_with_live_news": int(df["live_news_score"].notna().sum()),
        "parquet_path": str(pq_path),
        "parquet_sha256": h.hexdigest(),
        "top_10_B1": top10,
        "bottom_10_B1": bot10,
    }
    mf_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return pq_path, mf_path
