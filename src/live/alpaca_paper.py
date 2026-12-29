"""Phase 3 — Alpaca Paper Trading Executor (`paper-api.alpaca.markets` ONLY).

Supports both:
  - `long_only`: Top `entry_q` (default 20%) equal-weighted to +1.00 gross,
    with optional `exit_q` (default 35%) buffer rule to cut turnover.
  - `long_short`: Top `entry_q` (+0.50 long) & bottom `entry_q` (-0.50 short),
    market-neutral design with optional `exit_q` buffer rule.

Safety guardrails:
  - Refuses any non-paper API endpoint (`paper-api.alpaca.markets` required).
  - Dry-run is the default; orders are only submitted when `--execute` is passed.
  - Sells are ordered before buys to free cash cleanly.
  - Every rebalance plan/execution writes a SHA-256 timestamped JSON audit log.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from src.lab.shadow_2027_finbert import load_universe_map

ROOT = Path(__file__).resolve().parents[2]
PAPER_BASE_URL = "https://paper-api.alpaca.markets"
AUDIT_DIR = ROOT / "data" / "paper_trading"
AUTO_SCORE_COLS = ("score", "B3_News_25", "B3", "B2", "B1")


class AlpacaPaperClient:
    """Minimal REST client locked strictly to Alpaca's paper trading endpoint."""

    def __init__(self, api_key: str, api_secret: str, base_url: str = PAPER_BASE_URL) -> None:
        if "paper-api.alpaca.markets" not in base_url:
            raise ValueError("Live trading endpoints are strictly forbidden; paper-api.alpaca.markets only.")
        if not api_key or not api_secret:
            raise ValueError("Missing Alpaca paper credentials (APCA_API_KEY_ID / APCA_API_SECRET_KEY).")
        self.base_url = base_url.rstrip("/")
        self.headers = {
            "APCA-API-KEY-ID": api_key,
            "APCA-API-SECRET-KEY": api_secret,
            "Content-Type": "application/json",
        }

    def get_account(self) -> dict[str, Any]:
        r = requests.get(f"{self.base_url}/v2/account", headers=self.headers, timeout=15.0)
        r.raise_for_status()
        return dict(r.json())

    def get_positions(self) -> dict[str, float]:
        r = requests.get(f"{self.base_url}/v2/positions", headers=self.headers, timeout=15.0)
        r.raise_for_status()
        positions: dict[str, float] = {}
        for item in r.json():
            sym = str(item["symbol"]).upper()
            positions[sym] = float(item["market_value"])
        return positions

    def submit_notional_order(self, symbol: str, side: str, notional_usd: float) -> dict[str, Any]:
        payload = {
            "symbol": symbol.upper(),
            "side": side,
            "type": "market",
            "time_in_force": "day",
            "notional": f"{float(notional_usd):.2f}",
        }
        r = requests.post(f"{self.base_url}/v2/orders", headers=self.headers, json=payload, timeout=15.0)
        r.raise_for_status()
        return dict(r.json())


def compute_target_weights(
    scores_df: pd.DataFrame,
    mode: str = "long_only",
    entry_q: float = 0.20,
    exit_q: float = 0.35,
    current_positions: dict[str, float] | None = None,
) -> dict[str, float]:
    """Compute equal-weighted target portfolio weights with optional entry/exit buffer."""
    if mode not in ("long_only", "long_short"):
        raise ValueError(f"Unsupported mode={mode!r}; expected 'long_only' or 'long_short'.")
    if not (0.0 < entry_q <= 0.5):
        raise ValueError(f"entry_q must be in (0, 0.5], got {entry_q}.")
    if exit_q < entry_q or exit_q > 1.0:
        raise ValueError(f"exit_q must be in [entry_q, 1.0], got {exit_q}.")

    clean = scores_df[["ticker", "score"]].dropna().copy()
    clean["ticker"] = clean["ticker"].astype(str).str.upper()
    clean = clean.drop_duplicates(subset=["ticker"], keep="last")
    clean = clean.sort_values("score", ascending=False).reset_index(drop=True)
    if clean.empty:
        return {}

    pos = current_positions or {}
    prev_longs = {k.upper() for k, v in pos.items() if v > 1e-6}
    prev_shorts = {k.upper() for k, v in pos.items() if v < -1e-6}

    tickers = clean["ticker"].tolist()
    n = len(tickers)
    k = max(1, int(round(n * entry_q)))
    k_exit = max(k, int(round(n * exit_q)))

    if exit_q > entry_q + 1e-12 and prev_longs:
        keep_l = [t for t in tickers[:k_exit] if t in prev_longs][:k]
        keep_l_set = set(keep_l)
        fill_l = [t for t in tickers if t not in keep_l_set][: max(0, k - len(keep_l))]
        long_picks = keep_l + fill_l
    else:
        long_picks = tickers[:k]

    weights: dict[str, float] = {}
    if mode == "long_only":
        wl = 1.0 / float(len(long_picks))
        for t in long_picks:
            weights[t] = wl
        return weights

    rev_tickers = list(reversed(tickers))
    long_set = set(long_picks)
    if exit_q > entry_q + 1e-12 and prev_shorts:
        keep_s = [t for t in rev_tickers[:k_exit] if (t in prev_shorts and t not in long_set)][:k]
        keep_s_set = set(keep_s)
        fill_s = [t for t in rev_tickers if (t not in keep_s_set and t not in long_set)][: max(0, k - len(keep_s))]
        short_picks = keep_s + fill_s
    else:
        short_picks = [t for t in rev_tickers if t not in long_set][:k]

    if long_picks:
        wl = 0.5 / float(len(long_picks))
        for t in long_picks:
            weights[t] = wl
    if short_picks:
        ws = -0.5 / float(len(short_picks))
        for t in short_picks:
            weights[t] = ws
    return weights


def build_rebalance_orders(
    target_weights: dict[str, float],
    current_positions: dict[str, float],
    equity_usd: float,
    min_trade_usd: float = 25.0,
) -> list[dict[str, Any]]:
    """Build sell-first rebalance order list ignoring deltas below `min_trade_usd`."""
    all_tickers = set(target_weights.keys()) | set(current_positions.keys())
    sells: list[dict[str, Any]] = []
    buys: list[dict[str, Any]] = []

    for ticker in all_tickers:
        tw = float(target_weights.get(ticker, 0.0))
        cur_usd = float(current_positions.get(ticker, 0.0))
        tgt_usd = tw * float(equity_usd)
        delta_usd = tgt_usd - cur_usd
        if abs(delta_usd) < min_trade_usd:
            continue
        order = {
            "ticker": ticker,
            "side": "buy" if delta_usd > 0 else "sell",
            "notional_usd": round(abs(delta_usd), 2),
            "target_weight": round(tw, 6),
            "current_usd": round(cur_usd, 2),
            "target_usd": round(tgt_usd, 2),
        }
        if order["side"] == "sell":
            sells.append(order)
        else:
            buys.append(order)

    sells.sort(key=lambda o: o["notional_usd"], reverse=True)
    buys.sort(key=lambda o: o["notional_usd"], reverse=True)
    return sells + buys


def load_signal_file(
    path: Path,
    score_col: str | None = None,
    date: str | None = None,
    root: Path = ROOT,
) -> tuple[pd.DataFrame, str, str]:
    """Load latest (or selected) date slice returning `(df[ticker, score], score_col, date_str)`."""
    if not path.is_file():
        raise FileNotFoundError(f"Signal file not found: {path}")

    if path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path)
    elif path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported signal file extension: {path.suffix} (use .parquet or .csv)")

    date_str = "unspecified"
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        if date:
            target_dt = pd.Timestamp(date).normalize()
            df = df[df["date"] == target_dt].copy()
            date_str = str(target_dt.date())
        else:
            latest_dt = df["date"].max()
            df = df[df["date"] == latest_dt].copy()
            date_str = str(latest_dt.date())

    if "ticker" not in df.columns:
        if "cik" not in df.columns:
            raise ValueError("Signal file must contain either a 'ticker' or 'cik' column.")
        umap = load_universe_map(root=root)
        df["ticker"] = df["cik"].astype(str).str.zfill(10).map(umap)
        df = df.dropna(subset=["ticker"]).copy()

    chosen_col = score_col
    if chosen_col is None:
        chosen_col = next((c for c in AUTO_SCORE_COLS if c in df.columns), None)
        if chosen_col is None:
            raise ValueError(f"Could not auto-detect score column. Specify --score-col. Available: {list(df.columns)}")
    elif chosen_col not in df.columns:
        raise ValueError(f"Column {chosen_col!r} not found. Available: {list(df.columns)}")

    out = df[["ticker", chosen_col]].rename(columns={chosen_col: "score"}).copy()
    return out, chosen_col, date_str


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_rebalance_audit_log(
    mode: str,
    dry_run: bool,
    equity_usd: float,
    signal_path: Path,
    score_col: str,
    signal_date: str,
    target_weights: dict[str, float],
    orders: list[dict[str, Any]],
    submissions: list[dict[str, Any]] | None = None,
    audit_dir: Path = AUDIT_DIR,
) -> Path:
    audit_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    out_path = audit_dir / f"rebalance_{stamp}.json"
    payload = {
        "executed_at_utc": now.isoformat(),
        "mode": mode,
        "dry_run": dry_run,
        "equity_usd": round(float(equity_usd), 2),
        "signal_file": str(signal_path),
        "signal_sha256": file_sha256(signal_path),
        "signal_score_col": score_col,
        "signal_date": signal_date,
        "n_target_positions": len(target_weights),
        "n_orders": len(orders),
        "target_weights": {k: round(v, 6) for k, v in sorted(target_weights.items())},
        "orders": orders,
        "submissions": submissions or [],
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path
