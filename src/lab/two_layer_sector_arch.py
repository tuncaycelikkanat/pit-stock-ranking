"""Phase 2A — Two-Layer Equity Ranking Architecture (Sector Rotation + Within-Sector Selection).

Separates any cross-sectional signal into two explicit, strictly causal per-date layers:
  - Layer 1 (`L1_sector`): Sector-level strength (per-(date, sector) mean, ranked to [-1, +1]).
    Captures pure sector rotation across the major SIC-2 buckets (plus OTHER).
  - Layer 2 (`L2_within`): Within-sector stock rank (ranked to [-1, +1] inside each sector,
    mean ≈ 0 per sector). Captures pure stock picking against sector peers.

Fixed-weight blends:
    score_2L(w) = w * L1_sector + (1 - w) * L2_within
for w in (0.00, 0.25, 0.40, 0.50, 0.65, 1.00).

Leaves all frozen `research-freeze-2027-v1` artifacts untouched.

Usage:
  .venv/bin/python -m src.lab.two_layer_sector_arch --oof-cache path/to/b3_news_oof.parquet
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.audit.canonical_eval_all7 import _daily_nw_ff5m
from src.audit.canonical_pnl import run_canonical_daily_pnl
from src.lab.channel_a_full_study import PANEL_PATH, PRICES_PATH
from src.lab.deney1_macro_placebo import _daily_ic
from src.lab.exploratory_b3_news_and_longonly import run_long_only_daily_pnl
from src.lab.ff_alpha_check import FF5_URL, MOM_URL, _download_and_parse_ff

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "artifacts" / "lab" / "two_layer_sector_arch_report.json"
DEFAULT_WEIGHTS: tuple[float, ...] = (0.00, 0.25, 0.40, 0.50, 0.65, 1.00)


def assign_sector_buckets(df: pd.DataFrame, sector_col: str = "sic_2digit", min_stocks: int = 5) -> pd.Series:
    """Map SIC-2 codes with fewer than `min_stocks` issuers on a date to `'OTHER'`."""
    out = pd.Series("OTHER", index=df.index, dtype="object")
    for _, grp in df.groupby("date", sort=False):
        sec = grp[sector_col].astype(str)
        vc = sec.value_counts()
        keep = set(vc[vc >= min_stocks].index)
        out.loc[grp.index] = sec.where(sec.isin(keep), "OTHER")
    return out


def decompose_two_layer_signal(
    df: pd.DataFrame,
    base_col: str,
    sector_col: str = "sector_bucket",
    weights: tuple[float, ...] = DEFAULT_WEIGHTS,
) -> pd.DataFrame:
    """Add orthogonal `L1_sector`, `L2_within`, and fixed blends for `base_col`."""
    out = df.copy()
    l1_col = f"{base_col}_L1_sector"
    l2_col = f"{base_col}_L2_within"

    # Layer 1: sector mean per (date, sector), then cross-sectionally rank-scaled per date to [-1, +1]
    sec_mean = out.groupby(["date", sector_col])[base_col].transform("mean")
    l1_raw = pd.Series(0.0, index=out.index, dtype="float64")
    for _, grp in out.groupby("date", sort=False):
        sm = sec_mean.loc[grp.index]
        uniq_vals = sm.drop_duplicates()
        if len(uniq_vals) > 1:
            ranks = uniq_vals.rank(pct=True, method="average")
            val_map = dict(zip(uniq_vals.to_numpy(), (2.0 * ranks - 1.0).to_numpy()))
            l1_raw.loc[grp.index] = sm.map(val_map).fillna(0.0)
        else:
            l1_raw.loc[grp.index] = 0.0
    out[l1_col] = l1_raw

    # Layer 2: rank inside each (date, sector) to [-1, +1] and center to exact 0 mean per sector
    l2_rank = 2.0 * out.groupby(["date", sector_col])[base_col].rank(pct=True, method="average") - 1.0
    l2_rank = l2_rank.fillna(0.0)
    l2_centered = l2_rank - l2_rank.groupby([out["date"], out[sector_col]]).transform("mean")
    out[l2_col] = l2_centered

    for w in weights:
        tag = f"{base_col}_2L_w{int(round(w * 100)):03d}"
        out[tag] = float(w) * out[l1_col] + (1.0 - float(w)) * out[l2_col]
    return out


def _load_sector_and_risk_cols(out: pd.DataFrame, daily_simple: pd.DataFrame) -> pd.DataFrame:
    """Attach `sic_2digit`, `tech_vol_63d`, and strictly causal `alpha_beta_63d` quickly."""
    out = out.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.normalize()
    out["cik"] = out["cik"].astype(str)

    panel_meta = pd.read_parquet(PANEL_PATH, columns=["date", "cik", "sic_2digit"])
    panel_meta["date"] = pd.to_datetime(panel_meta["date"]).dt.normalize()
    panel_meta["cik"] = panel_meta["cik"].astype(str)
    out = out.merge(panel_meta, on=["date", "cik"], how="left")

    valid_dates = sorted(out["date"].unique())
    ret_lag = daily_simple.shift(1)

    if "tech_vol_63d" not in out.columns:
        vol_df = ret_lag.rolling(63, min_periods=21).std() * np.sqrt(252.0)
        vol_sub = vol_df.reindex(valid_dates).stack(future_stack=True).reset_index()
        vol_sub.columns = ["date", "cik", "tech_vol_63d"]
        vol_sub["cik"] = vol_sub["cik"].astype(str)
        out = out.merge(vol_sub, on=["date", "cik"], how="left")

    # Fast strictly causal (<= t-1) 63-day rolling beta vs equal-weight universe
    if "alpha_beta_63d" not in out.columns:
        mkt = ret_lag.mean(axis=1)
        mkt_var = mkt.rolling(63, min_periods=21).var()
        cov_df = ret_lag.rolling(63, min_periods=21).cov(mkt)
        beta_df = cov_df.div(mkt_var.replace(0.0, np.nan), axis=0).clip(-1.0, 4.0)
        beta_sub = beta_df.reindex(valid_dates).stack(future_stack=True).reset_index()
        beta_sub.columns = ["date", "cik", "alpha_beta_63d"]
        beta_sub["cik"] = beta_sub["cik"].astype(str)
        out = out.merge(beta_sub, on=["date", "cik"], how="left")
    return out


def _evaluate_base(
    df: pd.DataFrame,
    base_col: str,
    daily_simple: pd.DataFrame,
    ff_idx: pd.DataFrame,
    weights: tuple[float, ...] = DEFAULT_WEIGHTS,
) -> dict[str, Any]:
    aug = decompose_two_layer_signal(df, base_col=base_col, weights=weights)
    arms: list[tuple[str, str]] = [(f"{base_col} (baseline)", base_col)]
    for w in weights:
        col = f"{base_col}_2L_w{int(round(w * 100)):03d}"
        if w == 0.0:
            lbl = f"w=0.00 (pure within-sec)"
        elif w == 1.0:
            lbl = f"w=1.00 (pure sector rot)"
        else:
            lbl = f"w={w:.2f} (L1+L2 blend)"
        arms.append((lbl, col))

    n_dates = int(aug["date"].nunique())
    mn_out: dict[str, dict[str, float]] = {}
    print(f"\n=== [{base_col}] MARKET-NEUTRAL L/S ({n_dates} dates, 2017–2025, netted) ===")
    print(f"{'Config':<26} | {'RawIC':>7} | {'NeutIC':>7} | {'Net20%':>7} | {'Net50%':>7} | {'CAGR%':>6} | {'Sh':>5} | {'MDD%':>7} | {'TO%/y':>5} | {'FF5+M α (t21)':>15}")
    print("-" * 119)
    for lbl, col in arms:
        ric = float(_daily_ic(aug, col, neutral=False).mean())
        nic = float(_daily_ic(aug, col, neutral=True).mean())
        r20 = run_canonical_daily_pnl(aug, col, daily_simple, cost_bps=20.0, netted=True)
        r50 = run_canonical_daily_pnl(aug, col, daily_simple, cost_bps=50.0, netted=True)
        ff21 = _daily_nw_ff5m(r20.daily_net, ff_idx, lags=21)
        s = r20.summary
        mn_out[lbl] = {
            "raw_ic": round(ric, 4),
            "neutral_ic": round(nic, 4),
            "net_20bps_pct": round(float(s["cum_net_pct"]), 2),
            "net_50bps_pct": round(float(r50.summary["cum_net_pct"]), 2),
            "cagr_20bps_pct": round(float(s["cagr_net_pct"]), 2),
            "sharpe_20bps": round(float(s["daily_ann_sharpe_net"]), 4),
            "max_dd_20bps_pct": round(float(s["max_dd_net_pct"]), 2),
            "turnover_ann_pct": round(float(s["ann_oneway_turnover_pct"]), 1),
            "ff5_mom_alpha_ann_pct": round(float(ff21["alpha_ann_pct"]), 2),
            "ff5_mom_nw_t21": round(float(ff21["nw_t"]), 2),
        }
        print(
            f"{lbl:<26} | {ric:>+7.4f} | {nic:>+7.4f} | {s['cum_net_pct']:>+6.2f}% | "
            f"{r50.summary['cum_net_pct']:>+6.2f}% | {s['cagr_net_pct']:>+5.2f}% | "
            f"{s['daily_ann_sharpe_net']:>+5.2f} | {s['max_dd_net_pct']:>+6.2f}% | "
            f"{s['ann_oneway_turnover_pct']:>5.1f} | {ff21['alpha_ann_pct']:>+5.2f}% ({ff21['nw_t']:>+5.2f})"
        )

    lo_out: dict[str, dict[str, float]] = {}
    print(f"\n=== [{base_col}] LONG-ONLY TOP 20% ({n_dates} dates, 2017–2025, netted 20 bps) ===")
    print(f"{'Config':<26} | {'Cum%':>8} | {'CAGR%':>6} | {'Vol%':>5} | {'Sh':>5} | {'MDD%':>7} | {'TO%/y':>6}")
    print("-" * 80)
    ew = run_long_only_daily_pnl(aug, base_col, daily_simple, top_q=1.0, cost_bps=20.0, equal_all=True)
    lo_out["equal_weight_291"] = ew
    print(
        f"{'Equal-Weight All 291':<26} | {ew['cum_pct']:>+7.1f}% | {ew['cagr_pct']:>+5.2f}% | "
        f"{ew['vol_pct']:>4.1f}% | {ew['sharpe']:>+5.2f} | {ew['mdd_pct']:>+6.1f}% | {ew['to_pct']:>5.1f}%"
    )
    for lbl, col in arms:
        r = run_long_only_daily_pnl(aug, col, daily_simple, top_q=0.20, cost_bps=20.0, equal_all=False)
        lo_out[lbl] = r
        print(
            f"{lbl:<26} | {r['cum_pct']:>+7.1f}% | {r['cagr_pct']:>+5.2f}% | "
            f"{r['vol_pct']:>4.1f}% | {r['sharpe']:>+5.2f} | {r['mdd_pct']:>+6.1f}% | {r['to_pct']:>5.1f}%"
        )

    return {"market_neutral_ls": mn_out, "long_only_top20": lo_out}


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 2A Two-Layer Sector Rotation + Within-Sector evaluation.")
    ap.add_argument("--oof-cache", type=Path, required=True, help="Path to cached 102-date OOF parquet.")
    ap.add_argument("--min-stocks", type=int, default=5, help="Minimum stocks per SIC-2 bucket before grouping into OTHER.")
    args = ap.parse_args()

    t0 = time.monotonic()
    px = pd.read_parquet(PRICES_PATH, columns=["date", "cik", "adj_close"])
    px["date"] = pd.to_datetime(px["date"]).dt.normalize()
    px["cik"] = px["cik"].astype(str)
    piv = px.pivot(index="date", columns="cik", values="adj_close").sort_index()
    daily_simple = piv.pct_change(fill_method=None)

    ff5 = _download_and_parse_ff(FF5_URL, "ff5_daily.zip", ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"])
    mom = _download_and_parse_ff(MOM_URL, "mom_daily.zip", ["Mom"])
    ff_idx = ff5.merge(mom, on="date", how="inner").set_index("date").sort_index()

    oof = pd.read_parquet(args.oof_cache)
    df = _load_sector_and_risk_cols(oof, daily_simple)
    df["sector_bucket"] = assign_sector_buckets(df, min_stocks=args.min_stocks)
    n_buckets = int(df.groupby("date")["sector_bucket"].nunique().median())
    print(f"Loaded {len(df)} rows across {df['date'].nunique()} dates; median sector buckets = {n_buckets} (min_stocks={args.min_stocks})")

    results = {}
    for base_col in ("B3_News_25", "B3"):
        results[base_col] = _evaluate_base(df, base_col, daily_simple, ff_idx)

    payload = {
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "status": "EXPLORATORY_V2_PHASE2A",
        "frozen_baseline_untouched": "research-freeze-2027-v1",
        "min_stocks_per_sector": args.min_stocks,
        "median_sector_buckets": n_buckets,
        "weights_tested": list(DEFAULT_WEIGHTS),
        "results": results,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved: {OUT_PATH} (elapsed={time.monotonic() - t0:.1f}s)")


if __name__ == "__main__":
    main()
