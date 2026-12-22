"""Point-in-time 3-pillar feature builder and multi-horizon target generator.

Reuses the audited SEC EDGAR fundamental panel and ALFRED macro series while
adding a strictly causal price-based technical indicator block derived from
``data/interim/prices_full.parquet``.

All technical indicators on forecast date ``t`` are computed strictly from
adjusted closing prices available **prior to date t** (shifted by 1 trading
session per issuer) to guarantee zero same-day look-ahead leakage.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from src.lab.events_8k import NEWS_COMPANY_COLS, compute_8k_features_for_panel

ROOT = Path(__file__).resolve().parents[2]
PANEL_PATH = ROOT / "data" / "processed" / "panel_full.parquet"
PRICES_PATH = ROOT / "data" / "interim" / "prices_full.parquet"

FUNDAMENTAL_CHANNELS: list[str] = [
    "ep",
    "bp",
    "sp",
    "fcfp",
    "fcf_margin",
    "fcf_growth_yoy",
    "rev_growth_yoy",
    "roa",
    "gross_profitability",
    "net_debt_to_assets",
    "accruals_gap",
    "current_ratio",
]

FUNDAMENTAL_META_COLS: list[str] = [
    "filing_age_norm",
    "coverage_ratio",
    "derived_q4",
    "asc_606",
    "asc_842",
]

FUNDAMENTAL_LOO_COLS: list[str] = [f"loo_sic_z_{c}" for c in FUNDAMENTAL_CHANNELS]
FUNDAMENTAL_MASK_COLS: list[str] = [f"missing_mask_{c}" for c in FUNDAMENTAL_CHANNELS]

FUNDAMENTAL_COLS: list[str] = (
    FUNDAMENTAL_CHANNELS
    + FUNDAMENTAL_LOO_COLS
    + FUNDAMENTAL_MASK_COLS
    + FUNDAMENTAL_META_COLS
)

MACRO_COLS: list[str] = [
    "gold_ret_21d",
    "gold_vol_63d",
    "real_policy_rate_z",
    "y2_chg_63d",
    "term_spread",
    "term_spread_chg_63d",
    "cpi_yoy",
    "vix_z",
    "usd_broad_ret_63d",
]

TECHNICAL_RAW_COLS: list[str] = [
    "tech_ret_5d",
    "tech_ret_21d",
    "tech_ret_63d",
    "tech_ret_126d",
    "tech_ret_252d",
    "tech_mom_12_1",
    "tech_rsi_14",
    "tech_macd_hist",
    "tech_sma_ratio_20_50",
    "tech_sma_ratio_50_200",
    "tech_price_to_sma_20",
    "tech_price_to_sma_50",
    "tech_price_to_sma_200",
    "tech_ema_ratio_20_63",
    "tech_price_to_ema_50",
    "tech_bb_pct_b",
    "tech_vol_21d",
    "tech_vol_63d",
    "tech_vol_ratio_21_63",
    "tech_drawdown_252d",
    "tech_sharpe_63d",
]

TECHNICAL_CS_COLS: list[str] = [f"cs_z_{c}" for c in [
    "tech_ret_21d",
    "tech_ret_63d",
    "tech_mom_12_1",
    "tech_rsi_14",
    "tech_macd_hist",
    "tech_ema_ratio_20_63",
    "tech_vol_63d",
    "tech_drawdown_252d",
]]

TECHNICAL_COLS: list[str] = TECHNICAL_RAW_COLS + TECHNICAL_CS_COLS

INTERACTION_COLS: list[str] = [
    "ix_net_debt_x_y2_chg",
    "ix_ep_x_real_rate",
    "ix_bp_x_term_spread",
    "ix_fcfp_x_vix",
    "ix_vol63_x_vix",
    "ix_mom63_x_vix",
    "ix_rsi_x_term_chg",
    "ix_rev_growth_x_cpi",
    "ix_roa_x_vix",
]

BLOCK_MAP: dict[str, list[str]] = {
    "fundamental": FUNDAMENTAL_COLS,
    "macro": MACRO_COLS,
    "technical": TECHNICAL_COLS,
    "interactions": INTERACTION_COLS,
    "news_company": NEWS_COMPANY_COLS,
}

VALID_BLOCKS = tuple(BLOCK_MAP.keys())
VALID_HORIZONS = (21, 63)

DEFAULT_DEV_CUTOFF = "2023-01-01"


def _compute_rsi(series: pd.Series, window: int = 14) -> pd.Series:
    """Wilder-style RSI using exponential smoothing on strictly past values."""
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # When avg_loss is 0 and avg_gain > 0 -> RSI = 100; both 0 -> RSI = 50
    all_up = (avg_loss == 0.0) & (avg_gain > 0.0)
    flat = (avg_loss == 0.0) & (avg_gain == 0.0)
    rsi = rsi.mask(all_up, 100.0).mask(flat, 50.0)
    return rsi


def compute_technical_features_for_issuer(
    df_issuer: pd.DataFrame,
    horizons: Iterable[int] = (21,),
) -> pd.DataFrame:
    """Compute causal technical indicators for one issuer sorted by date.

    Every technical feature at row ``t`` uses ONLY ``adj_close`` values up to
    and including ``t - 1``.
    """
    df = df_issuer.sort_values("date").copy()
    adj = pd.to_numeric(df["adj_close"], errors="coerce").astype("float64")
    adj = adj.where(adj > 0.0, np.nan)

    # Strictly shift by 1 session so date t features use only close <= t-1
    p = adj.shift(1)
    log_p = np.log(p)
    daily_lr = log_p.diff()

    df["tech_ret_5d"] = log_p - log_p.shift(5)
    df["tech_ret_21d"] = log_p - log_p.shift(21)
    df["tech_ret_63d"] = log_p - log_p.shift(63)
    df["tech_ret_126d"] = log_p - log_p.shift(126)
    df["tech_ret_252d"] = log_p - log_p.shift(252)
    df["tech_mom_12_1"] = df["tech_ret_252d"] - df["tech_ret_21d"]

    df["tech_rsi_14"] = _compute_rsi(p, window=14)

    ema12 = p.ewm(span=12, min_periods=12, adjust=False).mean()
    ema26 = p.ewm(span=26, min_periods=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, min_periods=9, adjust=False).mean()
    df["tech_macd_hist"] = (macd - signal) / p

    sma20_raw = p.rolling(20, min_periods=20).mean()
    sma50_raw = p.rolling(50, min_periods=50).mean()
    sma200_raw = p.rolling(200, min_periods=100).mean()
    df["tech_sma_ratio_20_50"] = (sma20_raw / sma50_raw) - 1.0
    df["tech_sma_ratio_50_200"] = (sma50_raw / sma200_raw) - 1.0
    df["tech_price_to_sma_20"] = (p / sma20_raw) - 1.0
    df["tech_price_to_sma_50"] = (p / sma50_raw) - 1.0
    df["tech_price_to_sma_200"] = (p / sma200_raw) - 1.0

    ema20 = p.ewm(span=20, min_periods=20, adjust=False).mean()
    ema50 = p.ewm(span=50, min_periods=50, adjust=False).mean()
    ema63 = p.ewm(span=63, min_periods=63, adjust=False).mean()
    df["tech_ema_ratio_20_63"] = (ema20 / ema63) - 1.0
    df["tech_price_to_ema_50"] = (p / ema50) - 1.0

    sma20 = p.rolling(20, min_periods=20).mean()
    std20 = p.rolling(20, min_periods=20).std()
    band_width = 4.0 * std20
    df["tech_bb_pct_b"] = (p - (sma20 - 2.0 * std20)) / band_width.replace(0.0, np.nan)

    vol21 = daily_lr.rolling(21, min_periods=21).std() * np.sqrt(252.0)
    vol63 = daily_lr.rolling(63, min_periods=63).std() * np.sqrt(252.0)
    df["tech_vol_21d"] = vol21
    df["tech_vol_63d"] = vol63
    df["tech_vol_ratio_21_63"] = vol21 / vol63.replace(0.0, np.nan)

    roll_max_252 = p.rolling(252, min_periods=63).max()
    df["tech_drawdown_252d"] = (p / roll_max_252) - 1.0

    vol63_horizon = vol63 * np.sqrt(63.0 / 252.0)
    df["tech_sharpe_63d"] = df["tech_ret_63d"] / vol63_horizon.replace(0.0, np.nan)

    # Extra forward targets aligned to the issuer's session rows
    # (caller should align to the common XNYS calendar for production runs)
    for h in horizons:
        col = f"target_log_ret_{h}d"
        if col not in df.columns:
            fwd = adj.shift(-h)
            df[col] = np.log(fwd / adj)
            df[f"target_date_{h}d"] = df["date"].shift(-h)

    return df


def build_technical_table(
    prices_df: pd.DataFrame,
    forecast_dates: pd.Series | None = None,
    horizons: tuple[int, ...] = (21, 63),
) -> pd.DataFrame:
    """Build causal technical indicators and common-calendar targets for all CIKs."""
    prices = prices_df.copy()
    prices["date"] = pd.to_datetime(prices["date"]).dt.normalize()
    prices["cik"] = prices["cik"].astype(str)

    # Common trading calendar sorted ascending
    calendar = np.sort(prices["date"].unique())
    date_to_idx = {pd.Timestamp(d): i for i, d in enumerate(calendar)}

    parts: list[pd.DataFrame] = []
    for _cik, grp in prices.groupby("cik", sort=False):
        feat = compute_technical_features_for_issuer(grp, horizons=())
        # Compute exact common-calendar forward targets for requested horizons
        adj_by_date = grp.set_index("date")["adj_close"].astype("float64")
        adj_by_date = adj_by_date.where(adj_by_date > 0.0, np.nan)
        for h in horizons:
            target_dates = []
            target_rets = []
            for d in feat["date"]:
                idx = date_to_idx.get(pd.Timestamp(d))
                if idx is None or idx + h >= len(calendar):
                    target_dates.append(pd.NaT)
                    target_rets.append(np.nan)
                    continue
                td = pd.Timestamp(calendar[idx + h])
                p0 = adj_by_date.get(d, np.nan)
                p1 = adj_by_date.get(td, np.nan)
                target_dates.append(td)
                if np.isfinite(p0) and np.isfinite(p1) and p0 > 0.0 and p1 > 0.0:
                    target_rets.append(float(np.log(p1 / p0)))
                else:
                    target_rets.append(np.nan)
            feat[f"target_date_{h}d"] = pd.to_datetime(target_dates)
            feat[f"target_log_ret_{h}d"] = target_rets

        if forecast_dates is not None:
            feat = feat[feat["date"].isin(forecast_dates)]
        keep_cols = ["date", "cik"] + TECHNICAL_RAW_COLS + [
            f"target_date_{h}d" for h in horizons
        ] + [f"target_log_ret_{h}d" for h in horizons]
        parts.append(feat[keep_cols])

    tech = pd.concat(parts, ignore_index=True)

    # Cross-sectional z-scores within each forecast date (strictly same-date)
    for src_col in [
        "tech_ret_21d",
        "tech_ret_63d",
        "tech_mom_12_1",
        "tech_rsi_14",
        "tech_macd_hist",
        "tech_ema_ratio_20_63",
        "tech_vol_63d",
        "tech_drawdown_252d",
    ]:
        grp_s = tech.groupby("date")[src_col]
        mean = grp_s.transform("mean")
        std = grp_s.transform("std").replace(0.0, np.nan)
        tech[f"cs_z_{src_col}"] = ((tech[src_col] - mean) / std).clip(-5.0, 5.0)

    return tech


def add_interactions(df: pd.DataFrame) -> pd.DataFrame:
    """Add domain-grounded macro x fundamental and macro x technical interactions."""
    out = df.copy()
    out["ix_net_debt_x_y2_chg"] = out["net_debt_to_assets"] * out["y2_chg_63d"]
    out["ix_ep_x_real_rate"] = out["ep"] * out["real_policy_rate_z"]
    out["ix_bp_x_term_spread"] = out["bp"] * out["term_spread"]
    out["ix_fcfp_x_vix"] = out["fcfp"] * out["vix_z"]
    out["ix_vol63_x_vix"] = out["tech_vol_63d"] * out["vix_z"]
    out["ix_mom63_x_vix"] = out["tech_ret_63d"] * out["vix_z"]
    out["ix_rsi_x_term_chg"] = ((out["tech_rsi_14"] - 50.0) / 50.0) * out["term_spread_chg_63d"]
    out["ix_rev_growth_x_cpi"] = out["rev_growth_yoy"] * out["cpi_yoy"]
    out["ix_roa_x_vix"] = out["roa"] * out["vix_z"]
    return out


def select_feature_columns(blocks: Iterable[str]) -> list[str]:
    """Resolve ordered, deduplicated feature columns for the requested blocks."""
    cols: list[str] = []
    for block in blocks:
        b = block.strip().lower()
        if b not in BLOCK_MAP:
            raise ValueError(f"Unknown feature block {block!r}. Valid: {VALID_BLOCKS}")
        for c in BLOCK_MAP[b]:
            if c not in cols:
                cols.append(c)
    if not cols:
        raise ValueError("At least one feature block must be selected.")
    return cols


def load_lab_dataset(
    panel_path: Path = PANEL_PATH,
    prices_path: Path = PRICES_PATH,
    horizon: int = 63,
    max_date: str | None = DEFAULT_DEV_CUTOFF,
) -> pd.DataFrame:
    """Load the merged 3-pillar dataset with strict date & target cutoff isolation.

    When ``max_date`` is provided (default ``2023-01-01``), rows where either
    the forecast ``date`` OR the ``target_date`` for the chosen horizon is on or
    after ``max_date`` are excluded at load time.
    """
    if horizon not in VALID_HORIZONS:
        raise ValueError(f"Unsupported horizon {horizon}. Valid: {VALID_HORIZONS}")

    panel = pd.read_parquet(panel_path)
    panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
    panel["cik"] = panel["cik"].astype(str)
    panel["target_date"] = pd.to_datetime(panel["target_date"]).dt.normalize()

    # Early cutoff on panel to avoid ever loading locked rows for dev runs
    if max_date is not None:
        cutoff = pd.Timestamp(max_date).normalize()
        panel = panel[panel["date"] < cutoff].copy()

    forecast_dates = pd.Series(panel["date"].unique())
    prices = pd.read_parquet(
        prices_path,
        columns=["date", "cik", "adj_close"],
    )
    tech = build_technical_table(
        prices,
        forecast_dates=forecast_dates,
        horizons=(21, 63),
    )

    merged = panel.merge(
        tech.drop(columns=["target_date_63d", "target_log_ret_63d"], errors="ignore"),
        on=["date", "cik"],
        how="left",
        validate="one_to_one",
    )
    merged = add_interactions(merged)

    ev8k = compute_8k_features_for_panel(merged[["date", "cik"]])
    merged = merged.merge(ev8k, on=["date", "cik"], how="left", validate="one_to_one")

    if horizon == 63:
        merged["lab_target_date"] = merged["target_date"]
        merged["lab_target_raw"] = pd.to_numeric(merged["target_log_ret_63d"], errors="coerce")
    else:
        merged["lab_target_date"] = pd.to_datetime(merged[f"target_date_{horizon}d"]).dt.normalize()
        merged["lab_target_raw"] = pd.to_numeric(merged[f"target_log_ret_{horizon}d"], errors="coerce")

    if max_date is not None:
        cutoff = pd.Timestamp(max_date).normalize()
        merged = merged[
            (merged["date"] < cutoff) & (merged["lab_target_date"] < cutoff)
        ].copy()

    merged = merged[np.isfinite(merged["lab_target_raw"])].copy()
    merged = merged.sort_values(["date", "cik"]).reset_index(drop=True)
    return merged
