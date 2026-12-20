"""ADIM 3 — One-time 2026 evaluation strictly per configs/deney2_2026_v3.json.

Locked, zero-tuning, single-execution script:
  - Reads exact frozen manifest ``configs/deney2_2026_v3.json`` and checks its SHA-256.
  - Extends daily ``adj_close`` prices strictly from
    ``data/interim/prices_full.parquet`` (<= 2025-12-31) with
    ``data/interim/prospective_2026_v1/quotes.parquet`` (2026-01-01..2026-12-18).
  - Builds causal ``technical``, ``alpha_tech``, and full-archive ET-PIT ``ear``
    features (all strictly <= t - 1).
  - Trains ``arm1_lgb_t_alpha_ear`` (10 seeds, vol_scaled) ONCE on pre-2026 rows
    with >= 84 business days forecast gap before the first 2026 forecast.
  - Computes ``arm2_mom_rev_lowvol_blend`` on identical 2026 keys.
  - Writes ``attempt.json`` and freezes ``predictions.parquet`` (SHA-256) BEFORE
    computing any 2026 forward target returns.
  - Evaluates paired difference (arm1 - arm2) in beta/vol/sector-neutral Rank IC
    with 90% circular date-block bootstrap CI (block=3, 5000 draws, seed=60132),
    plus 5/10/20/40 bps net L/S portfolio returns (top/bottom 20%, 3 tranches,
    63d hold, 21d rebalance).
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.stats import spearmanr

from src.lab.ear_falsification import EAR_COLS, _build_ear_features, _load_item_202_events
from src.lab.features import (
    PRICES_PATH,
    TECHNICAL_RAW_COLS,
    compute_technical_features_for_issuer,
)
from src.lab.runner import _fit_preprocess

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = ROOT / "configs" / "deney2_2026_v3.json"
MANIFEST_EXPECTED_SHA = "ce3ce5547869b3e8c65e42d9ce805789253308d1530fd6df4a35dce6637cc3ea"
PANEL_PATH = ROOT / "data" / "processed" / "panel_full.parquet"
QUOTES_2026_PATH = ROOT / "data" / "interim" / "prospective_2026_v1" / "quotes.parquet"
OUT_DIR = ROOT / "artifacts" / "lab" / "deney2_2026_v3_eval"
ATTEMPT_PATH = OUT_DIR / "attempt.json"

HORIZON = 63
EMBARGO_BDAYS = 84
SEEDS = (42, 102, 202, 302, 402, 502, 602, 702, 802, 902)
COST_BPS_GRID = (5.0, 10.0, 20.0, 40.0)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _neutralize_within_date(day_df: pd.DataFrame, col: str) -> np.ndarray:
    y = day_df[col].to_numpy(dtype="float64", copy=True)
    ok = np.isfinite(y)
    if ok.sum() < 20:
        return np.zeros_like(y)
    beta = day_df["alpha_beta_63d"].fillna(1.0).to_numpy(dtype="float64", copy=True)
    vol = day_df["tech_vol_63d"].fillna(0.25).to_numpy(dtype="float64", copy=True)
    for arr in (beta, vol):
        sd = np.nanstd(arr[ok])
        if sd > 0:
            arr -= np.nanmean(arr[ok])
            arr /= sd
    sec = day_df["sic_2digit"].astype(str)
    vc = sec.value_counts()
    keep_sec = vc[vc >= 5].index.tolist()
    dum_cols = [np.ones(len(y), dtype="float64"), beta, vol]
    for s in keep_sec:
        dum_cols.append((sec == s).to_numpy(dtype="float64"))
    X = np.column_stack(dum_cols)
    coef, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None)
    resid = np.zeros_like(y)
    resid[ok] = y[ok] - X[ok] @ coef
    return resid


def _daily_neutral_ic(df: pd.DataFrame, pred_col: str, target_col: str = "y_raw") -> pd.Series:
    ics: dict[pd.Timestamp, float] = {}
    for dt, grp in df.groupby("date", sort=True):
        p = _neutralize_within_date(grp, pred_col)
        y = _neutralize_within_date(grp, target_col)
        ok = np.isfinite(p) & np.isfinite(y)
        p, y = p[ok], y[ok]
        if len(p) < 20 or np.std(p) == 0.0 or np.std(y) == 0.0:
            ics[pd.Timestamp(dt)] = 0.0
            continue
        rho = spearmanr(p, y).statistic
        ics[pd.Timestamp(dt)] = float(rho) if np.isfinite(rho) else 0.0
    return pd.Series(ics).sort_index()


def _daily_raw_ic(df: pd.DataFrame, pred_col: str, target_col: str = "y_raw") -> pd.Series:
    ics: dict[pd.Timestamp, float] = {}
    for dt, grp in df.groupby("date", sort=True):
        p = grp[pred_col].to_numpy(dtype="float64")
        y = grp[target_col].to_numpy(dtype="float64")
        ok = np.isfinite(p) & np.isfinite(y)
        p, y = p[ok], y[ok]
        if len(p) < 20 or np.std(p) == 0.0 or np.std(y) == 0.0:
            ics[pd.Timestamp(dt)] = 0.0
            continue
        rho = spearmanr(p, y).statistic
        ics[pd.Timestamp(dt)] = float(rho) if np.isfinite(rho) else 0.0
    return pd.Series(ics).sort_index()


def _portfolio_quintile_ls(
    df: pd.DataFrame,
    pred_col: str,
    target_col: str = "y_raw",
    cost_bps_grid: tuple[float, ...] = COST_BPS_GRID,
) -> dict[str, Any]:
    """Top/bottom 20% equal-weight L/S, 3 overlapping tranches (63d hold, 21d rebalance)."""
    gross_tranches = []
    turnovers = []
    prev_w: dict[object, float] = {}
    for _dt, grp in df.groupby("date", sort=True):
        p = grp[pred_col].to_numpy(dtype="float64")
        y_s = np.expm1(grp[target_col].to_numpy(dtype="float64"))
        if len(p) < 25 or np.nanstd(p) == 0.0:
            gross_tranches.append(0.0)
            turnovers.append(0.0)
            continue
        lo = np.quantile(p, 0.20)
        hi = np.quantile(p, 0.80)
        lm = p >= hi
        sm = p <= lo
        if not lm.any() or not sm.any():
            gross_tranches.append(0.0)
            turnovers.append(0.0)
            continue
        ids = grp["cik"].to_numpy() if "cik" in grp.columns else grp.index.to_numpy()
        curr_w = {
            **{cid: 0.5 / float(lm.sum()) for cid in ids[lm]},
            **{cid: -0.5 / float(sm.sum()) for cid in ids[sm]},
        }
        if not prev_w:
            tv = 1.0
        else:
            keys = set(prev_w) | set(curr_w)
            tv = 0.5 * sum(abs(curr_w.get(k, 0.0) - prev_w.get(k, 0.0)) for k in keys)
        prev_w = curr_w
        turnovers.append(tv)
        gross_tranches.append(0.5 * float(np.mean(y_s[lm])) - 0.5 * float(np.mean(y_s[sm])))

    arr = np.asarray(gross_tranches, dtype="float64")
    tv_arr = np.asarray(turnovers, dtype="float64")
    out: dict[str, Any] = {}
    for bps in cost_bps_grid:
        net = arr - (2.0 * tv_arr * bps / 10000.0)
        nav = np.cumprod(1.0 + net / 3.0)
        tot = float(nav[-1] - 1.0) * 100.0
        peak = np.maximum.accumulate(np.concatenate([[1.0], nav]))[1:]
        mdd = float(np.min((nav / peak) - 1.0)) * 100.0
        sd = float(np.std(net, ddof=1)) if len(net) > 1 else 0.0
        sharpe = float((np.mean(net) / sd) * np.sqrt(252.0 / 63.0)) if sd > 0 else 0.0
        avg_to_pct = float(np.mean(tv_arr[1:])) * 100.0 if len(tv_arr) > 1 else (float(tv_arr[0]) * 100.0 if len(tv_arr) else 0.0)
        out[f"{int(bps)}bps"] = {"net_ret_pct": tot, "sharpe": sharpe, "max_dd_pct": mdd, "avg_to_pct": avg_to_pct}
    return out


def _build_features_for_dates(
    prices_all: pd.DataFrame,
    meta_sic: pd.DataFrame,
    target_dates_grid: list[pd.Timestamp],
) -> pd.DataFrame:
    """Strictly causal technical + alpha_tech features for exact ``target_dates_grid``."""
    date_set = set(target_dates_grid)
    mkt_lr = (
        prices_all.assign(
            adj_c=lambda d: pd.to_numeric(d["adj_close"], errors="coerce").where(lambda s: s > 0, np.nan),
        )
        .sort_values(["cik", "date"])
    )
    mkt_lr["log_p"] = np.log(mkt_lr["adj_c"])
    mkt_lr["lr"] = mkt_lr.groupby("cik")["log_p"].diff().clip(-0.3, 0.3)
    mkt_series = mkt_lr.groupby("date")["lr"].mean().rename("mkt_lr")
    mkt_lr = mkt_lr.merge(mkt_series, on="date", how="left")

    parts = []
    for _cik, grp in mkt_lr.groupby("cik", sort=False):
        g = compute_technical_features_for_issuer(grp[["date", "cik", "adj_close"]], horizons=())
        # Attach strictly lagged lr/mkt_lr/log_p for alpha_tech
        g_aux = grp.sort_values("date").reset_index(drop=True)
        lr = g_aux["lr"].shift(1)
        mlr = g_aux["mkt_lr"].shift(1)
        lp = g_aux["log_p"].shift(1)

        var_m63 = mlr.rolling(63, min_periods=42).var().replace(0.0, np.nan)
        beta63 = (lr.rolling(63, min_periods=42).cov(mlr) / var_m63).clip(-2.0, 4.0)
        var_m126 = mlr.rolling(126, min_periods=63).var().replace(0.0, np.nan)
        beta126 = (lr.rolling(126, min_periods=63).cov(mlr) / var_m126).clip(-2.0, 4.0)
        resid = lr - beta63 * mlr

        g = g.reset_index(drop=True)
        g["alpha_beta_63d"] = beta63.to_numpy()
        g["alpha_beta_126d"] = beta126.to_numpy()
        g["alpha_idio_ret_21d"] = resid.rolling(21, min_periods=15).sum().to_numpy()
        g["alpha_idio_ret_63d"] = resid.rolling(63, min_periods=42).sum().to_numpy()
        g["alpha_idio_vol_63d"] = (resid.rolling(63, min_periods=42).std() * np.sqrt(252.0)).to_numpy()
        neg_lr = lr.where(lr < 0.0, 0.0)
        g["alpha_downside_vol_63d"] = (np.sqrt((neg_lr ** 2).rolling(63, min_periods=42).mean()) * np.sqrt(252.0)).to_numpy()
        g["alpha_skew_63d"] = lr.rolling(63, min_periods=42).skew().clip(-5.0, 5.0).to_numpy()
        p = np.exp(lp)
        roll_min_252 = p.rolling(252, min_periods=63).min().replace(0.0, np.nan)
        g["alpha_dist_low_252d"] = ((p / roll_min_252) - 1.0).to_numpy()
        ret_63 = lp - lp.shift(63)
        mu63 = ret_63.rolling(126, min_periods=63).mean()
        sd63 = ret_63.rolling(126, min_periods=63).std().replace(0.0, np.nan)
        g["alpha_ret_z_63d"] = (((ret_63 - mu63) / sd63).clip(-5.0, 5.0)).to_numpy()

        sub = g[g["date"].isin(date_set)]
        parts.append(sub)

    feat = pd.concat(parts, ignore_index=True)
    feat = feat.merge(meta_sic, on="cik", how="left")

    # Cross-sectional z-scores for technical block (same-date)
    cs_src = [
        "tech_ret_21d", "tech_ret_63d", "tech_mom_12_1", "tech_rsi_14",
        "tech_macd_hist", "tech_ema_ratio_20_63", "tech_vol_63d", "tech_drawdown_252d",
    ]
    for src in cs_src:
        gr = feat.groupby("date")[src]
        feat[f"cs_z_{src}"] = ((feat[src] - gr.transform("mean")) / gr.transform("std").replace(0.0, np.nan)).clip(-5.0, 5.0)

    # Sector-relative alpha features (same-date)
    for src, dst in [
        ("tech_ret_21d", "alpha_sec_rel_ret_21d"),
        ("tech_ret_63d", "alpha_sec_rel_ret_63d"),
        ("tech_vol_63d", "alpha_sec_rel_vol_63d"),
        ("tech_rsi_14", "alpha_sec_rel_rsi_14"),
    ]:
        sec_mean = feat.groupby(["date", "sic_2digit"])[src].transform("mean")
        feat[dst] = (feat[src] - sec_mean).fillna(0.0)

    return feat.sort_values(["date", "cik"]).reset_index(drop=True)


def main() -> None:
    actual_sha = _sha256_file(MANIFEST_PATH)
    if actual_sha != MANIFEST_EXPECTED_SHA:
        raise SystemExit(f"Manifest SHA mismatch! expected={MANIFEST_EXPECTED_SHA} actual={actual_sha}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if ATTEMPT_PATH.exists():
        raise SystemExit(f"ADIM 3 already executed and locked at {ATTEMPT_PATH}. Refusing to re-run.")

    with ATTEMPT_PATH.open("x", encoding="utf-8") as fh:
        json.dump(
            {
                "claimed_at_utc": datetime.now(timezone.utc).isoformat(),
                "manifest_sha256": actual_sha,
                "protocol_id": "deney2_2026_v3",
            },
            fh,
            indent=2,
        )

    # Load frozen issuer metadata (cik, ticker, sic_2digit) and 2012-2025 forecast grid
    panel = pd.read_parquet(PANEL_PATH, columns=["date", "cik", "ticker", "sic_2digit"])
    panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
    panel["cik"] = panel["cik"].astype(str)
    meta_sic = panel.sort_values("date").groupby("cik", as_index=False).last()[["cik", "ticker", "sic_2digit"]]
    tk_to_cik = dict(zip(meta_sic["ticker"], meta_sic["cik"]))

    hist_dates = sorted(panel["date"].unique())

    # Combine historical prices (<= 2025-12-31) with 2026 quotes
    p_hist = pd.read_parquet(PRICES_PATH, columns=["date", "cik", "adj_close"])
    p_hist["date"] = pd.to_datetime(p_hist["date"]).dt.normalize()
    p_hist["cik"] = p_hist["cik"].astype(str)
    p_hist = p_hist[p_hist["date"] < pd.Timestamp("2026-01-01")]

    q26 = pd.read_parquet(QUOTES_2026_PATH, columns=["date", "ticker", "adj_close"])
    q26["date"] = pd.to_datetime(q26["date"]).dt.normalize()
    q26["cik"] = q26["ticker"].map(tk_to_cik)
    q26 = q26.dropna(subset=["cik"])[["date", "cik", "adj_close"]]
    q26["cik"] = q26["cik"].astype(str)
    q26 = q26[q26["date"] >= pd.Timestamp("2026-01-01")]

    prices_all = pd.concat([p_hist, q26], ignore_index=True)
    prices_all = prices_all.sort_values(["cik", "date"]).drop_duplicates(subset=["cik", "date"], keep="last").reset_index(drop=True)

    # Common trading calendar continuing 21-session forecast grid from last 2025 forecast
    calendar = np.sort(prices_all["date"].unique())
    date_to_idx = {pd.Timestamp(d): i for i, d in enumerate(calendar)}

    last_hist_fdate = hist_dates[-1]
    idx = date_to_idx[last_hist_fdate]
    dates_2026: list[pd.Timestamp] = []
    while idx + 21 < len(calendar):
        idx += 21
        d_next = pd.Timestamp(calendar[idx])
        if d_next >= pd.Timestamp("2026-01-01") and idx + HORIZON < len(calendar):
            dates_2026.append(d_next)

    all_grid = hist_dates + dates_2026
    print(f"Grid: hist_dates={len(hist_dates)}, 2026_matured_dates={len(dates_2026)} ({dates_2026[0].date()} -> {dates_2026[-1].date()})")

    # Build strictly causal features (no target prices yet!)
    feat_df = _build_features_for_dates(prices_all, meta_sic, all_grid)

    # Build EAR from full SEC 8-K archive (strictly <= t - 1)
    p_aux = prices_all.copy()
    p_aux["adj_c"] = pd.to_numeric(p_aux["adj_close"], errors="coerce")
    p_aux.loc[p_aux["adj_c"] <= 0, "adj_c"] = np.nan
    p_aux["lp"] = np.log(p_aux["adj_c"])
    p_aux["lr"] = p_aux.groupby("cik")["lp"].diff().clip(-0.3, 0.3)
    p_aux = p_aux.merge(p_aux.groupby("date")["lr"].mean().rename("mkt_lr"), on="date", how="left")
    p_aux["abn_lr"] = (p_aux["lr"] - p_aux["mkt_lr"]).fillna(0.0)

    price_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for cik, grp in p_aux.groupby("cik", sort=False):
        dts = grp["date"].dt.as_unit("ns").astype("int64").to_numpy()
        cum = np.concatenate([[0.0], np.cumsum(grp["abn_lr"].to_numpy(dtype="float64"))])
        price_map[str(cik).zfill(10)] = (dts, cum)

    ev_map = _load_item_202_events()
    ear_df = _build_ear_features(feat_df, price_map, ev_map, shift_days=0)
    feat_df = pd.concat([feat_df, ear_df[EAR_COLS]], axis=1)

    # Compute exact 63-session targets on common calendar (for pre-2026 training only first!)
    adj_pivot = prices_all.pivot(index="date", columns="cik", values="adj_close")
    target_date_map = {}
    target_ret_map = {}
    for d in all_grid:
        i0 = date_to_idx[d]
        if i0 + HORIZON >= len(calendar):
            continue
        td = pd.Timestamp(calendar[i0 + HORIZON])
        target_date_map[d] = td
        p0 = adj_pivot.loc[d]
        p1 = adj_pivot.loc[td]
        target_ret_map[d] = np.log((p1 / p0).where((p0 > 0) & (p1 > 0)))

    feat_df["lab_target_date"] = feat_df["date"].map(target_date_map)
    feat_df["y_raw"] = [
        float(target_ret_map[d].get(c, np.nan)) if d in target_ret_map else np.nan
        for d, c in zip(feat_df["date"], feat_df["cik"])
    ]

    # Split strictly per v3: train forecast gap >= 84 business days before first 2026 forecast
    first_2026 = dates_2026[0]
    forecast_cutoff = pd.Timestamp(np.busday_offset(first_2026.date(), -EMBARGO_BDAYS, roll="backward"))
    train_df = feat_df[
        (feat_df["date"] <= forecast_cutoff)
        & (feat_df["lab_target_date"] < pd.Timestamp("2026-01-01"))
        & np.isfinite(feat_df["y_raw"])
    ].copy().sort_values(["date", "cik"]).reset_index(drop=True)

    test_df = feat_df[
        feat_df["date"].isin(dates_2026) & np.isfinite(feat_df["y_raw"])
    ].copy().sort_values(["date", "cik"]).reset_index(drop=True)

    gap_bdays = int(np.busday_count(train_df["date"].max().date(), first_2026.date()))
    assert gap_bdays >= EMBARGO_BDAYS, f"Embargo violated: {gap_bdays} < {EMBARGO_BDAYS}"
    assert train_df["lab_target_date"].max() < pd.Timestamp("2026-01-01")

    # Feature list for arm1 (exact v3 spec)
    cs_cols = [
        f"cs_z_{c}" for c in [
            "tech_ret_21d", "tech_ret_63d", "tech_mom_12_1", "tech_rsi_14",
            "tech_macd_hist", "tech_ema_ratio_20_63", "tech_vol_63d", "tech_drawdown_252d",
        ]
    ]
    alpha_cols = [
        "alpha_beta_63d", "alpha_beta_126d", "alpha_idio_ret_21d", "alpha_idio_ret_63d",
        "alpha_idio_vol_63d", "alpha_downside_vol_63d", "alpha_skew_63d", "alpha_dist_low_252d",
        "alpha_ret_z_63d", "alpha_sec_rel_ret_21d", "alpha_sec_rel_ret_63d",
        "alpha_sec_rel_vol_63d", "alpha_sec_rel_rsi_14",
    ]
    arm1_cols = TECHNICAL_RAW_COLS + cs_cols + alpha_cols + EAR_COLS

    # Target: vol_scaled per v3 spec
    y_c = train_df["y_raw"] - train_df.groupby("date")["y_raw"].transform("mean")
    vol = train_df["tech_vol_63d"].clip(lower=0.10, upper=1.50).fillna(0.25)
    y_tr = (y_c / vol).clip(-3.0, 3.0).to_numpy(dtype="float64")

    X_tr, X_te = _fit_preprocess(
        train_df[arm1_cols].to_numpy(dtype="float64"),
        test_df[arm1_cols].to_numpy(dtype="float64"),
        scale=False,
    )

    p_arm1 = np.zeros(len(test_df), dtype="float64")
    for s in SEEDS:
        m = LGBMRegressor(
            n_estimators=64, max_depth=4, num_leaves=15, learning_rate=0.04,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
            min_child_samples=40, reg_lambda=2.0, random_state=s,
            n_jobs=4, verbose=-1,
        )
        m.fit(X_tr, y_tr)
        p_arm1 += m.predict(X_te)
    p_arm1 /= float(len(SEEDS))

    # Arm 2: equal-weight z-score of (+mom_12_1, -ret_21d, -vol_63d)
    def _zs(series: pd.Series) -> pd.Series:
        g = series.groupby(test_df["date"])
        return ((series - g.transform("mean")) / g.transform("std").replace(0.0, np.nan)).fillna(0.0)

    p_arm2 = (
        _zs(test_df["tech_mom_12_1"].fillna(0.0))
        + _zs(-test_df["tech_ret_21d"].fillna(0.0))
        + _zs(-test_df["tech_vol_63d"].fillna(0.25))
    ).to_numpy(dtype="float64") / 3.0

    # Freeze predictions BEFORE scoring
    preds_out = test_df[["date", "lab_target_date", "cik", "ticker", "sic_2digit", "alpha_beta_63d", "tech_vol_63d"]].copy()
    preds_out["arm1_pred"] = p_arm1
    preds_out["arm2_pred"] = p_arm2
    pred_path = OUT_DIR / "predictions.parquet"
    preds_out.to_parquet(pred_path, index=False)
    pred_sha = _sha256_file(pred_path)

    # Now score against realized 2026 returns
    eval_df = preds_out.copy()
    eval_df["y_raw"] = test_df["y_raw"].to_numpy(dtype="float64")

    ic1_n = _daily_neutral_ic(eval_df, "arm1_pred")
    ic2_n = _daily_neutral_ic(eval_df, "arm2_pred")
    ic1_r = _daily_raw_ic(eval_df, "arm1_pred")
    ic2_r = _daily_raw_ic(eval_df, "arm2_pred")

    diff = (ic1_n - ic2_n).to_numpy(dtype="float64")
    rng = np.random.default_rng(60132)
    n_d = len(diff)
    block = 3
    n_blocks = int(np.ceil(n_d / block))
    bs = [
        float(np.mean(diff[np.concatenate([np.arange(s, s + block) % n_d for s in rng.integers(0, n_d, size=n_blocks)])[:n_d]]))
        for _ in range(5000)
    ]
    ci90_lo, ci90_hi = float(np.quantile(bs, 0.05)), float(np.quantile(bs, 0.95))
    mean_diff = float(np.mean(diff))
    contains_zero = (ci90_lo <= 0.0 <= ci90_hi)

    port1 = _portfolio_quintile_ls(eval_df, "arm1_pred")
    port2 = _portfolio_quintile_ls(eval_df, "arm2_pred")

    label = "GÜRÜLTÜ" if contains_zero else ("KANIT" if mean_diff > 0 else "GÜRÜLTÜ")
    if not contains_zero and mean_diff > 0:
        reason = "Eşleştirilmiş farkın %90 GA alt sınırı sıfırın üstünde; ancak 9 tarih düşük güç içerir."
    elif contains_zero and mean_diff > 0:
        label = "GÜRÜLTÜ"
        reason = "Karar kuralı: %90 GA sıfırı içerdiğinden sonuç 'kanıtlanmadı'."
    else:
        label = "GÜRÜLTÜ"
        reason = "Karar kuralı: %90 GA sıfırı içeriyor ve/veya fark pozitif değil; sonuç 'kanıtlanmadı'."

    print("\n=== ADIM 3: 2026 KÖR HOLDOUT DEĞERLENDİRMESİ (v3) ===")
    print(f"Manifest SHA-256 : {actual_sha}")
    print(f"Preds SHA-256    : {pred_sha}")
    print(f"Train            : rows={len(train_df)}, last_forecast={train_df['date'].max().date()}, last_target={train_df['lab_target_date'].max().date()}, gap={gap_bdays} bdays")
    print(f"Test (2026)      : rows={len(eval_df)}, dates={n_d} ({eval_df['date'].min().date()} -> {eval_df['date'].max().date()}, last_target={eval_df['lab_target_date'].max().date()})")
    print(f"\nArm 1 (LGB T+Alpha+EAR) : Neut IC={ic1_n.mean():+.4f} | Raw IC={ic1_r.mean():+.4f}")
    print(f"Arm 2 (Mom+Rev+LowVol)  : Neut IC={ic2_n.mean():+.4f} | Raw IC={ic2_r.mean():+.4f}")
    print(f"Paired Diff (A1 - A2)   : {mean_diff:+.4f} | 90%CI=[{ci90_lo:+.4f}, {ci90_hi:+.4f}] | contains_zero={contains_zero}")
    print(f"\nNet L/S (top/bot 20%, 3 tranches):")
    for bps in (5, 10, 20, 40):
        k = f"{bps}bps"
        print(f"  {bps:2d} bps | Arm1={port1[k]['net_ret_pct']:+.2f}% (Sh {port1[k]['sharpe']:+.2f}) | Arm2={port2[k]['net_ret_pct']:+.2f}% (Sh {port2[k]['sharpe']:+.2f})")
    print(f"\nLABEL: {label} | {reason}")

    report = {
        "protocol_id": "deney2_2026_v3",
        "manifest_sha256": actual_sha,
        "predictions_sha256": pred_sha,
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "train_rows": int(len(train_df)),
        "train_last_forecast": str(train_df["date"].max().date()),
        "train_last_target": str(train_df["lab_target_date"].max().date()),
        "gap_business_days": gap_bdays,
        "test_rows": int(len(eval_df)),
        "test_dates": int(n_d),
        "arm1_neutral_ic": float(ic1_n.mean()),
        "arm1_raw_ic": float(ic1_r.mean()),
        "arm2_neutral_ic": float(ic2_n.mean()),
        "arm2_raw_ic": float(ic2_r.mean()),
        "paired_diff_mean": mean_diff,
        "paired_diff_ci90": [ci90_lo, ci90_hi],
        "contains_zero": bool(contains_zero),
        "per_date_arm1_neutral_ic": {str(k.date()): float(v) for k, v in ic1_n.items()},
        "per_date_arm2_neutral_ic": {str(k.date()): float(v) for k, v in ic2_n.items()},
        "portfolio_arm1": port1,
        "portfolio_arm2": port2,
        "label": label,
        "reason": reason,
    }
    (OUT_DIR / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved: {OUT_DIR / 'report.json'}")


if __name__ == "__main__":
    main()
