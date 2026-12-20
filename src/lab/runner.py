"""Isolated walk-forward experiment runner with purge/embargo and trial registry."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import RobustScaler
from xgboost import XGBRegressor

from src.lab.features import (
    DEFAULT_DEV_CUTOFF,
    VALID_HORIZONS,
    load_lab_dataset,
    select_feature_columns,
)

ROOT = Path(__file__).resolve().parents[2]
LAB_ARTIFACTS = ROOT / "artifacts" / "lab"
TRIALS_PATH = LAB_ARTIFACTS / "trials.jsonl"

DEFAULT_VAL_WINDOWS: tuple[tuple[str, str], ...] = (
    ("2017-01-01", "2018-12-31"),
    ("2019-01-01", "2020-12-31"),
    ("2021-01-01", "2022-12-31"),
)

VALID_MODELS = ("xgb", "lgb", "rf", "ridge")
VALID_TARGET_MODES = ("raw", "date_centered")


@dataclass(frozen=True)
class LabExperiment:
    name: str
    blocks: tuple[str, ...]
    horizon: int = 63
    target_mode: str = "date_centered"
    model: str = "xgb"
    seeds: tuple[int, ...] = (42, 102, 202)
    embargo_sessions: int = 5
    max_date: str | None = DEFAULT_DEV_CUTOFF
    val_windows: tuple[tuple[str, str], ...] = DEFAULT_VAL_WINDOWS
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def config_hash(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, default=str)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def validate(self) -> None:
        if self.horizon not in VALID_HORIZONS:
            raise ValueError(f"Unsupported horizon {self.horizon}. Valid: {VALID_HORIZONS}")
        if self.target_mode not in VALID_TARGET_MODES:
            raise ValueError(
                f"Unsupported target_mode {self.target_mode!r}. Valid: {VALID_TARGET_MODES}"
            )
        if self.model not in VALID_MODELS:
            raise ValueError(f"Unsupported model {self.model!r}. Valid: {VALID_MODELS}")
        select_feature_columns(self.blocks)


@dataclass(frozen=True)
class FoldSplit:
    fold: int
    train_idx: np.ndarray
    val_idx: np.ndarray
    train_end_date: pd.Timestamp
    train_max_target_date: pd.Timestamp
    val_start_date: pd.Timestamp
    val_end_date: pd.Timestamp
    min_gap_sessions_actual: int


def make_purged_splits(
    df: pd.DataFrame,
    horizon: int,
    embargo_sessions: int = 5,
    val_windows: tuple[tuple[str, str], ...] = DEFAULT_VAL_WINDOWS,
) -> list[FoldSplit]:
    """Create expanding walk-forward folds with hard purge + embargo boundaries.

    Guarantees:
    - All issuers on the same forecast date live in the same split.
    - Every training row's ``lab_target_date`` is strictly before the first
      validation forecast date minus ``embargo_sessions`` business-day buffer
      (conservatively enforced via unique forecast/target calendar ordering).
    """
    dates = pd.to_datetime(df["date"]).dt.normalize()
    target_dates = pd.to_datetime(df["lab_target_date"]).dt.normalize()
    min_gap_calendar_days = int(np.ceil((horizon + embargo_sessions) * 7.0 / 5.0))

    # Approximate trading sessions between two dates using numpy busday_count
    splits: list[FoldSplit] = []
    for i, (w_start, w_end) in enumerate(val_windows, start=1):
        vs = pd.Timestamp(w_start).normalize()
        ve = pd.Timestamp(w_end).normalize()
        val_mask = (dates >= vs) & (dates <= ve)
        if not val_mask.any():
            continue
        actual_val_start = dates[val_mask].min()
        actual_val_end = dates[val_mask].max()

        # Hard purge: training target_date must end at least embargo_sessions
        # business days before actual_val_start.
        embargo_cutoff = np.busday_offset(
            actual_val_start.date(), -embargo_sessions, roll="backward"
        )
        embargo_ts = pd.Timestamp(embargo_cutoff)

        # Also enforce forecast-date gap >= horizon + embargo_sessions business days
        forecast_cutoff = np.busday_offset(
            actual_val_start.date(), -(horizon + embargo_sessions), roll="backward"
        )
        forecast_ts = pd.Timestamp(forecast_cutoff)

        train_mask = (
            (dates <= forecast_ts)
            & (target_dates <= embargo_ts)
            & (~val_mask)
        )
        if not train_mask.any():
            continue

        train_end = dates[train_mask].max()
        train_max_target = target_dates[train_mask].max()
        gap_bdays = int(np.busday_count(train_end.date(), actual_val_start.date()))

        if gap_bdays < horizon + embargo_sessions:
            raise AssertionError(
                f"Fold {i} purge gap violated: {gap_bdays} < {horizon + embargo_sessions}"
            )
        if train_max_target >= actual_val_start:
            raise AssertionError(
                f"Fold {i} target leak: train_max_target={train_max_target} >= val_start={actual_val_start}"
            )
        _ = min_gap_calendar_days  # kept for documentation clarity

        splits.append(
            FoldSplit(
                fold=i,
                train_idx=np.flatnonzero(train_mask.to_numpy()),
                val_idx=np.flatnonzero(val_mask.to_numpy()),
                train_end_date=train_end,
                train_max_target_date=train_max_target,
                val_start_date=actual_val_start,
                val_end_date=actual_val_end,
                min_gap_sessions_actual=gap_bdays,
            )
        )
    if not splits:
        raise ValueError("No valid walk-forward splits constructed.")
    return splits


def _fit_preprocess(
    X_train: np.ndarray,
    X_val: np.ndarray,
    scale: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Fold-internal winsorize (1%/99%), median impute, optional robust scale."""
    X_tr = X_train.astype("float64", copy=True)
    X_va = X_val.astype("float64", copy=True)

    # Replace inf with nan
    X_tr[~np.isfinite(X_tr)] = np.nan
    X_va[~np.isfinite(X_va)] = np.nan

    n_cols = X_tr.shape[1]
    medians = np.zeros(n_cols, dtype="float64")
    lows = np.full(n_cols, -np.inf, dtype="float64")
    highs = np.full(n_cols, np.inf, dtype="float64")

    for j in range(n_cols):
        col = X_tr[:, j]
        valid = np.isfinite(col)
        if valid.any():
            vals = col[valid]
            lo, hi = np.quantile(vals, [0.01, 0.99])
            lows[j] = lo
            highs[j] = hi
            medians[j] = float(np.median(vals))
        else:
            medians[j] = 0.0

    X_tr = np.clip(X_tr, lows, highs)
    X_va = np.clip(X_va, lows, highs)

    for j in range(n_cols):
        tr_nan = ~np.isfinite(X_tr[:, j])
        if tr_nan.any():
            X_tr[tr_nan, j] = medians[j]
        va_nan = ~np.isfinite(X_va[:, j])
        if va_nan.any():
            X_va[va_nan, j] = medians[j]

    if scale:
        scaler = RobustScaler()
        X_tr = np.clip(scaler.fit_transform(X_tr), -10.0, 10.0)
        X_va = np.clip(scaler.transform(X_va), -10.0, 10.0)

    return X_tr, X_va


def _build_model(model_name: str, seed: int) -> Any:
    if model_name == "xgb":
        return XGBRegressor(
            n_estimators=48,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=seed,
            n_jobs=4,
            verbosity=0,
        )
    if model_name == "lgb":
        return LGBMRegressor(
            n_estimators=48,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=seed,
            n_jobs=4,
            verbose=-1,
        )
    if model_name == "rf":
        return RandomForestRegressor(
            n_estimators=48,
            max_depth=4,
            min_samples_leaf=20,
            max_features="sqrt",
            random_state=seed,
            n_jobs=4,
        )
    if model_name == "ridge":
        return Ridge(alpha=100.0)
    raise ValueError(f"Unknown model {model_name!r}")


def daily_rank_ic_series(oof: pd.DataFrame, pred_col: str, target_col: str = "y_raw") -> pd.Series:
    """Compute Spearman Rank IC per forecast date; constant predictions get 0.0."""
    ics: dict[pd.Timestamp, float] = {}
    for dt, grp in oof.groupby("date", sort=True):
        p = grp[pred_col].to_numpy(dtype="float64")
        y = grp[target_col].to_numpy(dtype="float64")
        ok = np.isfinite(p) & np.isfinite(y)
        p, y = p[ok], y[ok]
        if len(p) < 10 or np.nanstd(p) == 0.0 or np.nanstd(y) == 0.0:
            ics[pd.Timestamp(dt)] = 0.0
            continue
        rho = spearmanr(p, y).statistic
        ics[pd.Timestamp(dt)] = float(rho) if np.isfinite(rho) else 0.0
    return pd.Series(ics).sort_index()


def compute_date_demeaned_r2(oof: pd.DataFrame, pred_col: str, target_col: str = "y_raw") -> float:
    y = oof[target_col] - oof.groupby("date")[target_col].transform("mean")
    p = oof[pred_col] - oof.groupby("date")[pred_col].transform("mean")
    denom = float(np.sum(y.to_numpy() ** 2))
    if denom <= 0.0:
        return 0.0
    return float(1.0 - np.sum((y.to_numpy() - p.to_numpy()) ** 2) / denom)


def compute_decile_ls_portfolio(
    oof: pd.DataFrame,
    pred_col: str = "y_pred",
    target_col: str = "y_raw",
    cost_bps: float = 20.0,
    horizon: int = 63,
) -> dict[str, float]:
    """Simple equal-weight top/bottom decile L/S cohort simulation.

    Each forecast date deploys 1/K capital (K = overlapping tranches = horizon/21)
    into +50% top decile / -50% bottom decile using raw total log-returns converted
    to simple returns. Charges ``cost_bps`` on gross traded notional per entry+exit.
    """
    tranche_rets: list[float] = []
    tos: list[float] = []
    prev_w: dict[object, float] = {}
    for _dt, grp in oof.groupby("date", sort=True):
        p = grp[pred_col].to_numpy(dtype="float64")
        y_simple = np.expm1(grp[target_col].to_numpy(dtype="float64"))
        if len(p) < 20 or np.nanstd(p) == 0.0:
            tranche_rets.append(0.0)
            continue
        q_lo = np.quantile(p, 0.10)
        q_hi = np.quantile(p, 0.90)
        long_mask = p >= q_hi
        short_mask = p <= q_lo
        if not long_mask.any() or not short_mask.any():
            tranche_rets.append(0.0)
            continue
        ids = grp["cik"].to_numpy() if "cik" in grp.columns else grp.index.to_numpy()
        curr_w: dict[object, float] = {}
        w_long = 0.5 / float(long_mask.sum())
        w_short = -0.5 / float(short_mask.sum())
        for cid in ids[long_mask]:
            curr_w[cid] = curr_w.get(cid, 0.0) + w_long
        for cid in ids[short_mask]:
            curr_w[cid] = curr_w.get(cid, 0.0) + w_short
        if not prev_w:
            tv = 1.0
        else:
            keys = set(prev_w) | set(curr_w)
            tv = 0.5 * sum(abs(curr_w.get(k, 0.0) - prev_w.get(k, 0.0)) for k in keys)
        prev_w = curr_w
        tos.append(tv)
        gross_ret = 0.5 * float(np.mean(y_simple[long_mask])) - 0.5 * float(np.mean(y_simple[short_mask]))
        # Real one-way turnover cost: 2.0 * tv * cost_bps (entry+exit on traded notional)
        net_ret = gross_ret - (2.0 * tv * cost_bps / 10000.0)
        tranche_rets.append(net_ret)

    if not tranche_rets:
        return {"ls_net_ret_pct": 0.0, "ls_sharpe": 0.0, "ls_max_dd_pct": 0.0, "ls_avg_to_pct": 0.0}

    arr = np.asarray(tranche_rets, dtype="float64")
    periods_per_year = 252.0 / float(horizon)
    k_tranches = max(1.0, float(horizon) / 21.0)
    # Approximate periodic portfolio return averaging overlapping tranches
    nav = np.cumprod(1.0 + arr / k_tranches)
    total_ret = float(nav[-1] - 1.0)
    peak = np.maximum.accumulate(np.concatenate([[1.0], nav]))[1:]
    dd = (nav / peak) - 1.0
    max_dd = float(np.min(dd))
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    sharpe = float((np.mean(arr) / std) * np.sqrt(periods_per_year)) if std > 0.0 else 0.0
    avg_to_pct = float(np.mean(tos[1:])) * 100.0 if len(tos) > 1 else (float(tos[0]) * 100.0 if tos else 0.0)
    return {
        "ls_net_ret_pct": total_ret * 100.0,
        "ls_sharpe": sharpe,
        "ls_max_dd_pct": max_dd * 100.0,
        "ls_avg_to_pct": avg_to_pct,
    }


def _baseline_scores(oof: pd.DataFrame, df_full: pd.DataFrame) -> dict[str, float]:
    """Compute simple valuation and momentum baseline Rank ICs on identical OOF keys."""
    keys = oof[["date", "cik", "y_raw"]].merge(
        df_full[["date", "cik", "ep", "bp", "sp", "fcfp", "tech_ret_63d"]],
        on=["date", "cik"],
        how="left",
    )
    # Equal-weight valuation z-score
    val_parts = []
    for col in ("ep", "bp", "sp", "fcfp"):
        g = keys.groupby("date")[col]
        z = ((keys[col] - g.transform("mean")) / g.transform("std").replace(0.0, np.nan)).fillna(0.0)
        val_parts.append(z)
    keys["baseline_val"] = sum(val_parts) / 4.0
    keys["baseline_mom"] = keys["tech_ret_63d"].fillna(0.0)

    val_ic = float(daily_rank_ic_series(keys, "baseline_val").mean())
    mom_ic = float(daily_rank_ic_series(keys, "baseline_mom").mean())
    return {
        "baseline_val_rank_ic": val_ic,
        "baseline_mom_rank_ic": mom_ic,
    }


def run_placebo_leakage_check(
    df: pd.DataFrame,
    splits: list[FoldSplit],
    feature_cols: list[str],
    seed: int = 999,
) -> dict[str, Any]:
    """Shuffle labels within each training date and ensure Ridge Rank IC ~ 0."""
    rng = np.random.default_rng(seed)
    X_all = df[feature_cols].to_numpy(dtype="float64")
    y_all = df["lab_target_raw"].to_numpy(dtype="float64")
    dates = df["date"].to_numpy()

    rows = []
    for sp in splits:
        y_tr = y_all[sp.train_idx].copy()
        d_tr = dates[sp.train_idx]
        for dt in np.unique(d_tr):
            idx = np.flatnonzero(d_tr == dt)
            y_tr[idx] = rng.permutation(y_tr[idx])

        X_tr, X_va = _fit_preprocess(X_all[sp.train_idx], X_all[sp.val_idx], scale=True)
        model = Ridge(alpha=100.0)
        model.fit(X_tr, y_tr)
        preds = model.predict(X_va)
        rows.append(
            pd.DataFrame(
                {
                    "date": df["date"].iloc[sp.val_idx].to_numpy(),
                    "y_raw": y_all[sp.val_idx],
                    "y_pred": preds,
                }
            )
        )
    placebo_oof = pd.concat(rows, ignore_index=True)
    ic = float(daily_rank_ic_series(placebo_oof, "y_pred").mean())
    passed = abs(ic) < 0.03
    return {
        "placebo_mean_rank_ic": ic,
        "placebo_passed": bool(passed),
        "threshold": 0.03,
    }


def _next_trial_number() -> int:
    if not TRIALS_PATH.exists():
        return 1
    with TRIALS_PATH.open("r", encoding="utf-8") as fh:
        return sum(1 for line in fh if line.strip()) + 1


def _append_trial(record: dict[str, Any]) -> None:
    LAB_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    with TRIALS_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")


def run_experiment(
    exp: LabExperiment,
    df: pd.DataFrame | None = None,
    log_trial: bool = True,
    save_oof: bool = True,
    run_placebo: bool = True,
) -> dict[str, Any]:
    """Execute one isolated walk-forward experiment and return its scorecard."""
    exp.validate()
    if df is None:
        df = load_lab_dataset(horizon=exp.horizon, max_date=exp.max_date)

    feature_cols = select_feature_columns(exp.blocks)
    splits = make_purged_splits(
        df,
        horizon=exp.horizon,
        embargo_sessions=exp.embargo_sessions,
        val_windows=exp.val_windows,
    )

    X_all = df[feature_cols].to_numpy(dtype="float64")
    y_raw_all = df["lab_target_raw"].to_numpy(dtype="float64")
    if exp.target_mode == "date_centered":
        y_train_all = (
            df["lab_target_raw"]
            - df.groupby("date")["lab_target_raw"].transform("mean")
        ).to_numpy(dtype="float64")
    else:
        y_train_all = y_raw_all

    scale_linear = exp.model == "ridge"
    seeds = (exp.seeds[0],) if exp.model == "ridge" else exp.seeds

    oof_parts: list[pd.DataFrame] = []
    for sp in splits:
        X_tr, X_va = _fit_preprocess(X_all[sp.train_idx], X_all[sp.val_idx], scale=scale_linear)
        y_tr = y_train_all[sp.train_idx]

        fold_preds = np.zeros(len(sp.val_idx), dtype="float64")
        for s in seeds:
            model = _build_model(exp.model, s)
            model.fit(X_tr, y_tr)
            fold_preds += model.predict(X_va)
        fold_preds /= float(len(seeds))

        part = df.iloc[sp.val_idx][["date", "cik", "ticker", "lab_target_date"]].copy()
        part["fold"] = sp.fold
        part["y_raw"] = y_raw_all[sp.val_idx]
        part["y_pred"] = fold_preds
        oof_parts.append(part)

    oof = pd.concat(oof_parts, ignore_index=True)

    ic_series = daily_rank_ic_series(oof, "y_pred")
    mean_ic = float(ic_series.mean())
    std_ic = float(ic_series.std(ddof=1)) if len(ic_series) > 1 else 0.0
    icir = float(mean_ic / std_ic) if std_ic > 0.0 else 0.0

    defined_days = int(
        sum(
            grp["y_pred"].nunique() > 1
            for _dt, grp in oof.groupby("date")
        )
    )

    err = oof["y_raw"].to_numpy() - oof["y_pred"].to_numpy()
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    r2_dm = compute_date_demeaned_r2(oof, "y_pred")

    dir_acc = float(np.mean(np.sign(oof["y_pred"]) == np.sign(oof["y_raw"])))
    always_up_acc = float(np.mean(oof["y_raw"] > 0.0))

    ls = compute_decile_ls_portfolio(oof, horizon=exp.horizon)
    baselines = _baseline_scores(oof, df)

    fold_ics = {
        f"fold{sp.fold}_rank_ic": float(
            daily_rank_ic_series(oof[oof["fold"] == sp.fold], "y_pred").mean()
        )
        for sp in splits
    }

    placebo = (
        run_placebo_leakage_check(df, splits, feature_cols)
        if run_placebo
        else {"placebo_mean_rank_ic": None, "placebo_passed": None}
    )

    trial_num = _next_trial_number() if log_trial else None
    record: dict[str, Any] = {
        "trial": trial_num,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config_hash": exp.config_hash(),
        "name": exp.name,
        "blocks": list(exp.blocks),
        "n_features": len(feature_cols),
        "horizon": exp.horizon,
        "target_mode": exp.target_mode,
        "model": exp.model,
        "seeds": list(seeds),
        "max_date": exp.max_date,
        "rows": int(len(oof)),
        "dates": int(oof["date"].nunique()),
        "defined_rank_dates": defined_days,
        "last_forecast": str(oof["date"].max().date()),
        "last_target": str(oof["lab_target_date"].max().date()),
        "mean_rank_ic": mean_ic,
        "icir": icir,
        "date_demeaned_r2": r2_dm,
        "rmse": rmse,
        "mae": mae,
        "dir_acc": dir_acc,
        "always_up_acc": always_up_acc,
        **ls,
        **baselines,
        **fold_ics,
        **placebo,
        "notes": exp.notes,
    }

    if save_oof:
        oof_dir = LAB_ARTIFACTS / "oof"
        oof_dir.mkdir(parents=True, exist_ok=True)
        oof_path = oof_dir / f"{exp.name}_{exp.config_hash()}.parquet"
        oof.to_parquet(oof_path, index=False)
        record["oof_path"] = str(oof_path)

    if log_trial:
        _append_trial(record)

    return record


def load_leaderboard() -> pd.DataFrame:
    """Load all logged lab experiments sorted by mean_rank_ic descending."""
    if not TRIALS_PATH.exists():
        return pd.DataFrame()
    records = []
    with TRIALS_PATH.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records)
    return df.sort_values("mean_rank_ic", ascending=False).reset_index(drop=True)
