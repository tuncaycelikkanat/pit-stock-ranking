"""Post-freeze exploratory evaluation: B3 + Ex99_ortho (News) & Long-Only Top 20%.

Does NOT alter any frozen `research-freeze-2027-v1` artifacts or configs.
Results are strictly exploratory (subject to multiple-testing caveats) and are
saved separately to `artifacts/lab/exploratory_b3_news_longonly.json`.

Usage:
  # Full reproduction from scratch (~10–15 min on CPU for 5-seed GRU):
  python -m src.lab.exploratory_b3_news_and_longonly

  # Instant re-evaluation from a cached 102-date OOF parquet:
  python -m src.lab.exploratory_b3_news_and_longonly --oof-cache path/to/b3_news_oof.parquet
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
import torch

from src.audit.audit_1_b1_parity import _build_b1
from src.audit.canonical_eval_all7 import SEEDS, _build_ex99_xnys_oof, _daily_nw_ff5m
from src.audit.canonical_pnl import run_canonical_daily_pnl
from src.lab.alpha_v3 import ALPHA_TECH_COLS, _build_tree
from src.lab.channel_a_full_study import PRICES_PATH
from src.lab.daily_seq import _fit_ctx_scale, _train_predict as _train_predict_daily_seq
from src.lab.deney1_macro_placebo import _daily_ic
from src.lab.features import load_lab_dataset, select_feature_columns
from src.lab.ff_alpha_check import FF5_URL, MOM_URL, _download_and_parse_ff
from src.lab.k1_k4_hybrid import _make_splits
from src.lab.runner import _fit_preprocess
from src.lab.throne_challengers_v1 import _compute_price_challengers
from src.lab.verify_alpha_v3 import _add_causal_alpha_features_full, _build_daily_windows_full

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "artifacts" / "lab" / "exploratory_b3_news_longonly.json"
ARMS = ["B0", "B1", "B1_Ex99_ortho", "B2", "B3", "B3_News_15", "B3_News_20", "B3_News_25"]


def run_long_only_daily_pnl(
    signals_df: pd.DataFrame,
    sig_col: str,
    daily_simple_ret: pd.DataFrame,
    top_q: float = 0.20,
    cost_bps: float = 20.0,
    hold_sessions: int = 63,
    n_tranches: int = 3,
    equal_all: bool = False,
) -> dict[str, float]:
    """Overlapping-tranche daily mark-to-market Long-Only backtest with drifting weights."""
    rebal_dates = sorted(pd.Timestamp(d).normalize() for d in signals_df["date"].unique())
    cal = list(pd.to_datetime(daily_simple_ret.index).normalize())
    d2i = {d: i for i, d in enumerate(cal)}

    start_dt = rebal_dates[0]
    start_idx = d2i[start_dt] if start_dt in d2i else int(np.searchsorted(cal, start_dt))
    last_rebal_idx = d2i.get(rebal_dates[-1], len(cal) - 1)
    end_idx = min(len(cal) - 1, last_rebal_idx + hold_sessions)

    rebal_map = {pd.Timestamp(d).normalize(): grp for d, grp in signals_df.groupby("date")}
    scale = 1.0 / float(n_tranches)
    cost_rate = float(cost_bps) / 10000.0

    active: list[dict[str, Any]] = []
    agg_prev: dict[str, float] = {}
    net_out: list[float] = []
    total_traded = 0.0

    for idx in range(start_idx, end_idx + 1):
        dt = cal[idx]
        r_day = 0.0
        agg_after_drift: dict[str, float] = {}
        if active:
            ret_row = daily_simple_ret.iloc[idx]
            for tr in active:
                new_w: dict[str, float] = {}
                for c, w in tr["weights"].items():
                    rv = ret_row.get(c, 0.0)
                    rv = 0.0 if (rv is None or not np.isfinite(rv)) else float(rv)
                    r_day += scale * w * rv
                    w_d = w * (1.0 + rv)
                    new_w[c] = w_d
                    agg_after_drift[c] = agg_after_drift.get(c, 0.0) + scale * w_d
                tr["weights"] = new_w

        is_final_day = idx == end_idx
        active = [tr for tr in active if (not is_final_day) and (idx < tr["exit_idx"])]

        if (not is_final_day) and (dt in rebal_map):
            grp = rebal_map[dt].copy()
            if equal_all:
                picks = grp["cik"].astype(str).tolist()
            else:
                grp = grp.dropna(subset=[sig_col]).sort_values(sig_col, ascending=False)
                n_pick = max(1, int(round(len(grp) * top_q)))
                picks = grp["cik"].astype(str).iloc[:n_pick].tolist()
            w_each = 1.0 / float(len(picks))
            active.append({"exit_idx": idx + hold_sessions, "weights": {c: w_each for c in picks}})

        agg_target: dict[str, float] = {}
        for tr in active:
            for c, w in tr["weights"].items():
                agg_target[c] = agg_target.get(c, 0.0) + scale * w

        if idx == start_idx and not agg_prev:
            traded = float(sum(abs(v) for v in agg_target.values()))
        else:
            all_keys = set(agg_after_drift.keys()) | set(agg_target.keys())
            traded = float(sum(abs(agg_target.get(k, 0.0) - agg_after_drift.get(k, 0.0)) for k in all_keys))
        agg_prev = agg_target

        total_traded += traded
        net_out.append(r_day - traded * cost_rate)

    arr = np.asarray(net_out, dtype="float64")
    n_days = len(arr)
    cum = float(np.prod(1.0 + arr) - 1.0)
    cagr = float((1.0 + cum) ** (252.0 / n_days) - 1.0)
    vol = float(np.std(arr, ddof=1) * np.sqrt(252.0))
    sharpe = float((np.mean(arr) / (np.std(arr, ddof=1) + 1e-12)) * np.sqrt(252.0))
    eq = np.cumprod(1.0 + arr)
    mdd = float(np.min(eq / np.maximum.accumulate(eq) - 1.0))
    to_ann = float(total_traded * (252.0 / n_days) * 100.0)
    return {
        "n_days": n_days,
        "cum_pct": round(cum * 100.0, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "vol_pct": round(vol * 100.0, 2),
        "sharpe": round(sharpe, 4),
        "mdd_pct": round(mdd * 100.0, 2),
        "to_pct": round(to_ann, 1),
    }


def _build_oof_from_scratch(piv: pd.DataFrame) -> pd.DataFrame:
    torch.set_num_threads(8)
    print("Building XNYS-aligned Ex99 OOS predictions...", flush=True)
    ex_oof = _build_ex99_xnys_oof(piv)
    ex_s = ex_oof[["ev_date", "cik", "pred", "pred_ortho_causal"]].copy()
    ex_s["date"] = pd.to_datetime([np.busday_offset(d.date(), 2, roll="forward") for d in ex_s["ev_date"]]).as_unit("ns")

    base = load_lab_dataset(horizon=63, max_date=None)
    df = _add_causal_alpha_features_full(base)
    df["y_raw"] = df["lab_target_raw"].to_numpy(dtype="float64")
    df["y_date_rank"] = df.groupby("date")["y_raw"].rank(pct=True, method="average") - 0.5

    print("Running LGB + GRU (5 seeds) on canonical 102 splits...", flush=True)
    splits = _make_splits(df)
    cols_tma = select_feature_columns(("technical", "macro")) + ALPHA_TECH_COLS
    ctx_cols = select_feature_columns(("fundamental", "macro"))
    X_tma = df[cols_tma].to_numpy(dtype="float64")
    X_ctx = df[ctx_cols].to_numpy(dtype="float64")
    X_seq = _build_daily_windows_full(df, seq_len=60)
    y_rank_all = df["y_date_rank"].to_numpy(dtype="float64")

    ml_parts = []
    for p_name, tr_idx, va_idx in splits:
        print(f"  split {p_name}...", flush=True)
        y_tr = y_rank_all[tr_idx]
        Xt_tr, Xt_va = _fit_preprocess(X_tma[tr_idx], X_tma[va_idx], scale=False)
        p_lgb = np.zeros(len(va_idx), dtype="float64")
        for s in SEEDS:
            m = _build_tree("lgb", s)
            m.fit(Xt_tr, y_tr)
            p_lgb += m.predict(Xt_va)
        p_lgb /= float(len(SEEDS))

        c_tr, c_va = _fit_ctx_scale(X_ctx[tr_idx], X_ctx[va_idx])
        p_gru = np.zeros(len(va_idx), dtype="float64")
        for s in SEEDS:
            p_gru += _train_predict_daily_seq("gru", X_seq[tr_idx], X_seq[va_idx], y_tr, c_tr, c_va, seed=s)
        p_gru /= float(len(SEEDS))

        sub = df.iloc[va_idx][
            [
                "date", "cik", "sic_2digit", "alpha_beta_63d", "tech_vol_63d",
                "y_raw", "gross_profitability", "roa", "fcf_margin", "accruals_gap", "net_debt_to_assets",
            ]
        ].copy()
        sub["p_lgb"] = p_lgb
        sub["p_gru"] = p_gru
        ml_parts.append(sub)

    df_102 = pd.concat(ml_parts, ignore_index=True)
    price_ch = _compute_price_challengers(set(df_102["date"].unique()))
    out = _build_b1(df_102, price_ch)
    out["date"] = out["date"].dt.as_unit("ns")
    out = pd.merge_asof(
        out.sort_values("date"),
        ex_s[["date", "cik", "pred", "pred_ortho_causal"]].sort_values("date"),
        on="date", by="cik", direction="backward", tolerance=pd.Timedelta(days=95),
    )

    def qr(col: str) -> pd.Series:
        return (2.0 * out.groupby("date")[col].rank(pct=True, method="average") - 1.0).fillna(0.0)

    out["B0"] = qr("sig_mom_12_1")
    out["Ex99_ortho"] = qr("pred_ortho_causal")
    out["B1_Ex99_ortho"] = 0.75 * out["B1"] + 0.25 * out["Ex99_ortho"]
    out["B2"] = 0.50 * out["B1"] + 0.50 * qr("p_lgb")
    out["B3"] = 0.50 * out["B1"] + 0.25 * qr("p_lgb") + 0.25 * qr("p_gru")
    out["B3_News_15"] = 0.85 * out["B3"] + 0.15 * out["Ex99_ortho"]
    out["B3_News_20"] = 0.80 * out["B3"] + 0.20 * out["Ex99_ortho"]
    out["B3_News_25"] = 0.75 * out["B3"] + 0.25 * out["Ex99_ortho"]
    return out


def _attach_neutralization_cols(out: pd.DataFrame) -> pd.DataFrame:
    need = {"sic_2digit", "alpha_beta_63d", "tech_vol_63d"}
    if need.issubset(out.columns):
        return out
    base = load_lab_dataset(horizon=63, max_date=None)
    meta = _add_causal_alpha_features_full(base)[["date", "cik", "sic_2digit", "alpha_beta_63d", "tech_vol_63d"]].copy()
    meta["date"] = pd.to_datetime(meta["date"]).dt.normalize()
    meta["cik"] = meta["cik"].astype(str)
    out = out.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.normalize()
    out["cik"] = out["cik"].astype(str)
    return out.merge(meta, on=["date", "cik"], how="left")


def main() -> None:
    parser = argparse.ArgumentParser(description="Post-freeze exploratory B3+News & Long-Only Top 20% evaluation.")
    parser.add_argument("--oof-cache", type=Path, default=None, help="Optional cached 102-date OOF parquet path.")
    args = parser.parse_args()

    t0 = time.monotonic()
    px = pd.read_parquet(PRICES_PATH, columns=["date", "cik", "adj_close"])
    px["date"] = pd.to_datetime(px["date"]).dt.normalize()
    px["cik"] = px["cik"].astype(str)
    piv = px.pivot(index="date", columns="cik", values="adj_close").sort_index()
    daily_simple = piv.pct_change(fill_method=None)

    ff5 = _download_and_parse_ff(FF5_URL, "ff5_daily.zip", ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"])
    mom = _download_and_parse_ff(MOM_URL, "mom_daily.zip", ["Mom"])
    ff_idx = ff5.merge(mom, on="date", how="inner").set_index("date").sort_index()

    if args.oof_cache is not None and args.oof_cache.is_file():
        print(f"Loading cached OOF predictions from {args.oof_cache}...", flush=True)
        out = pd.read_parquet(args.oof_cache)
        out = _attach_neutralization_cols(out)
        source = f"cache:{args.oof_cache.name}"
    else:
        out = _build_oof_from_scratch(piv)
        source = "trained_from_scratch"

    n_dates = int(out["date"].nunique())
    mn_results: dict[str, dict[str, float]] = {}
    print(f"\n=== MARKET-NEUTRAL LONG/SHORT ({n_dates} dates, 2017–2025, netted) ===")
    print(f"{'Model':<14} | {'RawIC':>7} | {'NeutIC':>7} | {'Net20%':>7} | {'Net50%':>7} | {'CAGR%':>6} | {'Sh':>5} | {'MDD%':>7} | {'TO%/y':>5} | {'FF5+M α (t21)':>15}")
    print("-" * 107)
    for col in ARMS:
        ric = float(_daily_ic(out, col, neutral=False).mean())
        nic = float(_daily_ic(out, col, neutral=True).mean())
        r20 = run_canonical_daily_pnl(out, col, daily_simple, cost_bps=20.0, netted=True)
        r50 = run_canonical_daily_pnl(out, col, daily_simple, cost_bps=50.0, netted=True)
        ff21 = _daily_nw_ff5m(r20.daily_net, ff_idx, lags=21)
        s = r20.summary
        mn_results[col] = {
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
            f"{col:<14} | {ric:>+7.4f} | {nic:>+7.4f} | {s['cum_net_pct']:>+6.2f}% | "
            f"{r50.summary['cum_net_pct']:>+6.2f}% | {s['cagr_net_pct']:>+5.2f}% | "
            f"{s['daily_ann_sharpe_net']:>+5.2f} | {s['max_dd_net_pct']:>+6.2f}% | "
            f"{s['ann_oneway_turnover_pct']:>5.1f} | {ff21['alpha_ann_pct']:>+5.2f}% ({ff21['nw_t']:>+5.2f})"
        )

    lo_results: dict[str, dict[str, float]] = {}
    print(f"\n=== LONG-ONLY TOP 20% ({n_dates} dates, 2017–2025, netted 20 bps) ===")
    print(f"{'Strategy':<24} | {'Cum%':>8} | {'CAGR%':>6} | {'Vol%':>5} | {'Sh':>5} | {'MDD%':>7} | {'TO%/y':>6}")
    print("-" * 78)
    ew = run_long_only_daily_pnl(out, "B0", daily_simple, top_q=1.0, cost_bps=20.0, equal_all=True)
    lo_results["equal_weight_291"] = ew
    print(
        f"{'Equal-Weight All 291':<24} | {ew['cum_pct']:>+7.1f}% | {ew['cagr_pct']:>+5.2f}% | "
        f"{ew['vol_pct']:>4.1f}% | {ew['sharpe']:>+5.2f} | {ew['mdd_pct']:>+6.1f}% | {ew['to_pct']:>5.1f}%"
    )
    for col in ARMS:
        r = run_long_only_daily_pnl(out, col, daily_simple, top_q=0.20, cost_bps=20.0, equal_all=False)
        lo_results[col] = r
        print(
            f"{col + ' Top 20%':<24} | {r['cum_pct']:>+7.1f}% | {r['cagr_pct']:>+5.2f}% | "
            f"{r['vol_pct']:>4.1f}% | {r['sharpe']:>+5.2f} | {r['mdd_pct']:>+6.1f}% | {r['to_pct']:>5.1f}%"
        )

    payload = {
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "status": "EXPLORATORY_POST_FREEZE",
        "frozen_baseline_untouched": "research-freeze-2027-v1",
        "oof_source": source,
        "n_dates": n_dates,
        "market_neutral_ls": mn_results,
        "long_only_top20": lo_results,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved: {OUT_PATH} (elapsed={time.monotonic() - t0:.1f}s)")


if __name__ == "__main__":
    main()
