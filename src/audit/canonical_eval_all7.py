"""Canonical Remediation Evaluation of ALL 7 Existing Candidates (no weight/param changes).

Uses:
  - src/audit/canonical_pnl.run_canonical_daily_pnl (daily MTM, drifting weights,
    0/10/20/50 bps cost sensitivity, BOTH netted=True canonical AND netted=False upper bound)
  - src/audit/sec_calendar.align_sec_effective_session (real XNYS early-close half-days)
  - Official Ken French DAILY FF5 + UMD regression on the daily realized net P&L series
    with Newey-West HAC t-stats (lag=5 and lag=21 sessions)

Evaluates:
  - Canonical 102 dates (2017-2025, matching _make_splits): B0, B1, B2, B3, Ex99_raw, Ex99_ortho, B1_Ex99_ortho
  - Full 105 dates (date >= 2017-01-01): B0, B1, Ex99_raw, Ex99_ortho, B1_Ex99_ortho
    (B2 and B3 require _make_splits OOF predictions and are strictly defined on 102 dates.)

Outputs artifacts/audit/canonical_eval_all7.json.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

from src.audit.audit_1_b1_parity import _build_b1
from src.audit.canonical_pnl import run_canonical_daily_pnl
from src.audit.sec_calendar import align_sec_effective_session
from src.lab.alpha_v3 import ALPHA_TECH_COLS, _build_tree
from src.lab.channel_a_full_study import EMBARGO_BDAYS, FULL_TEXT_PATH, PANEL_PATH, PRICES_PATH
from src.lab.daily_seq import _fit_ctx_scale, _train_predict as _train_predict_daily_seq
from src.lab.deney1_macro_placebo import _daily_ic
from src.lab.ff_alpha_check import FF5_URL, MOM_URL, _download_and_parse_ff
from src.lab.features import load_lab_dataset, select_feature_columns
from src.lab.k1_k4_hybrid import _make_splits
from src.lab.runner import _fit_preprocess
from src.lab.throne_challengers_v1 import _compute_price_challengers
from src.lab.verify_alpha_v3 import _add_causal_alpha_features_full, _build_daily_windows_full

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "artifacts" / "audit" / "canonical_eval_all7.json"
SEEDS = [42, 43, 44, 45, 46]
COSTS = (0.0, 10.0, 20.0, 50.0)


def _daily_nw_ff5m(daily_ret: pd.Series, ff_idx: pd.DataFrame, lags: int) -> dict[str, float]:
    """OLS with Newey-West HAC covariance on daily net P&L vs daily FF5 + UMD."""
    cols = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]
    common = daily_ret.index.intersection(ff_idx.index)
    if len(common) < 60:
        return {"alpha_ann_pct": 0.0, "nw_t": 0.0, "r2": 0.0, "beta_mkt": 0.0, "n_days": int(len(common))}
    y = daily_ret.loc[common].to_numpy(dtype="float64")
    X = np.hstack([np.ones((len(common), 1)), ff_idx.loc[common, cols].to_numpy(dtype="float64")])
    xtx_inv = np.linalg.inv(X.T @ X)
    b = xtx_inv @ (X.T @ y)
    e = y - X @ b
    n, k = X.shape
    # Newey-West HAC meat matrix
    S = np.zeros((k, k), dtype="float64")
    for t in range(n):
        xt = X[t : t + 1]
        S += (e[t] ** 2) * (xt.T @ xt)
    for lag in range(1, lags + 1):
        w = 1.0 - lag / float(lags + 1)
        Gl = np.zeros((k, k), dtype="float64")
        for t in range(lag, n):
            Gl += e[t] * e[t - lag] * (X[t : t + 1].T @ X[t - lag : t - lag + 1])
        S += w * (Gl + Gl.T)
    cov = xtx_inv @ S @ xtx_inv
    se0 = float(np.sqrt(max(cov[0, 0], 1e-24)))
    ss_res = float(np.sum(e ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return {
        "n_days": int(n),
        "alpha_ann_pct": float(b[0] * 252.0 * 100.0),
        "nw_t": float(b[0] / se0),
        "r2": float(r2),
        "beta_mkt": float(b[1]),
    }


def _build_ex99_xnys_oof(piv: pd.DataFrame) -> pd.DataFrame:
    """Build strictly causal Ex99_raw and Ex99_ortho OOS predictions using real XNYS closes."""
    txt = pd.read_parquet(FULL_TEXT_PATH)
    txt = txt[txt["status"] == "ok"].copy()
    panel_meta = pd.read_parquet(PANEL_PATH, columns=["cik"]).drop_duplicates("cik")
    panel_meta["cik"] = panel_meta["cik"].astype(str)
    cik10_to_cik = {str(c).zfill(10): str(c) for c in panel_meta["cik"].unique()}
    txt["cik"] = txt["cik10"].map(cik10_to_cik)
    txt = txt[txt["cik"].notna()].copy()

    daily_lr = np.log(piv.where(piv > 0)).diff().clip(-0.35, 0.35)
    abn_lr = daily_lr.sub(daily_lr.mean(axis=1), axis=0)
    cal = list(abn_lr.index)
    d2i = {d: i for i, d in enumerate(cal)}

    rows = []
    for r in txt.itertuples(index=False):
        eff = align_sec_effective_session(str(r.acceptance_datetime))
        if eff is None or eff not in d2i or r.cik not in abn_lr.columns:
            continue
        idx = d2i[eff]
        col_arr = abn_lr[r.cik].to_numpy(dtype="float64")
        if idx < 1 or idx + 1 >= len(col_arr):
            continue
        s = col_arr[idx - 1 : idx + 2]
        car_m1_p1 = float(np.nansum(s)) if np.isfinite(s).sum() >= 2 else np.nan
        rows.append({"cik": r.cik, "ev_date": eff, "year": int(eff.year), "car_m1_p1": car_m1_p1, "text": str(r.text)})

    ev = pd.DataFrame(rows).sort_values("ev_date").reset_index(drop=True)
    test_years = sorted(int(y) for y in ev["year"].unique() if y >= 2015)

    oof_parts = []
    for yr in test_years:
        test_start = pd.Timestamp(f"{yr}-01-01")
        tr_cutoff = pd.Timestamp(np.busday_offset(test_start.date(), -EMBARGO_BDAYS, roll="backward"))
        tr = ev[(ev["ev_date"] <= tr_cutoff) & np.isfinite(ev["car_m1_p1"])]
        va = ev[ev["year"] == yr].copy()
        if len(tr) < 500 or len(va) < 50:
            continue
        vec = TfidfVectorizer(
            max_features=5000, ngram_range=(1, 1), min_df=5, max_df=0.85,
            sublinear_tf=True, stop_words="english", dtype=np.float32,
        )
        X_tr = vec.fit_transform(tr["text"])
        X_va = vec.transform(va["text"])
        y_tr = tr["car_m1_p1"].to_numpy(dtype="float64")
        reg = Ridge(alpha=15.0)
        reg.fit(X_tr, y_tr)
        p_tr = reg.predict(X_tr)
        p_va = reg.predict(X_va)
        yc = y_tr - np.mean(y_tr)
        slope = float(np.dot(yc, p_tr - np.mean(p_tr)) / (np.dot(yc, yc) + 1e-12))
        intercept = float(np.mean(p_tr) - slope * np.mean(y_tr))
        va_out = va[["cik", "ev_date", "year", "car_m1_p1"]].copy()
        va_out["pred"] = p_va
        va_out["pred_ortho_causal"] = np.where(
            np.isfinite(va_out["car_m1_p1"].to_numpy(dtype="float64")),
            p_va - (intercept + slope * va_out["car_m1_p1"].to_numpy(dtype="float64")),
            p_va,
        )
        oof_parts.append(va_out)
    return pd.concat(oof_parts, ignore_index=True)


def _eval_set(
    df_set: pd.DataFrame,
    arms: list[str],
    daily_simple: pd.DataFrame,
    ff_idx: pd.DataFrame,
    label: str,
) -> dict[str, Any]:
    print(f"\n=== CANONICAL DAILY P&L [{label}] ({df_set['date'].nunique()} rebalances, NETTED 20 bps default) ===")
    print(f"{'Arm':14s} | {'RawIC':>6s} | {'NeutIC':>6s} | {'Gross%':>7s} | {'Net20%':>7s} | {'CAGR%':>6s} | {'Sh':>5s} | {'MDD%':>7s} | {'TO%/y':>6s} | {'FF5+M α (t5/t21)':>20s}")
    print("-" * 116)
    out: dict[str, Any] = {}
    for col in arms:
        ric = float(_daily_ic(df_set, col, neutral=False).mean())
        nic = float(_daily_ic(df_set, col, neutral=True).mean())
        net_by_bps = {}
        for bps in COSTS:
            r_net = run_canonical_daily_pnl(df_set, col, daily_simple, cost_bps=bps, netted=True)
            net_by_bps[f"{int(bps)}bps"] = r_net.summary
            if bps == 20.0:
                r20_net = r_net
        r20_unn = run_canonical_daily_pnl(df_set, col, daily_simple, cost_bps=20.0, netted=False)
        ff5 = _daily_nw_ff5m(r20_net.daily_net, ff_idx, lags=5)
        ff21 = _daily_nw_ff5m(r20_net.daily_net, ff_idx, lags=21)
        s = r20_net.summary
        out[col] = {
            "raw_ic": ric,
            "neutral_ic": nic,
            "netted_by_bps": net_by_bps,
            "unnetted_20bps": r20_unn.summary,
            "ff5_mom_daily_nw_lag5": ff5,
            "ff5_mom_daily_nw_lag21": ff21,
        }
        print(
            f"{col:14s} | {ric:+6.4f} | {nic:+6.4f} | {s['cum_gross_pct']:+6.2f}% | {s['cum_net_pct']:+6.2f}% | "
            f"{s['cagr_net_pct']:+5.2f}% | {s['daily_ann_sharpe_net']:+5.2f} | {s['max_dd_net_pct']:+6.2f}% | "
            f"{s['ann_oneway_turnover_pct']:6.1f} | {ff5['alpha_ann_pct']:+5.2f}% ({ff5['nw_t']:+4.2f}/{ff21['nw_t']:+4.2f})"
        )
    return out


def main() -> None:
    t0 = time.monotonic()
    torch.set_num_threads(8)
    print("Loading datasets, prices, and Ken French DAILY FF5+UMD...", flush=True)
    px = pd.read_parquet(PRICES_PATH, columns=["date", "cik", "adj_close"])
    px["date"] = pd.to_datetime(px["date"]).dt.normalize()
    px["cik"] = px["cik"].astype(str)
    piv = px.pivot(index="date", columns="cik", values="adj_close").sort_index()
    daily_simple = piv.pct_change(fill_method=None)

    ff5 = _download_and_parse_ff(FF5_URL, "ff5_daily.zip", ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"])
    mom = _download_and_parse_ff(MOM_URL, "mom_daily.zip", ["Mom"])
    ff_idx = ff5.merge(mom, on="date", how="inner").set_index("date").sort_index()

    print("Building XNYS-aligned Ex99 OOS predictions...", flush=True)
    ex_oof = _build_ex99_xnys_oof(piv)
    ex_s = ex_oof[["ev_date", "cik", "pred", "pred_ortho_causal"]].copy()
    ex_s["date"] = pd.to_datetime([np.busday_offset(d.date(), 2, roll="forward") for d in ex_s["ev_date"]]).as_unit("ns")

    base = load_lab_dataset(horizon=63, max_date=None)
    df = _add_causal_alpha_features_full(base)
    df["y_raw"] = df["lab_target_raw"].to_numpy(dtype="float64")
    df["y_date_rank"] = df.groupby("date")["y_raw"].rank(pct=True, method="average") - 0.5

    # Run LGB + GRU on canonical 102 splits (exact b0_b3_ablation.py config!)
    print("Running LGB + GRU (5 seeds) on canonical 102 splits for B2/B3...", flush=True)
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

        sub = df.iloc[va_idx][["date", "cik", "sic_2digit", "alpha_beta_63d", "tech_vol_63d", "y_raw", "gross_profitability", "roa", "fcf_margin", "accruals_gap", "net_debt_to_assets"]].copy()
        sub["p_lgb"] = p_lgb
        sub["p_gru"] = p_gru
        ml_parts.append(sub)

    df_102 = pd.concat(ml_parts, ignore_index=True)
    df_105 = df[df["date"] >= "2017-01-01"][["date", "cik", "sic_2digit", "alpha_beta_63d", "tech_vol_63d", "y_raw", "gross_profitability", "roa", "fcf_margin", "accruals_gap", "net_debt_to_assets"]].copy()

    price_ch = _compute_price_challengers(set(df_105["date"].unique()))

    def _prep(d: pd.DataFrame, with_ml: bool) -> pd.DataFrame:
        out = _build_b1(d, price_ch)
        out["date"] = out["date"].dt.as_unit("ns")
        out = pd.merge_asof(
            out.sort_values("date"),
            ex_s[["date", "cik", "pred", "pred_ortho_causal"]].sort_values("date"),
            on="date", by="cik", direction="backward", tolerance=pd.Timedelta(days=95),
        )
        def qr(col: str) -> pd.Series:
            return (2.0 * out.groupby("date")[col].rank(pct=True, method="average") - 1.0).fillna(0.0)
        out["B0"] = qr("sig_mom_12_1")
        out["Ex99_raw"] = qr("pred")
        out["Ex99_ortho"] = qr("pred_ortho_causal")
        out["B1_Ex99_ortho"] = 0.75 * out["B1"] + 0.25 * out["Ex99_ortho"]
        if with_ml:
            out["B2"] = 0.5 * out["B1"] + 0.5 * qr("p_lgb")
            out["B3"] = 0.5 * out["B1"] + 0.25 * qr("p_lgb") + 0.25 * qr("p_gru")
        return out

    df_102 = _prep(df_102, with_ml=True)
    df_105 = _prep(df_105, with_ml=False)

    res_102 = _eval_set(df_102, ["B0", "B1", "B2", "B3", "Ex99_raw", "Ex99_ortho", "B1_Ex99_ortho"], daily_simple, ff_idx, "102 CANONICAL DATES")
    res_105 = _eval_set(df_105, ["B0", "B1", "Ex99_raw", "Ex99_ortho", "B1_Ex99_ortho"], daily_simple, ff_idx, "105 FULL DATES (B2/B3 excluded: no OOF on Q4-2022 boundary)")

    out = {
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "units": {
            "sharpe": "daily realized P&L annualized by sqrt(252)",
            "ff5_mom_alpha": "daily regression intercept * 252 * 100 (%/year), Newey-West HAC t (lag=5 and lag=21 sessions)",
            "cost": "one-way bps charged on actual daily traded notional (netted=True canonical; netted=False upper bound also saved)",
        },
        "canonical_102_dates": res_102,
        "full_105_dates": res_105,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved: {OUT_PATH} (elapsed={time.monotonic()-t0:.1f}s)")


if __name__ == "__main__":
    main()
