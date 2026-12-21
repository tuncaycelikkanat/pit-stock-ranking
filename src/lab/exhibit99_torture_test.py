"""Strict Torture Test for Exhibit 99.1 (CAR[-1,+1]-trained TF-IDF + Ridge) score.

Five rigorous checks on 2015-2025 OOS events (13,673 filings, 84 bday embargo):
  1. Raw & 20 bps net Q4-Q1 spread on CAR[+2,+21] and CAR[+2,+60] + yearly breakdown
  2. Sector (SIC2) + Beta (63d) + Vol (63d) neutralized CAR[+2,+21] & CAR[+2,+60]
  3. 20-draw permuted-target placebo (empirical p = (k+1)/21)
  4. Orthogonalization vs realized CAR[-1,+1] (does text add value BEYOND price reaction?)
  5. Incremental neutral IC on top of B1 (12-1 + Overnight + QMJ) on 2017-2025 21d grid

Saves artifacts/lab/exhibit99_torture_test_report.json and logs +1 to trials.jsonl.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

from src.lab.channel_a_full_study import EMBARGO_BDAYS, FULL_TEXT_PATH, PANEL_PATH, PRICES_PATH, _month_clustered_spread
from src.lab.channel_a_pilot import _align_event_idx
from src.lab.deney1_macro_placebo import _block_ci90, _daily_ic
from src.lab.features import load_lab_dataset
from src.lab.throne_challengers_v1 import _compute_price_challengers
from src.lab.verify_alpha_v3 import _add_causal_alpha_features_full

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "artifacts" / "lab" / "exhibit99_torture_test_report.json"
TRIALS_PATH = ROOT / "artifacts" / "lab" / "trials.jsonl"

N_PLACEBO = 20
ROUND_TRIP_20BPS_PCT = 0.40  # 2 * 20 bps


def _residualize_series(df: pd.DataFrame, y_col: str, extra_cols: list[str] | None = None) -> pd.Series:
    """Residualize y_col against beta, vol, SIC2 dummies (and optional extra_cols) per year."""
    out = pd.Series(np.nan, index=df.index, dtype="float64")
    base_cols = ["beta_63d", "vol_63d"] + (extra_cols or [])
    for _yr, g in df.groupby("year"):
        ok = np.isfinite(g[y_col].to_numpy(dtype="float64"))
        for c in base_cols:
            ok &= np.isfinite(g[c].to_numpy(dtype="float64"))
        sub = g.iloc[np.flatnonzero(ok)]
        if len(sub) < 80:
            continue
        X_num = sub[base_cols].to_numpy(dtype="float64")
        X_num = (X_num - X_num.mean(axis=0)) / np.where(X_num.std(axis=0) > 1e-8, X_num.std(axis=0), 1.0)
        dum = pd.get_dummies(sub["sic_2digit"].fillna(-1).astype(int), drop_first=False, dtype="float64").to_numpy()
        X = np.hstack([np.ones((len(sub), 1)), X_num, dum])
        y = sub[y_col].to_numpy(dtype="float64")
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ coef
        out.loc[sub.index] = resid
    return out


def _eval_pred(df: pd.DataFrame, pred_col: str, ret_col: str) -> dict[str, Any]:
    sub = df[np.isfinite(df[pred_col]) & np.isfinite(df[ret_col])]
    sp = spearmanr(sub[pred_col], sub[ret_col])
    spr = _month_clustered_spread(sub, pred_col, ret_col)
    by_yr = {
        int(yr): {
            "n": int(len(g)),
            "spearman": float(spearmanr(g[pred_col], g[ret_col]).statistic),
            "q4_q1_pct": _month_clustered_spread(g, pred_col, ret_col)["spread_pct"],
        }
        for yr, g in sub.groupby("year")
        if len(g) >= 50
    }
    pos_yrs = sum(1 for v in by_yr.values() if v["spearman"] > 0)
    return {
        "n": int(len(sub)),
        "spearman": float(sp.statistic),
        "p_value": float(sp.pvalue),
        "q4_minus_q1_gross_pct": spr["spread_pct"],
        "q4_minus_q1_net20bps_pct": spr["spread_pct"] - ROUND_TRIP_20BPS_PCT,
        "t_stat": spr["t_stat"],
        "n_months": spr["n_months"],
        "positive_years": f"{pos_yrs}/{len(by_yr)}",
        "by_year": by_yr,
    }


def main() -> None:
    t0 = time.monotonic()
    print("Loading Exhibit 99.1 full archive, prices, and SIC metadata...", flush=True)
    txt = pd.read_parquet(FULL_TEXT_PATH)
    txt = txt[txt["status"] == "ok"].copy()

    panel_meta = pd.read_parquet(PANEL_PATH, columns=["cik", "sic_2digit"]).drop_duplicates("cik")
    panel_meta["cik"] = panel_meta["cik"].astype(str)
    cik10_to_cik = {str(c).zfill(10): str(c) for c in panel_meta["cik"].unique()}
    txt["cik"] = txt["cik10"].map(cik10_to_cik)
    txt = txt[txt["cik"].notna()].merge(panel_meta, on="cik", how="left")

    px = pd.read_parquet(PRICES_PATH, columns=["date", "cik", "adj_close"])
    px["date"] = pd.to_datetime(px["date"]).dt.normalize()
    px["cik"] = px["cik"].astype(str)
    piv = px.pivot(index="date", columns="cik", values="adj_close").sort_index()
    daily_lr = np.log(piv.where(piv > 0)).diff().clip(-0.35, 0.35)
    mkt_lr = daily_lr.mean(axis=1)
    abn_lr = daily_lr.sub(mkt_lr, axis=0)

    # Strictly causal (<= t-1) rolling 63d beta and vol for every date & stock
    mkt_var = mkt_lr.shift(1).rolling(63, min_periods=40).var().replace(0.0, np.nan)
    cov_df = daily_lr.shift(1).rolling(63, min_periods=40).cov(mkt_lr.shift(1))
    beta_df = cov_df.div(mkt_var, axis=0).clip(-1.0, 4.0)
    vol_df = daily_lr.shift(1).rolling(63, min_periods=40).std() * np.sqrt(252.0)

    cal = list(abn_lr.index)
    d2i = {d: i for i, d in enumerate(cal)}

    rows = []
    for r in txt.itertuples(index=False):
        idx = _align_event_idx(str(r.acceptance_datetime), cal, d2i)
        if idx is None or r.cik not in abn_lr.columns:
            continue
        col_arr = abn_lr[r.cik].to_numpy(dtype="float64")
        def _win(a: int, b: int) -> float:
            if idx + a < 0 or idx + b >= len(col_arr):
                return np.nan
            s = col_arr[idx + a : idx + b + 1]
            return float(np.nansum(s)) if np.isfinite(s).sum() >= max(1, (b - a + 1) // 2) else np.nan
        dt = cal[idx]
        rows.append(
            {
                "cik": r.cik,
                "sic_2digit": r.sic_2digit,
                "ev_date": dt,
                "year": int(dt.year),
                "beta_63d": float(beta_df.at[dt, r.cik]) if r.cik in beta_df.columns else np.nan,
                "vol_63d": float(vol_df.at[dt, r.cik]) if r.cik in vol_df.columns else np.nan,
                "car_m1_p1": _win(-1, +1),
                "car_p2_p21": _win(+2, +21),
                "car_p2_p60": _win(+2, +60),
                "text": str(r.text),
            }
        )

    ev = pd.DataFrame(rows).sort_values("ev_date").reset_index(drop=True)
    test_years = sorted(int(y) for y in ev["year"].unique() if y >= 2015)

    # Expanding walk-forward: fit TF-IDF once/year, Ridge on CAR[-1,+1] + 20 placebo draws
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
        va_out = va.drop(columns=["text"]).copy()
        va_out["pred"] = reg.predict(X_va)

        for k in range(N_PLACEBO):
            rng = np.random.default_rng(7000 + k * 100 + yr)
            rp = Ridge(alpha=15.0)
            rp.fit(X_tr, rng.permutation(y_tr))
            va_out[f"p_{k}"] = rp.predict(X_va)
        oof_parts.append(va_out)

    oof = pd.concat(oof_parts, ignore_index=True)

    # Neutralized targets (Check 2) and CAR[-1,+1]-orthogonalized targets (Check 4)
    oof["car_p2_p21_neu"] = _residualize_series(oof, "car_p2_p21")
    oof["car_p2_p60_neu"] = _residualize_series(oof, "car_p2_p60")
    oof["car_p2_p21_ortho"] = _residualize_series(oof, "car_p2_p21", extra_cols=["car_m1_p1"])
    oof["car_p2_p60_ortho"] = _residualize_series(oof, "car_p2_p60", extra_cols=["car_m1_p1"])

    # Also orthogonalize text pred itself against realized CAR[-1,+1] (pure incremental text score)
    oof["pred_ortho"] = _residualize_series(oof, "pred", extra_cols=["car_m1_p1"])

    print(f"\n=== EXHIBIT 99.1 TORTURE TEST (2015-2025 OOS, n={len(oof)}, 84bday embargo) ===")
    checks: dict[str, Any] = {}
    for lbl, pcol, rcol in [
        ("1a. Raw CAR[+2,+21]", "pred", "car_p2_p21"),
        ("1b. Raw CAR[+2,+60]", "pred", "car_p2_p60"),
        ("2a. Neutral CAR[+2,+21]", "pred", "car_p2_p21_neu"),
        ("2b. Neutral CAR[+2,+60]", "pred", "car_p2_p60_neu"),
        ("4a. Ortho(CAR[-1,+1]) -> CAR[+2,+21]", "pred_ortho", "car_p2_p21_neu"),
        ("4b. Ortho(CAR[-1,+1]) -> CAR[+2,+60]", "pred_ortho", "car_p2_p60_neu"),
        ("Ref: Realized CAR[-1,+1] -> Neut[+2,+21]", "car_m1_p1", "car_p2_p21_neu"),
    ]:
        res = _eval_pred(oof, pcol, rcol)
        checks[lbl] = res
        print(
            f"  {lbl:40s} | Sp={res['spearman']:+.4f} (p={res['p_value']:.4g}) | "
            f"Gross={res['q4_minus_q1_gross_pct']:+.3f}% | Net20={res['q4_minus_q1_net20bps_pct']:+.3f}% | "
            f"t={res['t_stat']:+.2f} | yrs={res['positive_years']}"
        )

    # Check 3: 20-draw placebo on Neutral CAR[+2,+21]
    real_sp = checks["2a. Neutral CAR[+2,+21]"]["spearman"]
    real_spr = checks["2a. Neutral CAR[+2,+21]"]["q4_minus_q1_gross_pct"]
    p_sps, p_sprs = [], []
    for k in range(N_PLACEBO):
        sub = oof[np.isfinite(oof[f"p_{k}"]) & np.isfinite(oof["car_p2_p21_neu"])]
        p_sps.append(float(spearmanr(sub[f"p_{k}"], sub["car_p2_p21_neu"]).statistic))
        p_sprs.append(_month_clustered_spread(sub, f"p_{k}", "car_p2_p21_neu")["spread_pct"])
    k_sp = sum(1 for v in p_sps if v >= real_sp)
    k_spr = sum(1 for v in p_sprs if v >= real_spr)
    placebo_summary = {
        "n_draws": N_PLACEBO,
        "real_spearman": real_sp,
        "null_mean_spearman": float(np.mean(p_sps)),
        "null_std_spearman": float(np.std(p_sps, ddof=1)),
        "k_ge_real_spearman": int(k_sp),
        "p_empirical_spearman": float((k_sp + 1) / (N_PLACEBO + 1)),
        "real_q4_q1_pct": real_spr,
        "null_mean_q4_q1_pct": float(np.mean(p_sprs)),
        "k_ge_real_q4_q1": int(k_spr),
        "p_empirical_q4_q1": float((k_spr + 1) / (N_PLACEBO + 1)),
    }
    print(
        f"\n  3. Placebo ({N_PLACEBO} draws, Neutral CAR[+2,+21]): "
        f"real Sp={real_sp:+.4f} vs null={np.mean(p_sps):+.4f}±{np.std(p_sps, ddof=1):.4f} "
        f"(k={k_sp}/{N_PLACEBO}, p={placebo_summary['p_empirical_spearman']:.4f}) | "
        f"real Q4-Q1={real_spr:+.3f}% vs null={np.mean(p_sprs):+.3f}% "
        f"(k={k_spr}/{N_PLACEBO}, p={placebo_summary['p_empirical_q4_q1']:.4f})"
    )

    # Check 5: Incremental neutral IC on top of B1 on 2017-2025 21d grid (63d horizon target)
    print("\n  5. Testing incremental neutral IC on top of B1 (2017-2025, 21d grid, 63d target)...", flush=True)
    base = load_lab_dataset(horizon=63, max_date=None)
    df = _add_causal_alpha_features_full(base)
    df["y_raw"] = df["lab_target_raw"].to_numpy(dtype="float64")
    df = df[df["date"] >= "2017-01-01"].copy()
    price_ch = _compute_price_challengers(set(df["date"].unique()))
    df = df.merge(price_ch[["date", "cik", "sig_mom_12_1", "sig_overnight_mom"]], on=["date", "cik"], how="left")

    def zs(s: pd.Series, sign: float = 1.0) -> pd.Series:
        x = sign * pd.to_numeric(s, errors="coerce")
        g = x.groupby(df["date"])
        return ((x - g.transform("mean")) / g.transform("std").replace(0.0, np.nan)).clip(-4.0, 4.0).fillna(0.0)

    df["sig_qmj"] = (
        zs(df["gross_profitability"], +1.0) + zs(df["roa"], +1.0) + zs(df["fcf_margin"], +1.0)
        + zs(df["accruals_gap"], -1.0) + zs(df["net_debt_to_assets"], -1.0)
    ) / 5.0

    # As-of join strictly prior Exhibit 99.1 pred (<= date - 1 day, max 95 days stale)
    ex_s = oof[["ev_date", "cik", "pred"]].rename(columns={"ev_date": "date", "pred": "ex99_pred"}).copy()
    ex_s["date"] = (ex_s["date"] + pd.Timedelta(days=1)).dt.as_unit("ns")
    df["date"] = df["date"].dt.as_unit("ns")
    df = pd.merge_asof(
        df.sort_values("date"),
        ex_s.sort_values("date"),
        on="date",
        by="cik",
        direction="backward",
        tolerance=pd.Timedelta(days=95),
    )

    def qr(col: str) -> pd.Series:
        return (2.0 * df.groupby("date")[col].rank(pct=True, method="average") - 1.0).fillna(0.0)

    df["B1"] = (qr("sig_mom_12_1") + qr("sig_overnight_mom") + qr("sig_qmj")) / 3.0
    df["B1_plus_Ex99"] = 0.75 * df["B1"] + 0.25 * qr("ex99_pred")
    df["Ex99_only"] = qr("ex99_pred")

    ic_b1 = _daily_ic(df, "B1", neutral=True)
    ic_comb = _daily_ic(df, "B1_plus_Ex99", neutral=True)
    ic_ex = _daily_ic(df, "Ex99_only", neutral=True)
    diff = (ic_comb - ic_b1).to_numpy(dtype="float64")
    lo, hi = _block_ci90(diff)
    b1_check = {
        "n_dates": int(len(ic_b1)),
        "ex99_coverage_pct": float(df["ex99_pred"].notna().mean() * 100.0),
        "b1_neutral_ic": float(ic_b1.mean()),
        "ex99_only_neutral_ic": float(ic_ex.mean()),
        "b1_plus_ex99_neutral_ic": float(ic_comb.mean()),
        "delta_neutral_ic": float(np.mean(diff)),
        "ci90": [float(lo), float(hi)],
        "pct_dates_positive": float(np.mean(diff > 0) * 100.0),
    }
    print(
        f"     Ex99 coverage={b1_check['ex99_coverage_pct']:.1f}% | B1={b1_check['b1_neutral_ic']:+.4f} | "
        f"Ex99={b1_check['ex99_only_neutral_ic']:+.4f} | B1+Ex99={b1_check['b1_plus_ex99_neutral_ic']:+.4f} | "
        f"Δ={b1_check['delta_neutral_ic']:+.4f} 90%CI=[{lo:+.4f}, {hi:+.4f}]"
    )

    out = {
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "checks": checks,
        "placebo_neutral_p2_p21": placebo_summary,
        "b1_increment_2017_2025": b1_check,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved: {OUT_PATH} (elapsed={time.monotonic()-t0:.1f}s)")

    entry = {
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": "exhibit99_torture_test",
        "configs_tried": 1,
        "notes": "Strict 5-check torture test on CAR[-1,+1]-trained Exhibit 99.1 TF-IDF+Ridge score",
        "neutral_p2_p21_sp": real_sp,
        "placebo_p_sp": placebo_summary["p_empirical_spearman"],
        "b1_delta_ic": b1_check["delta_neutral_ic"],
    }
    with TRIALS_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    print(f"Appended +1 config to {TRIALS_PATH}")


if __name__ == "__main__":
    main()
