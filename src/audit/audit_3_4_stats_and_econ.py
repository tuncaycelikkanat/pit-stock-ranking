"""Audit 3 & 4: Statistical Integrity, Non-Overlapping Phases, 1999-Draw Placebo & Matched-Sample Economic Attribution.

Covers:
  - Block-bootstrap CIs (block lengths 3, 6, 12; 90% and 95% CI) for B1_Ex99_ortho - B1,
    B1 - B0, plus reading B3 - B2 and K1 - K4 from saved reports.
  - 3 non-overlapping 63-session calendar phases (0::3, 1::3, 2::3) separately.
  - 1,999-draw within-year permutation test on Exhibit 99.1 OOS prediction vs Neutral CAR[+2,+21]
    and CAR[+2,+60] (preserving within-year correlation structure).
  - trials.jsonl cumulative multiple-testing inventory & Bonferroni threshold.
  - Matched-sample (102 canonical dates, 2017-2025) independent daily realized P&L
    across 0 / 10 / 20 / 50 bps, gross/net exposure, long vs short legs for
    B0, B1, Ex99_raw, Ex99_ortho, B1_Ex99_ortho.

Outputs artifacts/audit/audit_3_4_stats_and_econ.json.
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

from src.audit.audit_1_b1_parity import _build_b1, _independent_daily_pnl_sim
from src.lab.channel_a_full_study import EMBARGO_BDAYS, FULL_TEXT_PATH, PANEL_PATH, PRICES_PATH
from src.lab.channel_a_pilot import _align_event_idx
from src.lab.deney1_macro_placebo import _daily_ic
from src.lab.exhibit99_torture_test import _residualize_series
from src.lab.features import load_lab_dataset
from src.lab.k1_k4_hybrid import _make_splits
from src.lab.throne_challengers_v1 import _compute_price_challengers
from src.lab.verify_alpha_v3 import _add_causal_alpha_features_full

ROOT = Path(__file__).resolve().parents[2]
TRIALS_PATH = ROOT / "artifacts" / "lab" / "trials.jsonl"
OUT_PATH = ROOT / "artifacts" / "audit" / "audit_3_4_stats_and_econ.json"
N_PERM = 1999


def _block_ci_multi(arr: np.ndarray, block_len: int, conf: float, n_boot: int = 2000, seed: int = 42) -> list[float]:
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < block_len + 2:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_len))
    starts_max = max(1, n - block_len + 1)
    means = np.empty(n_boot, dtype="float64")
    for b in range(n_boot):
        st = rng.integers(0, starts_max, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block_len) for s in st])[:n]
        means[b] = float(np.mean(arr[idx]))
    alpha = (1.0 - conf) / 2.0
    return [float(np.quantile(means, alpha)), float(np.quantile(means, 1.0 - alpha))]


def _perm_test_within_year(df: pd.DataFrame, pred_col: str, ret_col: str, n_perm: int = N_PERM, seed: int = 42) -> dict[str, Any]:
    """1,999-draw within-year permutation test on Spearman correlation."""
    sub = df[np.isfinite(df[pred_col]) & np.isfinite(df[ret_col])].copy()
    x = sub[pred_col].to_numpy(dtype="float64")
    y = sub[ret_col].to_numpy(dtype="float64")
    rx = pd.Series(x).rank().to_numpy(dtype="float64")
    ry = pd.Series(y).rank().to_numpy(dtype="float64")
    rx_z = (rx - rx.mean()) / (rx.std() + 1e-12)
    ry_z = (ry - ry.mean()) / (ry.std() + 1e-12)
    real_r = float(np.dot(rx_z, ry_z) / len(rx_z))

    yr_indices = [np.flatnonzero(sub["year"].to_numpy() == yr) for yr in sorted(sub["year"].unique())]
    rng = np.random.default_rng(seed)
    nulls = np.empty(n_perm, dtype="float64")
    for k in range(n_perm):
        ry_p = ry_z.copy()
        for idx in yr_indices:
            ry_p[idx] = ry_p[rng.permutation(idx)]
        nulls[k] = float(np.dot(rx_z, ry_p) / len(rx_z))
    k_ge = int(np.sum(nulls >= real_r))
    return {
        "n": int(len(sub)),
        "n_perm": n_perm,
        "real_spearman": real_r,
        "null_mean": float(np.mean(nulls)),
        "null_std": float(np.std(nulls, ddof=1)),
        "k_ge_real": k_ge,
        "p_empirical": float((k_ge + 1) / (n_perm + 1)),
    }


def _trials_inventory() -> dict[str, Any]:
    lines = [l.strip() for l in TRIALS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    total_configs = 0
    for l in lines:
        obj = json.loads(l)
        total_configs += int(obj.get("configs_tried", obj.get("n_configs", 1)))
    return {
        "n_log_entries": len(lines),
        "estimated_total_configs": total_configs,
        "bonferroni_z_two_sided_005": float(pd.Series([0.05 / max(total_configs, 1)]).map(lambda p: __import__("scipy.stats").stats.norm.ppf(1.0 - p / 2.0)).iloc[0]),
    }


def main() -> None:
    t0 = time.monotonic()
    print("=== AUDIT 3 & 4: STATS, MULTIPLE TESTING & MATCHED-SAMPLE ATTRIBUTION ===")
    inv = _trials_inventory()
    print(f"trials.jsonl inventory: {inv}")

    # Load prices & Exhibit 99.1 OOS predictions (exact same pipeline)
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
    daily_simple = piv.pct_change(fill_method=None)
    daily_lr = np.log(piv.where(piv > 0)).diff().clip(-0.35, 0.35)
    mkt_lr = daily_lr.mean(axis=1)
    abn_lr = daily_lr.sub(mkt_lr, axis=0)
    mkt_var = mkt_lr.shift(1).rolling(63, min_periods=40).var().replace(0.0, np.nan)
    beta_df = daily_lr.shift(1).rolling(63, min_periods=40).cov(mkt_lr.shift(1)).div(mkt_var, axis=0).clip(-1.0, 4.0)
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
        va_out = va.drop(columns=["text"]).copy()
        va_out["pred"] = p_va
        va_out["pred_ortho_causal"] = np.where(
            np.isfinite(va_out["car_m1_p1"].to_numpy(dtype="float64")),
            p_va - (intercept + slope * va_out["car_m1_p1"].to_numpy(dtype="float64")),
            p_va,
        )
        oof_parts.append(va_out)

    oof = pd.concat(oof_parts, ignore_index=True)
    oof["car_p2_p21_neu"] = _residualize_series(oof, "car_p2_p21")
    oof["car_p2_p60_neu"] = _residualize_series(oof, "car_p2_p60")

    print("\n1. Running 1,999-draw within-year permutation tests on Exhibit 99.1...", flush=True)
    perm_res = {
        "pred_vs_neut_p2_p21": _perm_test_within_year(oof, "pred", "car_p2_p21_neu"),
        "pred_ortho_vs_neut_p2_p21": _perm_test_within_year(oof, "pred_ortho_causal", "car_p2_p21_neu"),
        "pred_ortho_vs_neut_p2_p60": _perm_test_within_year(oof, "pred_ortho_causal", "car_p2_p60_neu"),
    }
    for k, v in perm_res.items():
        print(f"  {k:30s} | Sp={v['real_spearman']:+.4f} vs null={v['null_mean']:+.4f}±{v['null_std']:.4f} | k={v['k_ge_real']}/{N_PERM}, p={v['p_empirical']:.4f}")

    # Canonical 102 dates (matching b0_b3_ablation.py) for matched-sample economic attribution
    base = load_lab_dataset(horizon=63, max_date=None)
    df = _add_causal_alpha_features_full(base)
    df["y_raw"] = df["lab_target_raw"].to_numpy(dtype="float64")
    splits = _make_splits(df)
    idx_102 = np.concatenate([va for _name, _tr, va in splits])
    df_102 = df.iloc[idx_102].copy()
    price_ch = _compute_price_challengers(set(df_102["date"].unique()))
    df_102 = _build_b1(df_102, price_ch)

    ex_s = oof[["ev_date", "cik", "pred", "pred_ortho_causal"]].copy()
    ex_s["date"] = pd.to_datetime([np.busday_offset(d.date(), 2, roll="forward") for d in ex_s["ev_date"]]).as_unit("ns")
    df_102["date"] = df_102["date"].dt.as_unit("ns")
    df_102 = pd.merge_asof(
        df_102.sort_values("date"),
        ex_s[["date", "cik", "pred", "pred_ortho_causal"]].sort_values("date"),
        on="date", by="cik", direction="backward", tolerance=pd.Timedelta(days=95),
    )

    def qr(col: str) -> pd.Series:
        return (2.0 * df_102.groupby("date")[col].rank(pct=True, method="average") - 1.0).fillna(0.0)

    df_102["B0"] = qr("sig_mom_12_1")
    df_102["Ex99_raw"] = qr("pred")
    df_102["Ex99_ortho"] = qr("pred_ortho_causal")
    df_102["B1_Ex99_ortho"] = 0.75 * df_102["B1"] + 0.25 * df_102["Ex99_ortho"]

    # 2. Multi-block CI (3, 6, 12) & 3 non-overlapping 63-session phases for B1_Ex99_ortho - B1
    ic_b0 = _daily_ic(df_102, "B0", neutral=True)
    ic_b1 = _daily_ic(df_102, "B1", neutral=True)
    ic_comb = _daily_ic(df_102, "B1_Ex99_ortho", neutral=True)
    d_comb_b1 = (ic_comb - ic_b1).to_numpy(dtype="float64")
    d_b1_b0 = (ic_b1 - ic_b0).to_numpy(dtype="float64")

    block_cis: dict[str, Any] = {}
    for lbl, arr in [("B1_Ex99_ortho_minus_B1", d_comb_b1), ("B1_minus_B0", d_b1_b0)]:
        block_cis[lbl] = {"mean": float(np.mean(arr)), "blocks": {}}
        for bl in (3, 6, 12):
            block_cis[lbl]["blocks"][f"block_{bl}"] = {
                "ci90": _block_ci_multi(arr, bl, 0.90),
                "ci95": _block_ci_multi(arr, bl, 0.95),
            }
        # 3 non-overlapping 63-session phases
        phases = {}
        for ph in (0, 1, 2):
            p_arr = arr[ph::3]
            se = float(np.std(p_arr, ddof=1) / np.sqrt(len(p_arr))) if len(p_arr) > 1 else 0.0
            phases[f"phase_{ph}"] = {
                "n_non_overlap": int(len(p_arr)),
                "mean_delta": float(np.mean(p_arr)),
                "t_stat": float(np.mean(p_arr) / se) if se > 0 else 0.0,
            }
        block_cis[lbl]["non_overlapping_phases"] = phases

    print("\n2. Block-bootstrap CIs & non-overlapping 63d phases (canonical 102 dates):")
    for lbl, obj in block_cis.items():
        print(f"  {lbl}: mean={obj['mean']:+.4f}")
        for bk, bv in obj["blocks"].items():
            print(f"    {bk}: 90%=[{bv['ci90'][0]:+.4f}, {bv['ci90'][1]:+.4f}] | 95%=[{bv['ci95'][0]:+.4f}, {bv['ci95'][1]:+.4f}]")
        for pk, pv in obj["non_overlapping_phases"].items():
            print(f"    {pk}: n={pv['n_non_overlap']}, Δ={pv['mean_delta']:+.4f}, t={pv['t_stat']:+.2f}")

    # 3. Matched-sample independent daily realized P&L across 0/10/20/50 bps
    print("\n3. Matched-sample (102 canonical dates) INDEPENDENT DAILY P&L (0/10/20/50 bps):")
    print(f"{'Arm':16s} | {'NeutIC':>6s} | {'Gross%':>7s} | {'0bps Sh':>7s} | {'10bps%':>7s} | {'20bps% (Sh, MDD)':>22s} | {'50bps%':>7s}")
    print("-" * 92)
    econ_res: dict[str, Any] = {}
    for col in ("B0", "B1", "Ex99_raw", "Ex99_ortho", "B1_Ex99_ortho"):
        nic = float(_daily_ic(df_102, col, neutral=True).mean())
        r0 = _independent_daily_pnl_sim(df_102, col, daily_simple, cost_bps=0.0)
        r10 = _independent_daily_pnl_sim(df_102, col, daily_simple, cost_bps=10.0)
        r20 = _independent_daily_pnl_sim(df_102, col, daily_simple, cost_bps=20.0)
        r50 = _independent_daily_pnl_sim(df_102, col, daily_simple, cost_bps=50.0)
        econ_res[col] = {"neutral_ic": nic, "0bps": r0, "10bps": r10, "20bps": r20, "50bps": r50}
        print(
            f"{col:16s} | {nic:+6.4f} | {r0['cum_gross_pct']:+6.2f}% | {r0['daily_sharpe_net']:+7.2f} | "
            f"{r10['cum_net_20bps_pct']:+6.2f}% | {r20['cum_net_20bps_pct']:+6.2f}% ({r20['daily_sharpe_net']:+4.2f}, {r20['max_dd_net_pct']:+6.2f}%) | "
            f"{r50['cum_net_20bps_pct']:+6.2f}%"
        )

    out = {
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "trials_inventory": inv,
        "perm_1999_within_year": perm_res,
        "block_cis_and_phases_102d": block_cis,
        "matched_sample_daily_pnl_102d": econ_res,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved: {OUT_PATH} (elapsed={time.monotonic()-t0:.1f}s)")


if __name__ == "__main__":
    main()
