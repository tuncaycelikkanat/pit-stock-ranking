"""B0-B3 Fixed-Weight Late Rank Fusion Ablation (ChatGPT protocol).

Tests the exact marginal contribution of each block under fixed weights
(no weight optimization, real one-way turnover 20 bps, 84-bday embargo):
  - B0: 12-1 Momentum
  - B1: (12-1 + Overnight Mom + Clean QMJ) / 3
  - B2: 0.5 * B1 + 0.5 * LGB(T+M+Alpha, 5 seeds)
  - B3: 0.5 * B1 + 0.25 * LGB(T+M+Alpha, 5 seeds) + 0.25 * GRU(60g+F+M, 5 seeds)

Primary test: B3 - B2 (does GRU add marginal value under fixed 50% ML budget?)
Secondary: B1 - B0, B2 - B1, B3 - B0.
All components normalized per date as q = 2 * PctRank_t(s) - 1 in [-1, +1].
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.lab.alpha_v3 import ALPHA_TECH_COLS, _build_tree
from src.lab.daily_seq import _fit_ctx_scale, _train_predict as _train_predict_daily_seq
from src.lab.deney1_macro_placebo import _block_ci90, _daily_ic
from src.lab.ff_alpha_check import FF5_URL, MOM_URL, _download_and_parse_ff, _nw_ols
from src.lab.features import load_lab_dataset, select_feature_columns
from src.lab.k1_k4_hybrid import _make_splits
from src.lab.runner import _fit_preprocess
from src.lab.throne_challengers_v1 import _compute_price_challengers, _to
from src.lab.verify_alpha_v3 import _add_causal_alpha_features_full, _build_daily_windows_full

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "artifacts" / "lab" / "b0_b3_ablation_report.json"
TRIALS_PATH = ROOT / "artifacts" / "lab" / "trials.jsonl"

HORIZON = 63
COST_BPS = 20.0
SEEDS = [42, 43, 44, 45, 46]


def _q_rank_by_date(df: pd.DataFrame, col: str) -> pd.Series:
    """2 * PctRank_t(s) - 1 in [-1, +1]; NaN filled to 0.0 (neutral)."""
    r = df.groupby("date")[col].rank(pct=True, method="average")
    return (2.0 * r - 1.0).fillna(0.0)


def _eval_arm(df: pd.DataFrame, col: str, ff_idx: pd.DataFrame) -> dict[str, Any]:
    ic_raw_s = _daily_ic(df, col, neutral=False)
    ic_neu_s = _daily_ic(df, col, neutral=True)
    ic_neu_mean = float(ic_neu_s.mean())
    ic_neu_std = float(ic_neu_s.std(ddof=1)) if len(ic_neu_s) > 1 else 0.0
    icir = float(ic_neu_mean / ic_neu_std) if ic_neu_std > 0 else 0.0

    prev_w: dict[str, float] = {}
    net_rets, tos, ff_rows = [], [], []
    for d in sorted(df["date"].unique()):
        day = df[df["date"] == d]
        td = pd.Timestamp(day["lab_target_date"].iloc[0])
        ff_win = ff_idx.loc[(ff_idx.index > d) & (ff_idx.index <= td)]
        if len(ff_win) < 40 or len(day) < 25:
            continue
        p = day[col].to_numpy(dtype="float64")
        y_s = np.expm1(day["y_raw"].to_numpy(dtype="float64"))
        ciks = day["cik"].to_numpy()
        q20, q80 = np.quantile(p, [0.20, 0.80])
        lm, sm = p >= q80, p <= q20
        if not lm.any() or not sm.any():
            continue
        w = {**{c: 0.5 / float(lm.sum()) for c in ciks[lm]}, **{c: -0.5 / float(sm.sum()) for c in ciks[sm]}}
        tv = _to(prev_w, w)
        prev_w = w
        gross = 0.5 * float(np.mean(y_s[lm])) - 0.5 * float(np.mean(y_s[sm]))
        net_rets.append(gross - (2.0 * tv * COST_BPS / 10000.0))
        tos.append(tv)
        ff_rows.append([float(np.prod(1.0 + ff_win[fc].to_numpy()) - 1.0) for fc in ("Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom")])

    arr = np.asarray(net_rets, dtype="float64")
    X_ff = np.asarray(ff_rows, dtype="float64")
    nav = np.cumprod(1.0 + arr / 3.0)
    cum = float(nav[-1] - 1.0) * 100.0
    sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    sh = float((np.mean(arr) / sd) * 2.0) if sd > 0 else 0.0
    peak = np.maximum.accumulate(np.concatenate([[1.0], nav]))[1:]
    mdd = float(np.min((nav / peak) - 1.0)) * 100.0
    r4 = _nw_ols(arr, X_ff, ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"], lags=4)
    r8 = _nw_ols(arr, X_ff, ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"], lags=8)
    return {
        "dates": int(len(arr)),
        "raw_ic": float(ic_raw_s.mean()),
        "neutral_ic": ic_neu_mean,
        "neutral_icir": icir,
        "avg_to_pct": float(np.mean(tos[1:])) * 100.0 if len(tos) > 1 else 0.0,
        "cum_net_20bps_pct": cum,
        "sharpe": sh,
        "max_dd_pct": mdd,
        "ff5_mom_alpha_ann_pct": r4["alpha_ann_pct"],
        "ff5_mom_nw_t_lag4": r4["alpha_nw_t"],
        "ff5_mom_nw_t_lag8": r8["alpha_nw_t"],
        "ff5_mom_r2": r4["r2"],
        "_daily_ic_neu": ic_neu_s,
    }


def _strip(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def _paired_diff(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    sa = a["_daily_ic_neu"]
    sb = b["_daily_ic_neu"]
    common = sa.index.intersection(sb.index)
    diff = (sa.loc[common] - sb.loc[common]).to_numpy(dtype="float64")
    lo, hi = _block_ci90(diff)
    mean_d = float(np.mean(diff))
    pos_frac = float(np.mean(diff > 0))
    label = "KANIT" if (lo > 0 or hi < 0) else ("İPUCU" if mean_d > 0.002 else "GÜRÜLTÜ")
    return {
        "n_dates": int(len(diff)),
        "delta_neutral_ic": mean_d,
        "ci90": [float(lo), float(hi)],
        "pct_dates_positive": pos_frac * 100.0,
        "label": label,
    }


def main() -> None:
    torch.set_num_threads(8)
    print("Loading 2012-2025 dataset, OHLCV price challengers, 60d windows, and Ken French FF5+UMD...")
    base = load_lab_dataset(horizon=HORIZON, max_date=None)
    df = _add_causal_alpha_features_full(base)
    df["y_raw"] = df["lab_target_raw"].to_numpy(dtype="float64")
    df["y_date_rank"] = df.groupby("date")["y_raw"].rank(pct=True, method="average") - 0.5

    price_ch = _compute_price_challengers(set(df["date"].unique()))
    df = df.merge(price_ch[["date", "cik", "sig_mom_12_1", "sig_overnight_mom"]], on=["date", "cik"], how="left", validate="one_to_one")

    def zs(col: str, sign: float = 1.0) -> pd.Series:
        s = sign * pd.to_numeric(df[col], errors="coerce")
        g = s.groupby(df["date"])
        return ((s - g.transform("mean")) / g.transform("std").replace(0.0, np.nan)).clip(-4.0, 4.0).fillna(0.0)

    df["sig_qmj"] = (
        zs("gross_profitability", +1.0)
        + zs("roa", +1.0)
        + zs("fcf_margin", +1.0)
        + zs("accruals_gap", -1.0)
        + zs("net_debt_to_assets", -1.0)
    ) / 5.0

    ff5 = _download_and_parse_ff(FF5_URL, "ff5_daily.zip", ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"])
    mom = _download_and_parse_ff(MOM_URL, "mom_daily.zip", ["Mom"])
    ff_idx = ff5.merge(mom, on="date", how="inner").set_index("date").sort_index()

    splits = _make_splits(df)
    cols_tma = select_feature_columns(("technical", "macro")) + ALPHA_TECH_COLS
    ctx_cols = select_feature_columns(("fundamental", "macro"))

    X_tma = df[cols_tma].to_numpy(dtype="float64")
    X_ctx = df[ctx_cols].to_numpy(dtype="float64")
    X_seq = _build_daily_windows_full(df, seq_len=60)
    y_rank_all = df["y_date_rank"].to_numpy(dtype="float64")

    parts = []
    gru_seed_preds: dict[int, list[np.ndarray]] = {s: [] for s in SEEDS}
    meta_parts = []

    for p_name, tr_idx, va_idx in splits:
        print(f"  Running split {p_name} (train={len(tr_idx)}, val={len(va_idx)})...", flush=True)
        y_tr = y_rank_all[tr_idx]

        # LGB T+M+Alpha (5 seeds)
        Xt_tr, Xt_va = _fit_preprocess(X_tma[tr_idx], X_tma[va_idx], scale=False)
        p_lgb = np.zeros(len(va_idx), dtype="float64")
        for s in SEEDS:
            m = _build_tree("lgb", s)
            m.fit(Xt_tr, y_tr)
            p_lgb += m.predict(Xt_va)
        p_lgb /= float(len(SEEDS))

        # GRU 60g+F+M late-fusion (5 seeds)
        c_tr, c_va = _fit_ctx_scale(X_ctx[tr_idx], X_ctx[va_idx])
        p_gru = np.zeros(len(va_idx), dtype="float64")
        for s in SEEDS:
            ps = _train_predict_daily_seq("gru", X_seq[tr_idx], X_seq[va_idx], y_tr, c_tr, c_va, seed=s)
            p_gru += ps
            gru_seed_preds[s].append(ps)
        p_gru /= float(len(SEEDS))

        sub = df.iloc[va_idx][
            [
                "date", "lab_target_date", "cik", "sic_2digit",
                "alpha_beta_63d", "tech_vol_63d", "y_raw",
                "sig_mom_12_1", "sig_overnight_mom", "sig_qmj",
            ]
        ].copy()
        sub["period"] = p_name
        sub["p_lgb"] = p_lgb
        sub["p_gru"] = p_gru
        parts.append(sub)
        meta_parts.append(sub[["date", "cik", "sic_2digit", "alpha_beta_63d", "tech_vol_63d", "y_raw"]].copy())

    oof = pd.concat(parts, ignore_index=True)
    meta_all = pd.concat(meta_parts, ignore_index=True)

    # GRU seed std across 5 seeds (neutral IC)
    seed_ics = []
    for s in SEEDS:
        meta_all["yp"] = np.concatenate(gru_seed_preds[s])
        seed_ics.append(float(_daily_ic(meta_all, "yp", neutral=True).mean()))
    gru_seed_std = float(np.std(seed_ics, ddof=1))

    # Date-rank components in [-1, +1]
    q_mom = _q_rank_by_date(oof, "sig_mom_12_1")
    q_on = _q_rank_by_date(oof, "sig_overnight_mom")
    q_qmj = _q_rank_by_date(oof, "sig_qmj")
    q_lgb = _q_rank_by_date(oof, "p_lgb")
    q_gru = _q_rank_by_date(oof, "p_gru")

    oof["B0"] = q_mom
    oof["B1"] = (q_mom + q_on + q_qmj) / 3.0
    oof["B2"] = 0.5 * oof["B1"] + 0.5 * q_lgb
    oof["B3"] = 0.5 * oof["B1"] + 0.25 * q_lgb + 0.25 * q_gru

    arms = [
        ("B0", "B0: 12-1 Momentum"),
        ("B1", "B1: 12-1 + Overnight + QMJ"),
        ("B2", "B2: 0.5*B1 + 0.5*LGB"),
        ("B3", "B3: 0.5*B1 + 0.25*LGB + 0.25*GRU"),
    ]
    periods = [
        ("2017-22", oof[oof["period"].isin(["F1", "F2", "F3"])]),
        ("2023-25", oof[oof["period"] == "2023-25"]),
        ("2017-25", oof),
    ]

    report: dict[str, Any] = {
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "B0-B3 fixed-weight late rank fusion, 5 seeds, embargo 84 bdays, 20 bps REAL one-way turnover",
        "gru_5seed_neutral_ics": [float(x) for x in seed_ics],
        "gru_5seed_std": gru_seed_std,
        "periods": {},
        "paired_diffs": {},
    }

    print(f"\nGRU 5-seed neutral IC mean={np.mean(seed_ics):+.4f}, std={gru_seed_std:.4f}")
    for p_label, p_df in periods:
        print(f"\n=== B0-B3 ABLATION [{p_label}] ({p_df['date'].nunique()} dates, 20 bps REAL TO) ===")
        print(f"{'Arm':32s} | {'RawIC':>6s} | {'NeutIC':>6s} | {'ICIR':>5s} | {'TO%':>5s} | {'Net%':>7s} | {'Sh':>5s} | {'MDD%':>7s} | {'FF5+M α (t4/t8)':>19s}")
        print("-" * 116)
        arm_res: dict[str, dict[str, Any]] = {}
        for key, lbl in arms:
            res = _eval_arm(p_df, key, ff_idx)
            arm_res[key] = res
            print(
                f"{lbl:32s} | {res['raw_ic']:+6.4f} | {res['neutral_ic']:+6.4f} | {res['neutral_icir']:+5.2f} | "
                f"{res['avg_to_pct']:5.1f} | {res['cum_net_20bps_pct']:+6.2f}% | {res['sharpe']:+5.2f} | "
                f"{res['max_dd_pct']:+6.2f}% | {res['ff5_mom_alpha_ann_pct']:+5.2f}% ({res['ff5_mom_nw_t_lag4']:+4.2f}/{res['ff5_mom_nw_t_lag8']:+4.2f})"
            )
        report["periods"][p_label] = {k: _strip(v) for k, v in arm_res.items()}

        diffs = {
            "B3_minus_B2_PRIMARY": _paired_diff(arm_res["B3"], arm_res["B2"]),
            "B1_minus_B0": _paired_diff(arm_res["B1"], arm_res["B0"]),
            "B2_minus_B1": _paired_diff(arm_res["B2"], arm_res["B1"]),
            "B3_minus_B0": _paired_diff(arm_res["B3"], arm_res["B0"]),
        }
        report["paired_diffs"][p_label] = diffs
        print(f"  Paired Neutral IC diffs [{p_label}]:")
        for dk, dv in diffs.items():
            print(
                f"    {dk:22s}: Δ={dv['delta_neutral_ic']:+.4f}  90%CI=[{dv['ci90'][0]:+.4f}, {dv['ci90'][1]:+.4f}]  "
                f"pos={dv['pct_dates_positive']:5.1f}%  [{dv['label']}]"
            )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved: {OUT_PATH}")

    # Log to trials.jsonl
    entry = {
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": "b0_b3_ablation",
        "configs_tried": 4,
        "notes": "Fixed-weight B0-B3 ablation (B0=12-1, B1=12-1+ON+QMJ, B2=0.5*B1+0.5*LGB, B3=0.5*B1+0.25*LGB+0.25*GRU), 5 seeds, embargo 84 bdays, real 20 bps TO",
        "primary_b3_minus_b2_2017_25": report["paired_diffs"]["2017-25"]["B3_minus_B2_PRIMARY"],
    }
    with TRIALS_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    print(f"Appended +4 configs to {TRIALS_PATH}")


if __name__ == "__main__":
    main()
