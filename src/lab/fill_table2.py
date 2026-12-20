"""Fill all missing cells in Table 2 (Beta / Vol / Sector-Neutral IC comparison).

Strictly computes every cell with real, complete data (zero silent forward-fill
of missing 2026 fundamentals or macro):
  - ``2012-2016``: already computed for untrained baselines (no prior train for ML).
  - ``2017-2022``: exact dev values (recomputes Arm 1 on F1-F3 only so it matches
    the exact 2017-2022 window of every other row).
  - ``2023-2025``: fills LGB T+M (10s), GRU 60g+F+M (5s), XGB T+M (10s),
    LSTM 60g+M (5s) with strict pre-2023 training (>= 84 bday purge gap).
  - ``2026``: fills 12-1 Momentum (and re-reads verified Arm 1 / Arm 2 from
    deney2_2026_v3_eval/report.json without re-running 2026 ML).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.lab.alpha_v3 import ALPHA_TECH_COLS, _build_tree, _make_target
from src.lab.daily_seq import _fit_ctx_scale, _train_predict as _train_predict_daily_seq
from src.lab.deney1_macro_placebo import _daily_ic
from src.lab.ear_falsification import EAR_COLS, _build_ear_features, _load_item_202_events
from src.lab.features import (
    PRICES_PATH,
    TECHNICAL_RAW_COLS,
    compute_technical_features_for_issuer,
    load_lab_dataset,
    select_feature_columns,
)
from src.lab.runner import LAB_ARTIFACTS, _fit_preprocess, make_purged_splits
from src.lab.verify_alpha_v3 import _add_causal_alpha_features_full, _build_daily_windows_full

ROOT = Path(__file__).resolve().parents[2]
OHLCV_PATH = ROOT / "data" / "interim" / "ohlcv_full.parquet"
QUOTES_2026_PATH = ROOT / "data" / "interim" / "prospective_2026_v1" / "quotes.parquet"
PANEL_PATH = ROOT / "data" / "processed" / "panel_full.parquet"

HORIZON = 63
TREE_SEEDS = (42, 102, 202, 302, 402, 502, 602, 702, 802, 902)
SEQ_SEEDS = (42, 102, 202, 302, 402)


def _eval_tree_23_25(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cols: list[str],
    kind: str,
    target_mode: str,
) -> tuple[float, float]:
    X_tr, X_te = _fit_preprocess(
        train_df[cols].to_numpy(dtype="float64"),
        test_df[cols].to_numpy(dtype="float64"),
        scale=False,
    )
    y_tr = _make_target(train_df, target_mode)
    preds = np.zeros(len(test_df), dtype="float64")
    for s in TREE_SEEDS:
        m = _build_tree(kind, s)
        m.fit(X_tr, y_tr)
        preds += m.predict(X_te)
    preds /= float(len(TREE_SEEDS))
    sub = test_df[["date", "cik", "sic_2digit", "alpha_beta_63d", "tech_vol_63d"]].copy()
    sub["y_raw"] = test_df["lab_target_raw"].to_numpy(dtype="float64")
    sub["y_pred"] = preds
    n_ic = float(_daily_ic(sub, "y_pred", neutral=True).mean())
    r_ic = float(_daily_ic(sub, "y_pred", neutral=False).mean())
    return n_ic, r_ic


def _eval_seq_23_25(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    X_seq_tr: np.ndarray,
    X_seq_te: np.ndarray,
    cell: str,
    ctx_blocks: tuple[str, ...],
    target_mode: str,
) -> tuple[float, float]:
    ctx_cols = select_feature_columns(ctx_blocks)
    c_tr, c_te = _fit_ctx_scale(
        train_df[ctx_cols].to_numpy(dtype="float64"),
        test_df[ctx_cols].to_numpy(dtype="float64"),
    )
    y_tr = _make_target(train_df, target_mode)
    preds = np.zeros(len(test_df), dtype="float64")
    for s in SEQ_SEEDS:
        preds += _train_predict_daily_seq(cell, X_seq_tr, X_seq_te, y_tr, c_tr, c_te, seed=s)
    preds /= float(len(SEQ_SEEDS))
    sub = test_df[["date", "cik", "sic_2digit", "alpha_beta_63d", "tech_vol_63d"]].copy()
    sub["y_raw"] = test_df["lab_target_raw"].to_numpy(dtype="float64")
    sub["y_pred"] = preds
    n_ic = float(_daily_ic(sub, "y_pred", neutral=True).mean())
    r_ic = float(_daily_ic(sub, "y_pred", neutral=False).mean())
    return n_ic, r_ic


def _compute_2026_mom12_1_neutral_ic() -> tuple[float, float]:
    panel = pd.read_parquet(PANEL_PATH, columns=["date", "cik", "ticker", "sic_2digit"])
    panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
    panel["cik"] = panel["cik"].astype(str)
    meta_sic = panel.sort_values("date").groupby("cik", as_index=False).last()[["cik", "ticker", "sic_2digit"]]
    tk2c = dict(zip(meta_sic["ticker"], meta_sic["cik"]))

    p_hist = pd.read_parquet(PRICES_PATH, columns=["date", "cik", "adj_close"])
    p_hist["date"] = pd.to_datetime(p_hist["date"]).dt.normalize()
    p_hist["cik"] = p_hist["cik"].astype(str)
    p_hist = p_hist[p_hist["date"] < "2026-01-01"]

    q26 = pd.read_parquet(QUOTES_2026_PATH, columns=["date", "ticker", "adj_close"])
    q26["date"] = pd.to_datetime(q26["date"]).dt.normalize()
    q26["cik"] = q26["ticker"].map(tk2c)
    q26 = q26.dropna(subset=["cik"])[["date", "cik", "adj_close"]]
    q26["cik"] = q26["cik"].astype(str)
    q26 = q26[q26["date"] >= "2026-01-01"]

    pa = pd.concat([p_hist, q26], ignore_index=True).sort_values(["cik", "date"]).drop_duplicates(["cik", "date"], keep="last").reset_index(drop=True)
    cal = np.sort(pa["date"].unique())
    d2i = {pd.Timestamp(d): i for i, d in enumerate(cal)}
    idx = d2i[sorted(panel["date"].unique())[-1]]
    dates_2026 = []
    while idx + 21 < len(cal):
        idx += 21
        dn = pd.Timestamp(cal[idx])
        if dn >= pd.Timestamp("2026-01-01") and idx + HORIZON < len(cal):
            dates_2026.append(dn)

    date_set = set(dates_2026)
    pa["adj_c"] = pd.to_numeric(pa["adj_close"], errors="coerce").where(lambda s: s > 0, np.nan)
    pa["log_p"] = np.log(pa["adj_c"])
    pa["lr"] = pa.groupby("cik")["log_p"].diff().clip(-0.3, 0.3)
    pa = pa.merge(pa.groupby("date")["lr"].mean().rename("mkt_lr"), on="date", how="left")

    parts = []
    for _cik, grp in pa.groupby("cik", sort=False):
        g = grp.sort_values("date").reset_index(drop=True)
        lr = g["lr"].shift(1)
        mlr = g["mkt_lr"].shift(1)
        lp = g["log_p"].shift(1)
        var_m63 = mlr.rolling(63, min_periods=42).var().replace(0.0, np.nan)
        g["alpha_beta_63d"] = (lr.rolling(63, min_periods=42).cov(mlr) / var_m63).clip(-2.0, 4.0)
        g["tech_vol_63d"] = lr.rolling(63, min_periods=21).std() * np.sqrt(252.0)
        g["tech_mom_12_1"] = (lp - lp.shift(252)) - (lp - lp.shift(21))
        parts.append(g[g["date"].isin(date_set)][["date", "cik", "alpha_beta_63d", "tech_vol_63d", "tech_mom_12_1"]])

    df26 = pd.concat(parts, ignore_index=True).merge(meta_sic, on="cik", how="left")
    adj_pivot = pa.pivot(index="date", columns="cik", values="adj_close")
    ret_map = {}
    for d in dates_2026:
        td = pd.Timestamp(cal[d2i[d] + HORIZON])
        p0, p1 = adj_pivot.loc[d], adj_pivot.loc[td]
        ret_map[d] = np.log((p1 / p0).where((p0 > 0) & (p1 > 0)))
    df26["y_raw"] = [float(ret_map[d].get(c, np.nan)) for d, c in zip(df26["date"], df26["cik"])]
    df26["sig"] = df26["tech_mom_12_1"].fillna(0.0)
    df26 = df26[np.isfinite(df26["y_raw"])].copy()
    return float(_daily_ic(df26, "sig", neutral=True).mean()), float(_daily_ic(df26, "sig", neutral=False).mean())


def main() -> None:
    torch.set_num_threads(8)
    print("Loading full 2012-2025 dataset for missing Table 2 cells...")
    base_df = load_lab_dataset(horizon=HORIZON, max_date=None)
    df = _add_causal_alpha_features_full(base_df)

    # Full-archive EAR for exact Arm 1 2017-2022 F1-F3 average
    ohlcv = pd.read_parquet(OHLCV_PATH, columns=["date", "cik", "adj_close"])
    ohlcv["date"] = pd.to_datetime(ohlcv["date"]).dt.normalize()
    ohlcv["cik"] = ohlcv["cik"].astype(str)
    ohlcv = ohlcv.sort_values(["cik", "date"])
    ohlcv["adj_c"] = pd.to_numeric(ohlcv["adj_close"], errors="coerce").where(lambda s: s > 0, np.nan)
    ohlcv["lp"] = np.log(ohlcv["adj_c"])
    ohlcv["lr"] = ohlcv.groupby("cik")["lp"].diff().clip(-0.3, 0.3)
    ohlcv = ohlcv.merge(ohlcv.groupby("date")["lr"].mean().rename("mkt_lr"), on="date", how="left")
    ohlcv["abn_lr"] = (ohlcv["lr"] - ohlcv["mkt_lr"]).fillna(0.0)
    pmap = {
        str(cik).zfill(10): (
            grp["date"].dt.as_unit("ns").astype("int64").to_numpy(),
            np.concatenate([[0.0], np.cumsum(grp["abn_lr"].to_numpy(dtype="float64"))]),
        )
        for cik, grp in ohlcv.groupby("cik", sort=False)
    }
    ear_df = _build_ear_features(df, pmap, _load_item_202_events(), shift_days=0)
    df = pd.concat([df, ear_df[EAR_COLS]], axis=1)

    cutoff_ts = pd.Timestamp("2023-01-01")
    test_df = df[df["date"] >= cutoff_ts].copy().sort_values(["date", "cik"]).reset_index(drop=True)
    first_23 = test_df["date"].min()
    f_cutoff = pd.Timestamp(np.busday_offset(first_23.date(), -84, roll="backward"))
    train_df = df[
        (df["date"] <= f_cutoff) & (df["lab_target_date"] < cutoff_ts)
    ].copy().sort_values(["date", "cik"]).reset_index(drop=True)

    cols_tma = select_feature_columns(("technical", "macro")) + ALPHA_TECH_COLS
    print("Filling 2023-2025 for LGB T+M (10s) and XGB T+M (10s)...")
    lgb_tm_23, _ = _eval_tree_23_25(train_df, test_df, cols_tma, "lgb", "vol_scaled")
    xgb_tm_23, _ = _eval_tree_23_25(train_df, test_df, cols_tma, "xgb", "date_rank")

    print("Filling 2023-2025 for GRU 60g+F+M (5s) and LSTM 60g+M (5s)...")
    X_seq_tr = _build_daily_windows_full(train_df, seq_len=60)
    X_seq_te = _build_daily_windows_full(test_df, seq_len=60)
    gru_23, _ = _eval_seq_23_25(train_df, test_df, X_seq_tr, X_seq_te, "gru", ("fundamental", "macro"), "date_rank")
    lstm_23, _ = _eval_seq_23_25(train_df, test_df, X_seq_tr, X_seq_te, "lstm", ("macro",), "date_rank")

    print("Filling 2026 for 12-1 Momentum...")
    mom_26_n, mom_26_r = _compute_2026_mom12_1_neutral_ic()

    # Load verified existing values
    d12_16 = json.loads((LAB_ARTIFACTS / "diag_2012_2016_untrained.json").read_text())["signals"]
    d1 = json.loads((LAB_ARTIFACTS / "deney1_report.json").read_text())
    ear_r = json.loads((LAB_ARTIFACTS / "ear_full_archive_report.json").read_text())
    ev26 = json.loads((LAB_ARTIFACTS / "deney2_2026_v3_eval" / "report.json").read_text())
    d3 = json.loads((LAB_ARTIFACTS / "deney3_report.json").read_text())["baselines"]

    arm1_17_22 = float(np.mean([ear_r["scores"]["+ EAR REAL (ET PIT)"][k] for k in ("F1", "F2", "F3")]))
    b17_22 = {b["baseline"]: b["neut_ic"] for b in d1["baselines"]}
    b23_25 = {b["name"]: b["2023-25"] for b in d3}
    a17_22 = {a["arm"]: a["ens_neut_ic"] for a in d1["arms"]}

    table = [
        {"candidate": "12-1 Momentum (0 param)", "2012-16": d12_16["12-1 Momentum"]["neut_ic"], "2017-22": b17_22["12-1 Momentum"], "2023-25": b23_25["12-1 Momentum"], "2026": mom_26_n},
        {"candidate": "Arm 2: Mom+Rev+LowVol (0 param)", "2012-16": d12_16["Arm 2 (Mom+Rev+LowVol)"]["neut_ic"], "2017-22": b17_22["Equal Blend (Mom+Rev+LowVol)"], "2023-25": b23_25["Mom+Rev+LowVol Blend"], "2026": ev26["arm2_neutral_ic"]},
        {"candidate": "LGB T+M (vol_scaled, 10s)", "2012-16": None, "2017-22": a17_22["LGB T+M real (10 seeds)"], "2023-25": lgb_tm_23, "2026": None},
        {"candidate": "GRU 60g+F+M (date_rank, 5s)", "2012-16": None, "2017-22": a17_22["GRU 60g+F+M real (5 seeds)"], "2023-25": gru_23, "2026": None},
        {"candidate": "LGB T+Alpha+EAR (Arm 1, 10s)", "2012-16": None, "2017-22": arm1_17_22, "2023-25": ear_r["scores"]["+ EAR REAL (ET PIT)"]["2023-25"], "2026": ev26["arm1_neutral_ic"]},
        {"candidate": "XGB T+M (date_rank, 10s)", "2012-16": None, "2017-22": a17_22["XGB T+M real (10 seeds)"], "2023-25": xgb_tm_23, "2026": None},
        {"candidate": "LSTM 60g+M (date_rank, 5s)", "2012-16": None, "2017-22": a17_22["LSTM 60g+M real (5 seeds)"], "2023-25": lstm_23, "2026": None},
    ]

    print("\n=== FULL TABLE 2: BETA / VOL / SECTOR-NEUTRAL IC (2012-2026) ===")
    fmt = lambda v: "   —   " if v is None else f"{v:+.4f}"
    print(f"{'Aday':33s} | {'2012-16':>7s} | {'2017-22':>7s} | {'2023-25':>7s} | {'2026':>7s}")
    print("-" * 74)
    for r in table:
        print(f"{r['candidate']:33s} | {fmt(r['2012-16']):>7s} | {fmt(r['2017-22']):>7s} | {fmt(r['2023-25']):>7s} | {fmt(r['2026']):>7s}")

    out_path = LAB_ARTIFACTS / "table2_complete_neutral_ic.json"
    out_path.write_text(
        json.dumps(
            {
                "executed_at_utc": datetime.now(timezone.utc).isoformat(),
                "table": table,
                "notes": {
                    "2012-16_ML": "Eğitim geçmişi yok (panel 2012-01-03'te başlıyor).",
                    "2026_macro_or_fundamental_ML": "2026 için tam panel_full/macro_daily uzatması bulunmadığından sessiz dolgu yapılmadı; '—' bırakıldı.",
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
