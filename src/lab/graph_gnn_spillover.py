"""Phase 2B — Inter-Company Knowledge Graph & GraphSAGE Spillover Evaluation.

Tests whether economic peer networks carry predictive information beyond a stock's
own `B3_News_25` signal under strict point-in-time causality (`<= t-1`):
  1. Correlation Peer Graph (`W_corr`): 252-day trailing return correlation (< dt),
     positive top-K=10 neighbors per stock, zero diagonal, row-normalized.
  2. Industry Peer Graph (`W_sic`): SIC-4 peers weighted 2.0, SIC-2-only peers 1.0,
     zero diagonal, row-normalized.
  3. 200-draw random-edge permutation placebo on `peer_news_corr` and `peer_mom_corr`.
  4. 5-seed PyTorch GraphSAGE (`Linear(15,24)->LN->ReLU->Dropout->Linear(24,1)`)
     trained strictly walk-forward (84-bday embargo) on `2019–2025` OOS dates.

Leaves all frozen `research-freeze-2027-v1` artifacts untouched.

Usage:
  .venv/bin/python -m src.lab.graph_gnn_spillover --oof-cache path/to/b3_news_oof.parquet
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
import torch.nn as nn

from src.audit.canonical_eval_all7 import _daily_nw_ff5m
from src.audit.canonical_pnl import run_canonical_daily_pnl
from src.lab.channel_a_full_study import EMBARGO_BDAYS, PANEL_PATH, PRICES_PATH
from src.lab.deney1_macro_placebo import _daily_ic
from src.lab.exploratory_b3_news_and_longonly import run_long_only_daily_pnl
from src.lab.ff_alpha_check import FF5_URL, MOM_URL, _download_and_parse_ff

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "artifacts" / "lab" / "graph_gnn_spillover_report.json"
SEEDS = (42, 43, 44, 45, 46)


def _row_normalize(w: np.ndarray) -> np.ndarray:
    np.fill_diagonal(w, 0.0)
    rs = w.sum(axis=1, keepdims=True)
    return np.divide(w, rs, out=np.zeros_like(w), where=rs > 1e-12)


def build_causal_corr_graph(
    daily_simple: pd.DataFrame,
    dt: pd.Timestamp,
    ciks: list[str],
    lookback: int = 252,
    top_k: int = 10,
) -> np.ndarray:
    """Build strictly causal (`< dt`) top-K positive return-correlation graph."""
    hist = daily_simple.loc[daily_simple.index < dt, ciks].tail(lookback)
    n = len(ciks)
    if len(hist) < 21 or n < 2:
        return np.zeros((n, n), dtype="float64")
    arr = hist.to_numpy(dtype="float64")
    # Fill NaNs with column means (or 0) for fast stable correlation
    col_means = np.nanmean(arr, axis=0)
    col_means = np.where(np.isfinite(col_means), col_means, 0.0)
    nan_mask = ~np.isfinite(arr)
    if nan_mask.any():
        arr = np.where(nan_mask, col_means, arr)
    arr = arr - arr.mean(axis=0, keepdims=True)
    std = arr.std(axis=0, keepdims=True)
    valid = (std > 1e-12).ravel()
    z = np.zeros_like(arr)
    z[:, valid] = arr[:, valid] / std[:, valid]
    corr = (z.T @ z) / float(max(len(arr), 1))
    corr = np.where(np.isfinite(corr), corr, 0.0)
    np.fill_diagonal(corr, 0.0)

    w = np.zeros((n, n), dtype="float64")
    k = min(top_k, n - 1)
    if k > 0:
        idx_top = np.argpartition(-corr, k, axis=1)[:, :k]
        rows = np.arange(n)[:, None]
        vals = np.maximum(corr[rows, idx_top], 0.0)
        w[rows, idx_top] = vals
    return _row_normalize(w)


def build_sic_graph(sic4: np.ndarray, sic2: np.ndarray) -> np.ndarray:
    """Build industry peer graph (SIC-4 = 2.0, SIC-2-only = 1.0, diagonal = 0.0)."""
    s4 = np.asarray(sic4, dtype=object)
    s2 = np.asarray(sic2, dtype=object)
    n = len(s4)
    w = np.zeros((n, n), dtype="float64")
    v4 = np.array([bool(x) and str(x) not in ("nan", "None", "") for x in s4])
    v2 = np.array([bool(x) and str(x) not in ("nan", "None", "") for x in s2])
    m2 = (s2[:, None] == s2[None, :]) & (v2[:, None] & v2[None, :])
    m4 = (s4[:, None] == s4[None, :]) & (v4[:, None] & v4[None, :])
    w[m2] = 1.0
    w[m4] = 2.0
    return _row_normalize(w)


class GraphSAGENet(nn.Module):
    def __init__(self, in_dim: int = 15, hidden_dim: int = 24, dropout: float = 0.25) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def train_predict_graphsage(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    seed: int = 42,
    epochs: int = 15,
    lr: float = 2e-3,
    weight_decay: float = 1e-2,
) -> np.ndarray:
    """Train a compact regularized GraphSAGE head deterministically for one seed."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    mu = np.nanmean(X_tr, axis=0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    sd = np.nanstd(X_tr, axis=0)
    sd = np.where(np.isfinite(sd) & (sd > 1e-8), sd, 1.0)

    Xtr_s = np.clip(np.where(np.isfinite(X_tr), (X_tr - mu) / sd, 0.0), -5.0, 5.0).astype("float32")
    Xva_s = np.clip(np.where(np.isfinite(X_va), (X_va - mu) / sd, 0.0), -5.0, 5.0).astype("float32")
    ytr_s = np.where(np.isfinite(y_tr), y_tr, 0.0).astype("float32")

    model = GraphSAGENet(in_dim=Xtr_s.shape[1], hidden_dim=24, dropout=0.25)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.HuberLoss(delta=0.2)

    xt = torch.from_numpy(Xtr_s)
    yt = torch.from_numpy(ytr_s)
    n = len(xt)
    bs = 512

    model.train()
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        perm = rng.permutation(n)
        for start in range(0, n, bs):
            idx = perm[start : start + bs]
            opt.zero_grad()
            pred = model(xt[idx])
            loss = loss_fn(pred, yt[idx])
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        preds = model(torch.from_numpy(Xva_s)).numpy().astype("float64")
    return preds


def _load_metadata(out: pd.DataFrame, daily_simple: pd.DataFrame) -> pd.DataFrame:
    out = out.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.normalize()
    out["cik"] = out["cik"].astype(str)

    panel_meta = pd.read_parquet(PANEL_PATH, columns=["date", "cik", "sic", "sic_2digit"])
    panel_meta["date"] = pd.to_datetime(panel_meta["date"]).dt.normalize()
    panel_meta["cik"] = panel_meta["cik"].astype(str)
    panel_meta["sic4"] = panel_meta["sic"].astype(str).str[:4]
    out = out.merge(panel_meta[["date", "cik", "sic4", "sic_2digit"]], on=["date", "cik"], how="left")

    valid_dates = sorted(out["date"].unique())
    ret_lag = daily_simple.shift(1)
    vol_df = ret_lag.rolling(63, min_periods=21).std() * np.sqrt(252.0)
    vol_sub = vol_df.reindex(valid_dates).stack(future_stack=True).reset_index()
    vol_sub.columns = ["date", "cik", "tech_vol_63d"]
    vol_sub["cik"] = vol_sub["cik"].astype(str)
    out = out.merge(vol_sub, on=["date", "cik"], how="left")

    mkt = ret_lag.mean(axis=1)
    mkt_var = mkt.rolling(63, min_periods=21).var()
    beta_df = ret_lag.rolling(63, min_periods=21).cov(mkt).div(mkt_var.replace(0.0, np.nan), axis=0).clip(-1.0, 4.0)
    beta_sub = beta_df.reindex(valid_dates).stack(future_stack=True).reset_index()
    beta_sub.columns = ["date", "cik", "alpha_beta_63d"]
    beta_sub["cik"] = beta_sub["cik"].astype(str)
    out = out.merge(beta_sub, on=["date", "cik"], how="left")
    return out


def _eval_table(
    df: pd.DataFrame,
    arms: list[tuple[str, str]],
    daily_simple: pd.DataFrame,
    ff_idx: pd.DataFrame,
    title: str,
) -> dict[str, Any]:
    n_dates = int(df["date"].nunique())
    mn: dict[str, dict[str, float]] = {}
    print(f"\n=== {title} — MARKET-NEUTRAL L/S ({n_dates} dates, netted) ===")
    print(f"{'Config':<28} | {'RawIC':>7} | {'NeutIC':>7} | {'Net20%':>7} | {'Net50%':>7} | {'CAGR%':>6} | {'Sh':>5} | {'MDD%':>7} | {'TO%/y':>5} | {'FF5+M α (t21)':>15}")
    print("-" * 121)
    for lbl, col in arms:
        ric = float(_daily_ic(df, col, neutral=False).mean())
        nic = float(_daily_ic(df, col, neutral=True).mean())
        r20 = run_canonical_daily_pnl(df, col, daily_simple, cost_bps=20.0, netted=True)
        r50 = run_canonical_daily_pnl(df, col, daily_simple, cost_bps=50.0, netted=True)
        ff21 = _daily_nw_ff5m(r20.daily_net, ff_idx, lags=21)
        s = r20.summary
        mn[lbl] = {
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
            f"{lbl:<28} | {ric:>+7.4f} | {nic:>+7.4f} | {s['cum_net_pct']:>+6.2f}% | "
            f"{r50.summary['cum_net_pct']:>+6.2f}% | {s['cagr_net_pct']:>+5.2f}% | "
            f"{s['daily_ann_sharpe_net']:>+5.2f} | {s['max_dd_net_pct']:>+6.2f}% | "
            f"{s['ann_oneway_turnover_pct']:>5.1f} | {ff21['alpha_ann_pct']:>+5.2f}% ({ff21['nw_t']:>+5.2f})"
        )

    lo: dict[str, dict[str, float]] = {}
    print(f"\n=== {title} — LONG-ONLY TOP 20% ({n_dates} dates, netted 20 bps) ===")
    print(f"{'Config':<28} | {'Cum%':>8} | {'CAGR%':>6} | {'Vol%':>5} | {'Sh':>5} | {'MDD%':>7} | {'TO%/y':>6}")
    print("-" * 82)
    ew = run_long_only_daily_pnl(df, arms[0][1], daily_simple, top_q=1.0, cost_bps=20.0, equal_all=True)
    lo["equal_weight_291"] = ew
    print(
        f"{'Equal-Weight All 291':<28} | {ew['cum_pct']:>+7.1f}% | {ew['cagr_pct']:>+5.2f}% | "
        f"{ew['vol_pct']:>4.1f}% | {ew['sharpe']:>+5.2f} | {ew['mdd_pct']:>+6.1f}% | {ew['to_pct']:>5.1f}%"
    )
    for lbl, col in arms:
        r = run_long_only_daily_pnl(df, col, daily_simple, top_q=0.20, cost_bps=20.0, equal_all=False)
        lo[lbl] = r
        print(
            f"{lbl:<28} | {r['cum_pct']:>+7.1f}% | {r['cagr_pct']:>+5.2f}% | "
            f"{r['vol_pct']:>4.1f}% | {r['sharpe']:>+5.2f} | {r['mdd_pct']:>+6.1f}% | {r['to_pct']:>5.1f}%"
        )
    return {"market_neutral_ls": mn, "long_only_top20": lo}


def _rank_ic_from_arrays(pred: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(pred) & np.isfinite(y)
    if ok.sum() < 20:
        return 0.0
    rp = pd.Series(pred[ok]).rank().to_numpy(dtype="float64", copy=True)
    ry = pd.Series(y[ok]).rank().to_numpy(dtype="float64", copy=True)
    rp = rp - rp.mean()
    ry = ry - ry.mean()
    denom = float(np.sqrt(np.sum(rp * rp) * np.sum(ry * ry)))
    return float(np.sum(rp * ry) / denom) if denom > 0 else 0.0


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 2B Inter-Company Graph & GraphSAGE spillover evaluation.")
    ap.add_argument("--oof-cache", type=Path, required=True)
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--lookback", type=int, default=252)
    ap.add_argument("--n-perm", type=int, default=200)
    args = ap.parse_args()

    t0 = time.monotonic()
    torch.set_num_threads(4)
    px = pd.read_parquet(PRICES_PATH, columns=["date", "cik", "adj_close"])
    px["date"] = pd.to_datetime(px["date"]).dt.normalize()
    px["cik"] = px["cik"].astype(str)
    piv = px.pivot(index="date", columns="cik", values="adj_close").sort_index()
    daily_simple = piv.pct_change(fill_method=None)

    ff5 = _download_and_parse_ff(FF5_URL, "ff5_daily.zip", ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"])
    mom = _download_and_parse_ff(MOM_URL, "mom_daily.zip", ["Mom"])
    ff_idx = ff5.merge(mom, on="date", how="inner").set_index("date").sort_index()

    oof = pd.read_parquet(args.oof_cache)
    df = _load_metadata(oof, daily_simple).sort_values(["date", "cik"]).reset_index(drop=True)

    # Rank-scale raw LGB & GRU per date to [-1, +1] for node feature symmetry
    for raw_c, q_c in [("p_lgb", "p_lgb_q"), ("p_gru", "p_gru_q")]:
        df[q_c] = (2.0 * df.groupby("date")[raw_c].rank(pct=True, method="average") - 1.0).fillna(0.0)
    df["y_date_rank"] = df.groupby("date")["y_raw"].rank(pct=True, method="average") - 0.5

    node_cols = ["B0", "B1", "p_lgb_q", "p_gru_q", "Ex99_ortho"]
    n_rows = len(df)
    X_gnn = np.zeros((n_rows, len(node_cols) * 3), dtype="float64")
    peer_news_corr = np.zeros(n_rows, dtype="float64")
    peer_mom_corr = np.zeros(n_rows, dtype="float64")
    peer_news_sic = np.zeros(n_rows, dtype="float64")
    peer_b3_corr = np.zeros(n_rows, dtype="float64")

    # Save date graphs for permutation placebo
    date_payloads: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    print(f"Building causal W_corr (lb={args.lookback}, K={args.top_k}) and W_sic graphs across {df['date'].nunique()} dates...", flush=True)
    for dt, grp in df.groupby("date", sort=True):
        idx = grp.index.to_numpy()
        ciks = grp["cik"].astype(str).tolist()
        W_corr = build_causal_corr_graph(daily_simple, dt, ciks, lookback=args.lookback, top_k=args.top_k)
        W_sic = build_sic_graph(grp["sic4"].to_numpy(), grp["sic_2digit"].to_numpy())
        X_own = grp[node_cols].fillna(0.0).to_numpy(dtype="float64")
        X_corr = W_corr @ X_own
        X_sic = W_sic @ X_own

        X_gnn[idx] = np.hstack([X_own, X_corr, X_sic])
        peer_mom_corr[idx] = X_corr[:, 0]
        peer_news_corr[idx] = X_corr[:, 4]
        peer_news_sic[idx] = X_sic[:, 4]
        peer_b3_corr[idx] = W_corr @ grp["B3_News_25"].fillna(0.0).to_numpy(dtype="float64")
        date_payloads.append((W_corr, X_own[:, 0], X_own[:, 4], grp["y_raw"].to_numpy(dtype="float64")))

    df["peer_mom_corr"] = peer_mom_corr
    df["peer_news_corr"] = peer_news_corr
    df["peer_news_sic"] = peer_news_sic
    df["peer_b3_corr"] = peer_b3_corr

    def qr(col: str) -> pd.Series:
        return (2.0 * df.groupby("date")[col].rank(pct=True, method="average") - 1.0).fillna(0.0)

    df["B3N_pNews15"] = 0.85 * df["B3_News_25"] + 0.15 * qr("peer_news_corr")
    df["B3N_pMom15"] = 0.85 * df["B3_News_25"] + 0.15 * qr("peer_mom_corr")
    df["B3N_pB315"] = 0.85 * df["B3_News_25"] + 0.15 * qr("peer_b3_corr")

    # 200-draw random-edge permutation placebo on peer_news_corr and peer_mom_corr
    real_news_ic = float(np.mean([_rank_ic_from_arrays(w @ x_news, y) for w, _, x_news, y in date_payloads]))
    real_mom_ic = float(np.mean([_rank_ic_from_arrays(w @ x_mom, y) for w, x_mom, _, y in date_payloads]))
    rng = np.random.default_rng(123)
    perm_news_ics = []
    perm_mom_ics = []
    for _ in range(args.n_perm):
        n_ics = []
        m_ics = []
        for w, x_mom, x_news, y in date_payloads:
            perm = rng.permutation(len(y))
            n_ics.append(_rank_ic_from_arrays(w @ x_news[perm], y))
            m_ics.append(_rank_ic_from_arrays(w @ x_mom[perm], y))
        perm_news_ics.append(float(np.mean(n_ics)))
        perm_mom_ics.append(float(np.mean(m_ics)))
    p_news = float((np.sum(np.asarray(perm_news_ics) >= real_news_ic) + 1) / (args.n_perm + 1))
    p_mom = float((np.sum(np.asarray(perm_mom_ics) >= real_mom_ic) + 1) / (args.n_perm + 1))

    print(f"\n=== EDGE-SHUFFLE PLACEBO ({args.n_perm} draws, raw Spearman IC) ===")
    print(f"  peer_news_corr: real={real_news_ic:+.4f} vs null_mean={np.mean(perm_news_ics):+.4f}  p={p_news:.4f}")
    print(f"  peer_mom_corr : real={real_mom_ic:+.4f} vs null_mean={np.mean(perm_mom_ics):+.4f}  p={p_mom:.4f}")

    # Full 102-date evaluation of zero-parameter graph diffusion signals
    full_arms = [
        ("B3_News_25 (baseline)", "B3_News_25"),
        ("peer_news_corr (alone)", "peer_news_corr"),
        ("peer_mom_corr (alone)", "peer_mom_corr"),
        ("peer_news_sic (alone)", "peer_news_sic"),
        ("B3_News_25 + 15% pNews", "B3N_pNews15"),
        ("B3_News_25 + 15% pMom", "B3N_pMom15"),
        ("B3_News_25 + 15% pB3", "B3N_pB315"),
    ]
    res_full = _eval_table(df, full_arms, daily_simple, ff_idx, "PHASE 2B DIFFUSION (2017–2025)")

    # Walk-forward 5-seed GraphSAGE (expanding splits starting 2019-01-01, 84-bday embargo)
    print("\nTraining 5-seed GraphSAGE walk-forward (2019–2025 OOS, 84-bday embargo)...", flush=True)
    y_rank_all = df["y_date_rank"].to_numpy(dtype="float64")
    gnn_parts = []
    for yr in range(2019, 2026):
        te_start = pd.Timestamp(f"{yr}-01-01")
        tr_cut = pd.Timestamp(np.busday_offset(te_start.date(), -EMBARGO_BDAYS, roll="backward"))
        tr_idx = df.index[df["date"] <= tr_cut].to_numpy()
        va_idx = df.index[df["date"].dt.year == yr].to_numpy()
        if len(tr_idx) < 500 or len(va_idx) == 0:
            continue
        p_avg = np.zeros(len(va_idx), dtype="float64")
        for s in SEEDS:
            p_avg += train_predict_graphsage(X_gnn[tr_idx], y_rank_all[tr_idx], X_gnn[va_idx], seed=s)
        p_avg /= float(len(SEEDS))
        sub = df.iloc[va_idx].copy()
        sub["graphsage"] = p_avg
        gnn_parts.append(sub)
        print(f"  year {yr}: tr={len(tr_idx)}, va={len(va_idx)}", flush=True)

    df_gnn = pd.concat(gnn_parts, ignore_index=True)
    df_gnn["graphsage_q"] = (2.0 * df_gnn.groupby("date")["graphsage"].rank(pct=True, method="average") - 1.0).fillna(0.0)
    df_gnn["B3N_GNN25"] = 0.75 * df_gnn["B3_News_25"] + 0.25 * df_gnn["graphsage_q"]
    gnn_arms = [
        ("B3_News_25 (2019-25)", "B3_News_25"),
        ("GraphSAGE_5seed (alone)", "graphsage_q"),
        ("B3_News_25 + 25% GNN", "B3N_GNN25"),
    ]
    res_gnn = _eval_table(df_gnn, gnn_arms, daily_simple, ff_idx, "PHASE 2B GRAPHSAGE OOS (2019–2025)")

    payload = {
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "status": "EXPLORATORY_V2_PHASE2B",
        "frozen_baseline_untouched": "research-freeze-2027-v1",
        "graph_params": {"lookback": args.lookback, "top_k": args.top_k, "n_perm": args.n_perm},
        "edge_shuffle_placebo": {
            "peer_news_corr": {"real_ic": round(real_news_ic, 4), "null_mean_ic": round(float(np.mean(perm_news_ics)), 4), "p_value": round(p_news, 4)},
            "peer_mom_corr": {"real_ic": round(real_mom_ic, 4), "null_mean_ic": round(float(np.mean(perm_mom_ics)), 4), "p_value": round(p_mom, 4)},
        },
        "diffusion_2017_2025": res_full,
        "graphsage_oos_2019_2025": res_gnn,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved: {OUT_PATH} (elapsed={time.monotonic() - t0:.1f}s)")


if __name__ == "__main__":
    main()
