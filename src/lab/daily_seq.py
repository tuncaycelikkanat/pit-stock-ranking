"""Daily 60-trading-session sequential benchmark (RNN, GRU, LSTM) with optional F/M fusion.

Uses exact daily ``adj_close`` prices from ``data/interim/prices_full.parquet``.
For each forecast date ``t`` and issuer ``cik``, extracts the strictly causal
60-session window ending at ``t - 1`` with 3 scale-free daily channels:
  1. daily log return
  2. cumulative log price path relative to day t - 1
  3. 10-day rolling daily volatility

Optionally concatenates the same-date PIT Macro (or Fundamental + Macro)
context vector to the recurrent final hidden state before prediction.
Evaluated on the exact same 2017-2022 purged walk-forward folds (63d horizon,
69 dates, 20,079 OOF rows).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import RobustScaler
from torch.utils.data import DataLoader, TensorDataset

from src.lab.features import (
    DEFAULT_DEV_CUTOFF,
    PRICES_PATH,
    load_lab_dataset,
    select_feature_columns,
)
from src.lab.runner import (
    LAB_ARTIFACTS,
    compute_date_demeaned_r2,
    compute_decile_ls_portfolio,
    daily_rank_ic_series,
    make_purged_splits,
)

HORIZON = 63
SEQ_LEN = 60
HIDDEN = 24
EPOCHS = 8
BATCH_SIZE = 512
LR = 1.5e-3
SEEDS = (42, 102)


class DailySeqFusionModel(nn.Module):
    def __init__(
        self,
        cell_type: str,
        seq_dim: int,
        ctx_dim: int = 0,
        hidden_dim: int = HIDDEN,
    ) -> None:
        super().__init__()
        if cell_type == "rnn":
            self.seq = nn.RNN(seq_dim, hidden_dim, num_layers=1, batch_first=True)
        elif cell_type == "gru":
            self.seq = nn.GRU(seq_dim, hidden_dim, num_layers=1, batch_first=True)
        elif cell_type == "lstm":
            self.seq = nn.LSTM(seq_dim, hidden_dim, num_layers=1, batch_first=True)
        else:
            raise ValueError(f"Unknown cell_type: {cell_type}")
        in_head = hidden_dim + ctx_dim
        self.head = nn.Sequential(
            nn.LayerNorm(in_head),
            nn.Linear(in_head, 24),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(24, 1),
        )
        self.ctx_dim = ctx_dim

    def forward(self, x_seq: torch.Tensor, x_ctx: torch.Tensor | None = None) -> torch.Tensor:
        out, _ = self.seq(x_seq)
        h = out[:, -1, :]
        if self.ctx_dim > 0 and x_ctx is not None:
            h = torch.cat([h, x_ctx], dim=-1)
        return self.head(h).squeeze(-1)


def _build_daily_windows(df: pd.DataFrame, seq_len: int = SEQ_LEN) -> np.ndarray:
    """Build strictly causal (N, seq_len, 3) daily price arrays aligned to ``df``."""
    prices = pd.read_parquet(PRICES_PATH, columns=["date", "cik", "adj_close"])
    prices["date"] = pd.to_datetime(prices["date"]).dt.normalize()
    prices["cik"] = prices["cik"].astype(str)
    prices = prices[prices["date"] < pd.Timestamp(DEFAULT_DEV_CUTOFF)].sort_values(["cik", "date"])

    # Pre-index daily arrays per cik
    per_cik: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for cik, grp in prices.groupby("cik", sort=False):
        dts = grp["date"].to_numpy()
        adj = pd.to_numeric(grp["adj_close"], errors="coerce").to_numpy(dtype="float64")
        adj = np.where(adj > 0.0, adj, np.nan)
        log_p = np.log(adj)
        lr = np.zeros_like(log_p)
        lr[1:] = np.clip(log_p[1:] - log_p[:-1], -0.3, 0.3)
        lr[~np.isfinite(lr)] = 0.0
        vol10 = (
            pd.Series(lr)
            .rolling(10, min_periods=5)
            .std()
            .fillna(0.0)
            .to_numpy(dtype="float64")
        )
        per_cik[str(cik)] = (dts, log_p, lr, vol10)

    n = len(df)
    X_seq = np.zeros((n, seq_len, 3), dtype="float32")
    df_dates = df["date"].to_numpy()
    df_ciks = df["cik"].astype(str).to_numpy()

    for i in range(n):
        pack = per_cik.get(df_ciks[i])
        if pack is None:
            continue
        dts, log_p, lr, vol10 = pack
        # Strictly BEFORE forecast date t -> searchsorted('left') gives index of t,
        # so valid history ends at end_idx - 1 (<= t - 1).
        end_idx = int(np.searchsorted(dts, df_dates[i], side="left"))
        if end_idx <= 0:
            continue
        start_idx = max(0, end_idx - seq_len)
        w_lr = lr[start_idx:end_idx]
        w_lp = log_p[start_idx:end_idx]
        w_vol = vol10[start_idx:end_idx]

        # Normalize trajectory relative to last observed close (t - 1)
        anchor = w_lp[-1] if np.isfinite(w_lp[-1]) else 0.0
        w_rel = np.where(np.isfinite(w_lp), np.clip(w_lp - anchor, -2.0, 2.0), 0.0)

        length = len(w_lr)
        # Right-align into X_seq[i] (left-pad with zeros if shorter than seq_len)
        offset = seq_len - length
        X_seq[i, offset:, 0] = w_lr.astype("float32") * 20.0   # scale ~O(1)
        X_seq[i, offset:, 1] = w_rel.astype("float32") * 5.0   # scale ~O(1)
        X_seq[i, offset:, 2] = w_vol.astype("float32") * 30.0  # scale ~O(1)

    return X_seq


def _fit_ctx_scale(X_tr: np.ndarray, X_va: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tr = X_tr.astype("float64", copy=True)
    va = X_va.astype("float64", copy=True)
    tr[~np.isfinite(tr)] = np.nan
    va[~np.isfinite(va)] = np.nan
    for j in range(tr.shape[1]):
        ok = np.isfinite(tr[:, j])
        if ok.any():
            vals = tr[ok, j]
            lo, hi = np.quantile(vals, [0.01, 0.99])
            med = float(np.median(vals))
            tr[:, j] = np.clip(tr[:, j], lo, hi)
            va[:, j] = np.clip(va[:, j], lo, hi)
            tr[~np.isfinite(tr[:, j]), j] = med
            va[~np.isfinite(va[:, j]), j] = med
        else:
            tr[:, j] = 0.0
            va[:, j] = 0.0
    scaler = RobustScaler()
    tr_s = np.clip(scaler.fit_transform(tr), -8.0, 8.0).astype("float32")
    va_s = np.clip(scaler.transform(va), -8.0, 8.0).astype("float32")
    return tr_s, va_s


def _train_predict(
    cell_type: str,
    X_seq_tr: np.ndarray,
    X_seq_va: np.ndarray,
    y_tr: np.ndarray,
    X_ctx_tr: np.ndarray | None,
    X_ctx_va: np.ndarray | None,
    seed: int,
) -> np.ndarray:
    torch.manual_seed(seed)
    np.random.seed(seed)
    ctx_dim = 0 if X_ctx_tr is None else X_ctx_tr.shape[1]

    if X_ctx_tr is not None:
        ds = TensorDataset(
            torch.from_numpy(X_seq_tr),
            torch.from_numpy(X_ctx_tr),
            torch.from_numpy(y_tr.astype("float32")),
        )
    else:
        ds = TensorDataset(
            torch.from_numpy(X_seq_tr),
            torch.from_numpy(y_tr.astype("float32")),
        )
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)

    model = DailySeqFusionModel(cell_type=cell_type, seq_dim=3, ctx_dim=ctx_dim, hidden_dim=HIDDEN)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-3)
    loss_fn = nn.HuberLoss(delta=0.2)

    model.train()
    for _ in range(EPOCHS):
        for batch in loader:
            opt.zero_grad()
            if ctx_dim > 0:
                bx_s, bx_c, by = batch
                pred = model(bx_s, bx_c)
            else:
                bx_s, by = batch
                pred = model(bx_s, None)
            loss = loss_fn(pred, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

    model.eval()
    with torch.no_grad():
        if ctx_dim > 0 and X_ctx_va is not None:
            preds = model(torch.from_numpy(X_seq_va), torch.from_numpy(X_ctx_va)).numpy()
        else:
            preds = model(torch.from_numpy(X_seq_va), None).numpy()
    return preds.astype("float64")


def _score(name: str, cell: str, ctx_label: str, oof: pd.DataFrame) -> dict[str, Any]:
    ic_s = daily_rank_ic_series(oof, "y_pred")
    mean_ic = float(ic_s.mean())
    std_ic = float(ic_s.std(ddof=1)) if len(ic_s) > 1 else 0.0
    icir = float(mean_ic / std_ic) if std_ic > 0.0 else 0.0
    r2_dm = compute_date_demeaned_r2(oof, "y_pred")
    err = oof["y_raw"].to_numpy() - oof["y_pred"].to_numpy()
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ls = compute_decile_ls_portfolio(oof, horizon=HORIZON)
    fold_ics = {
        f"fold{int(f)}_ic": float(daily_rank_ic_series(oof[oof["fold"] == f], "y_pred").mean())
        for f in sorted(oof["fold"].unique())
    }
    return {
        "name": name,
        "cell": cell.upper(),
        "context": ctx_label,
        "seq_len_days": SEQ_LEN,
        "mean_rank_ic": mean_ic,
        "icir": icir,
        "date_demeaned_r2": r2_dm,
        "rmse": rmse,
        **ls,
        **fold_ics,
    }


def main() -> None:
    torch.set_num_threads(8)
    df = load_lab_dataset(horizon=HORIZON, max_date=DEFAULT_DEV_CUTOFF)
    splits = make_purged_splits(df, horizon=HORIZON, embargo_sessions=5)
    print(f"Building daily {SEQ_LEN}-session causal price windows for {len(df)} rows...")
    X_seq_all = _build_daily_windows(df, seq_len=SEQ_LEN)
    print(f"Built X_seq_all shape={X_seq_all.shape}")

    y_raw_all = df["lab_target_raw"].to_numpy(dtype="float64")
    y_centered_all = (
        df["lab_target_raw"] - df.groupby("date")["lab_target_raw"].transform("mean")
    ).to_numpy(dtype="float64")

    configs: list[tuple[str, str, tuple[str, ...] | None]] = [
        ("RNN (60g fiyat)", "rnn", None),
        ("GRU (60g fiyat)", "gru", None),
        ("LSTM (60g fiyat)", "lstm", None),
        ("GRU (60g + Makro)", "gru", ("macro",)),
        ("LSTM (60g + Makro)", "lstm", ("macro",)),
        ("GRU (60g + Temel + Makro)", "gru", ("fundamental", "macro")),
    ]

    results = []
    for name, cell, ctx_blocks in configs:
        ctx_label = "none" if ctx_blocks is None else "+".join(ctx_blocks)
        X_ctx_raw = (
            None
            if ctx_blocks is None
            else df[select_feature_columns(ctx_blocks)].to_numpy(dtype="float64")
        )
        parts = []
        for sp in splits:
            if X_ctx_raw is not None:
                c_tr, c_va = _fit_ctx_scale(X_ctx_raw[sp.train_idx], X_ctx_raw[sp.val_idx])
            else:
                c_tr, c_va = None, None
            preds = np.zeros(len(sp.val_idx), dtype="float64")
            for s in SEEDS:
                preds += _train_predict(
                    cell,
                    X_seq_all[sp.train_idx],
                    X_seq_all[sp.val_idx],
                    y_centered_all[sp.train_idx],
                    c_tr,
                    c_va,
                    seed=s,
                )
            preds /= float(len(SEEDS))

            part = df.iloc[sp.val_idx][["date", "cik", "ticker"]].copy()
            part["fold"] = sp.fold
            part["y_raw"] = y_raw_all[sp.val_idx]
            part["y_pred"] = preds
            parts.append(part)

        oof = pd.concat(parts, ignore_index=True)
        rec = _score(name, cell, ctx_label, oof)
        results.append(rec)
        print(
            f"Done {name:26s} | Rank IC={rec['mean_rank_ic']:+.5f} | "
            f"ICIR={rec['icir']:.4f} | L/S Net={rec['ls_net_ret_pct']:+.2f}% | "
            f"Sharpe={rec['ls_sharpe']:+.2f} | "
            f"folds=({rec['fold1_ic']:+.3f}, {rec['fold2_ic']:+.3f}, {rec['fold3_ic']:+.3f})"
        )

    res_df = pd.DataFrame(results).sort_values("mean_rank_ic", ascending=False)
    out_csv = LAB_ARTIFACTS / "daily_60d_sequential_benchmark.csv"
    res_df.to_csv(out_csv, index=False)

    print("\n=== DAILY 60-SESSION SEQUENTIAL SUMMARY (63d target, 2017-2022 Dev) ===")
    cols = [
        "name",
        "mean_rank_ic",
        "icir",
        "date_demeaned_r2",
        "rmse",
        "ls_net_ret_pct",
        "ls_sharpe",
        "fold1_ic",
        "fold2_ic",
        "fold3_ic",
    ]
    disp = res_df[cols].copy()
    for c in ("mean_rank_ic", "date_demeaned_r2", "fold1_ic", "fold2_ic", "fold3_ic"):
        disp[c] = disp[c].map(lambda x: f"{x:+.4f}")
    disp["icir"] = disp["icir"].map(lambda x: f"{x:.3f}")
    disp["rmse"] = disp["rmse"].map(lambda x: f"{x:.4f}")
    for c in ("ls_net_ret_pct", "ls_sharpe"):
        disp[c] = disp[c].map(lambda x: f"{x:+.2f}")
    print(disp.to_string(index=False))
    print(f"\nSaved: {out_csv}")


if __name__ == "__main__":
    main()
