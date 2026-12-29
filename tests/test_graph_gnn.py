"""Unit tests for Phase 2B inter-company correlation & SIC graphs and GraphSAGE."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.lab.graph_gnn_spillover import build_causal_corr_graph, build_sic_graph, train_predict_graphsage


def test_corr_graph_zero_diagonal_normalized_and_causal() -> None:
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2024-01-01", periods=100)
    ciks = ["A", "B", "C", "D"]
    base = rng.normal(0.0, 0.01, size=(100, 1))
    data = np.hstack([base + rng.normal(0.0, 0.005, size=(100, 4))])
    ret = pd.DataFrame(data, index=dates, columns=ciks)
    dt = dates[80]

    w1 = build_causal_corr_graph(ret, dt, ciks, lookback=60, top_k=2)
    assert np.allclose(np.diag(w1), 0.0)
    row_sums = w1.sum(axis=1)
    assert np.all((row_sums == 0.0) | np.isclose(row_sums, 1.0))

    # Mutate prices on and after dt — must NOT change w(dt)
    ret2 = ret.copy()
    ret2.loc[ret2.index >= dt] = -5.0
    w2 = build_causal_corr_graph(ret2, dt, ciks, lookback=60, top_k=2)
    assert np.allclose(w1, w2)


def test_sic_graph_weights_and_zero_diagonal() -> None:
    sic4 = np.array(["7372", "7372", "7311", "2834"])
    sic2 = np.array(["73", "73", "73", "28"])
    w = build_sic_graph(sic4, sic2)
    assert np.allclose(np.diag(w), 0.0)
    # Stock 0: peer 1 is SIC-4 (weight 2), peer 2 is SIC-2-only (weight 1), peer 3 unrelated (0)
    assert np.isclose(w[0, 1], 2.0 / 3.0)
    assert np.isclose(w[0, 2], 1.0 / 3.0)
    assert w[0, 3] == 0.0
    assert w[3].sum() == 0.0


def test_graphsage_deterministic_and_finite() -> None:
    rng = np.random.default_rng(123)
    X_tr = rng.normal(size=(120, 15))
    y_tr = rng.uniform(-0.5, 0.5, size=120)
    X_va = rng.normal(size=(30, 15))

    p1 = train_predict_graphsage(X_tr, y_tr, X_va, seed=42, epochs=5)
    p2 = train_predict_graphsage(X_tr, y_tr, X_va, seed=42, epochs=5)
    assert np.all(np.isfinite(p1))
    assert np.allclose(p1, p2)
