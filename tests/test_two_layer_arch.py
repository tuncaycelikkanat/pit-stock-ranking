"""Unit tests for Phase 2A two-layer sector rotation + within-sector decomposition."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.lab.two_layer_sector_arch import assign_sector_buckets, decompose_two_layer_signal


def _make_synthetic_df() -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(42)
    for dt in [pd.Timestamp("2025-01-15"), pd.Timestamp("2025-02-15")]:
        for i in range(6):
            rows.append({"date": dt, "cik": f"A{i}", "sic_2digit": "49", "sig": float(rng.normal(0.5, 1.0))})
        for i in range(6):
            rows.append({"date": dt, "cik": f"B{i}", "sic_2digit": "28", "sig": float(rng.normal(-0.5, 1.0))})
        for i in range(2):
            rows.append({"date": dt, "cik": f"S{i}", "sic_2digit": "99", "sig": float(rng.normal(0.0, 1.0))})
    return pd.DataFrame(rows)


def test_assign_sector_buckets_groups_small_sectors() -> None:
    df = _make_synthetic_df()
    buckets = assign_sector_buckets(df, min_stocks=5)
    assert set(buckets[df["sic_2digit"] == "49"]) == {"49"}
    assert set(buckets[df["sic_2digit"] == "28"]) == {"28"}
    assert set(buckets[df["sic_2digit"] == "99"]) == {"OTHER"}


def test_two_layer_orthogonality_and_endpoints() -> None:
    df = _make_synthetic_df()
    df["sector_bucket"] = assign_sector_buckets(df, min_stocks=5)
    out = decompose_two_layer_signal(df, base_col="sig", weights=(0.0, 0.5, 1.0))

    # L1 must be non-trivial across sectors AND strictly constant within each (date, sector)
    assert out["sig_L1_sector"].abs().max() > 0.5
    assert out.groupby("date")["sig_L1_sector"].nunique().min() == 3
    l1_std = out.groupby(["date", "sector_bucket"])["sig_L1_sector"].std().fillna(0.0)
    assert (l1_std < 1e-12).all()

    # L2 must have exact zero mean within each (date, sector)
    l2_mean = out.groupby(["date", "sector_bucket"])["sig_L2_within"].mean().abs()
    assert (l2_mean < 1e-12).all()

    # Endpoints match individual layers
    assert np.allclose(out["sig_2L_w000"], out["sig_L2_within"])
    assert np.allclose(out["sig_2L_w100"], out["sig_L1_sector"])
    assert np.allclose(out["sig_2L_w050"], 0.5 * out["sig_L1_sector"] + 0.5 * out["sig_L2_within"])


def test_two_layer_is_strictly_causal_across_dates() -> None:
    df1 = _make_synthetic_df()
    df1["sector_bucket"] = assign_sector_buckets(df1, min_stocks=5)
    out1 = decompose_two_layer_signal(df1, base_col="sig")

    df2 = df1.copy()
    mask_future = df2["date"] == pd.Timestamp("2025-02-15")
    df2.loc[mask_future, "sig"] = df2.loc[mask_future, "sig"] * -10.0 + 99.0
    out2 = decompose_two_layer_signal(df2, base_col="sig")

    mask_past = df1["date"] == pd.Timestamp("2025-01-15")
    for col in ("sig_L1_sector", "sig_L2_within", "sig_2L_w050"):
        assert np.allclose(out1.loc[mask_past, col], out2.loc[mask_past, col])
