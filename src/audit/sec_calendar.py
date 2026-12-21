"""Exact NYSE (XNYS) Clock for SEC Filing Timestamps.

Why does this file exist?
Because the US stock market doesn't *always* close at 4:00 PM ET!
On half-days like Black Friday or July 3, the bell rings at 1:00 PM ET.
If a company drops an earnings release at 2:31 PM on July 3, nobody could
trade on it until July 5 — pretending otherwise would be tiny time travel,
and our project has a strict zero-time-travel policy.
"""

from __future__ import annotations

from functools import lru_cache

import exchange_calendars as xcals
import numpy as np
import pandas as pd


@lru_cache(maxsize=1)
def _xnys_schedule() -> tuple[np.ndarray, np.ndarray]:
    """Load the official NYSE calendar once and cache it forever (well, 1990-2030)."""
    cal = xcals.get_calendar("XNYS", start="1990-01-01", end="2030-12-31")
    sessions = pd.DatetimeIndex(cal.sessions).tz_localize(None).normalize().as_unit("ns")
    closes_utc = pd.DatetimeIndex(cal.closes).tz_convert("UTC").tz_localize(None).as_unit("ns")
    return sessions.asi8, closes_utc.asi8


def align_sec_effective_session(acc_utc_str: str) -> pd.Timestamp | None:
    """Return the first NYSE trading day whose real closing bell is AFTER this filing.

    Handles regular 4:00 PM closes, 1:00 PM half-days, holidays, weekends, and
    daylight-saving-time flips automatically — no hand-rolled clock math needed!
    """
    if not acc_utc_str or acc_utc_str == "nan":
        return None
    try:
        ts = pd.Timestamp(acc_utc_str)
        # Always convert to UTC so summer (EDT) and winter (EST) never fool us.
        ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
        ts_ns = int(ts.tz_localize(None).as_unit("ns").value)
    except Exception:
        return None

    sess_ns, close_ns = _xnys_schedule()
    # Binary search: find the first session whose real close is strictly later than `ts_ns`.
    pos = int(np.searchsorted(close_ns, ts_ns, side="right"))
    if pos >= len(sess_ns):
        return None
    return pd.Timestamp(sess_ns[pos]).normalize()
