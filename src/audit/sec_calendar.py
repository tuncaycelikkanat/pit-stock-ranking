"""Canonical XNYS SEC Filing Session Alignment (handles real early-close half-days!).

Replaces the fixed 16:00 ET rule in channel_a_pilot._align_event_idx with exact
exchange_calendars XNYS session close timestamps (UTC), correctly handling:
  - Regular closes (16:00 ET, both EST and EDT / DST transitions)
  - Early-close half-days (13:00 ET, e.g., Black Friday, Jul 3, Dec 24)
  - Weekends and exchange holidays (mapped to next trading session)

Strictly causal: a filing accepted at or after a session's actual close UTC
timestamp receives effective_session = next trading session.
"""

from __future__ import annotations

from functools import lru_cache

import exchange_calendars as xcals
import numpy as np
import pandas as pd


@lru_cache(maxsize=1)
def _xnys_schedule() -> tuple[np.ndarray, np.ndarray]:
    """Return sorted (session_dates_ns, close_utc_ns) for XNYS 1990-2030."""
    cal = xcals.get_calendar("XNYS", start="1990-01-01", end="2030-12-31")
    sessions = pd.DatetimeIndex(cal.sessions).tz_localize(None).normalize().as_unit("ns")
    closes_utc = pd.DatetimeIndex(cal.closes).tz_convert("UTC").tz_localize(None).as_unit("ns")
    return sessions.asi8, closes_utc.asi8


def align_sec_effective_session(acc_utc_str: str) -> pd.Timestamp | None:
    """Return exact effective XNYS trading session date (tz-naive midnight) for a UTC timestamp."""
    if not acc_utc_str or acc_utc_str == "nan":
        return None
    try:
        ts = pd.Timestamp(acc_utc_str)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        else:
            ts = ts.tz_convert("UTC")
        ts_ns = int(ts.tz_localize(None).as_unit("ns").value)
    except Exception:
        return None

    sess_ns, close_ns = _xnys_schedule()
    # First session whose ACTUAL close timestamp is strictly AFTER acceptance_timestamp
    pos = int(np.searchsorted(close_ns, ts_ns, side="right"))
    if pos >= len(sess_ns):
        return None
    return pd.Timestamp(sess_ns[pos]).normalize()
