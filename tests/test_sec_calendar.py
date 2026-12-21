"""Regression tests for our NYSE clock (src/audit/sec_calendar.py).

Tests all the sneaky calendar traps that trip up naive timestamps:
regular closes, 1 PM early-close half-days, weekends, holidays, and DST flips.
"""

from __future__ import annotations

from src.audit.sec_calendar import align_sec_effective_session


def test_regular_close_edt_and_est() -> None:
    """One minute before closing bell = today; at/after bell = next trading day."""
    # Summer EDT (UTC-4): closes 20:00 UTC (4:00 PM EDT).
    assert str(align_sec_effective_session("2024-07-15T19:59:00Z").date()) == "2024-07-15"
    assert str(align_sec_effective_session("2024-07-15T20:00:00Z").date()) == "2024-07-16"
    assert str(align_sec_effective_session("2024-07-15T20:01:00Z").date()) == "2024-07-16"
    # Winter EST (UTC-5): closes 21:00 UTC (4:00 PM EST).
    assert str(align_sec_effective_session("2024-01-16T20:59:00Z").date()) == "2024-01-16"
    assert str(align_sec_effective_session("2024-01-16T21:00:00Z").date()) == "2024-01-17"


def test_early_close_half_days() -> None:
    """Black Friday and July 3 close at 1:00 PM ET — no sneaking in at 2 PM!"""
    # Black Friday 2024-11-29 closes 13:00 EST = 18:00 UTC -> next trading day is Monday Dec 2.
    assert str(align_sec_effective_session("2024-11-29T17:59:00Z").date()) == "2024-11-29"
    assert str(align_sec_effective_session("2024-11-29T18:00:00Z").date()) == "2024-12-02"
    assert str(align_sec_effective_session("2024-11-29T19:00:00Z").date()) == "2024-12-02"
    # July 3, 2024 closes 13:00 EDT = 17:00 UTC -> skip fireworks on July 4, land on July 5!
    assert str(align_sec_effective_session("2024-07-03T16:59:00Z").date()) == "2024-07-03"
    assert str(align_sec_effective_session("2024-07-03T17:00:00Z").date()) == "2024-07-05"


def test_weekends_and_holidays() -> None:
    """Saturday news waits for Monday; MLK Day news waits for Tuesday."""
    assert str(align_sec_effective_session("2024-07-13T14:00:00Z").date()) == "2024-07-15"
    assert str(align_sec_effective_session("2024-01-15T12:00:00Z").date()) == "2024-01-16"


def test_dst_transition_days() -> None:
    """Spring-forward and fall-back clocks shouldn't confuse our UTC math."""
    assert str(align_sec_effective_session("2024-03-11T19:59:00Z").date()) == "2024-03-11"
    assert str(align_sec_effective_session("2024-03-11T20:00:00Z").date()) == "2024-03-12"
    assert str(align_sec_effective_session("2024-11-04T20:59:00Z").date()) == "2024-11-04"
    assert str(align_sec_effective_session("2024-11-04T21:00:00Z").date()) == "2024-11-05"
