"""Regression tests for XNYS SEC filing effective-session alignment."""

from __future__ import annotations

from src.audit.sec_calendar import align_sec_effective_session


def test_regular_close_edt_and_est() -> None:
    # Summer EDT (UTC-4): 2024-07-15 (Mon) closes 20:00 UTC (16:00 EDT)
    assert str(align_sec_effective_session("2024-07-15T19:59:00Z").date()) == "2024-07-15"
    assert str(align_sec_effective_session("2024-07-15T20:00:00Z").date()) == "2024-07-16"
    assert str(align_sec_effective_session("2024-07-15T20:01:00Z").date()) == "2024-07-16"
    # Winter EST (UTC-5): 2024-01-16 (Tue) closes 21:00 UTC (16:00 EST)
    assert str(align_sec_effective_session("2024-01-16T20:59:00Z").date()) == "2024-01-16"
    assert str(align_sec_effective_session("2024-01-16T21:00:00Z").date()) == "2024-01-17"


def test_early_close_half_days() -> None:
    # Black Friday 2024-11-29 closes 13:00 EST = 18:00 UTC
    assert str(align_sec_effective_session("2024-11-29T17:59:00Z").date()) == "2024-11-29"
    assert str(align_sec_effective_session("2024-11-29T18:00:00Z").date()) == "2024-12-02"
    assert str(align_sec_effective_session("2024-11-29T19:00:00Z").date()) == "2024-12-02"
    # July 3, 2024 closes 13:00 EDT = 17:00 UTC -> next trading day is July 5 (July 4 closed!)
    assert str(align_sec_effective_session("2024-07-03T16:59:00Z").date()) == "2024-07-03"
    assert str(align_sec_effective_session("2024-07-03T17:00:00Z").date()) == "2024-07-05"


def test_weekends_and_holidays() -> None:
    # Saturday 2024-07-13 -> Monday 2024-07-15
    assert str(align_sec_effective_session("2024-07-13T14:00:00Z").date()) == "2024-07-15"
    # MLK Day 2024-01-15 (Mon) -> Tuesday 2024-01-16
    assert str(align_sec_effective_session("2024-01-15T12:00:00Z").date()) == "2024-01-16"


def test_dst_transition_days() -> None:
    # Day after spring-forward 2024-03-11 (EDT = UTC-4, close 20:00 UTC)
    assert str(align_sec_effective_session("2024-03-11T19:59:00Z").date()) == "2024-03-11"
    assert str(align_sec_effective_session("2024-03-11T20:00:00Z").date()) == "2024-03-12"
    # Day after fall-back 2024-11-04 (EST = UTC-5, close 21:00 UTC)
    assert str(align_sec_effective_session("2024-11-04T20:59:00Z").date()) == "2024-11-04"
    assert str(align_sec_effective_session("2024-11-04T21:00:00Z").date()) == "2024-11-05"
