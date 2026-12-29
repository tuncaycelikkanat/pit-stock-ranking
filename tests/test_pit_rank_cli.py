"""Unit tests for the parameterized `pit-rank` CLI."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

import src.pit_rank as pit_rank

runner = CliRunner()


def test_help_lists_all_commands() -> None:
    result = runner.invoke(pit_rank.app, ["--help"])
    assert result.exit_code == 0
    for cmd in (
        "check-data", "test", "report", "run-eval", "run-news",
        "shadow-init", "shadow-collect", "shadow-score", "shadow-status",
        "paper-status", "paper-plan", "predict-live",
    ):
        assert cmd in result.output


def test_check_data_present() -> None:
    result = runner.invoke(pit_rank.app, ["check-data"])
    assert result.exit_code == 0
    assert "All 8 core data files are ready." in result.output
    for rel in pit_rank.REQUIRED_DATA_FILES:
        assert rel in result.output


def test_check_data_missing_shows_download_hint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pit_rank, "ROOT", tmp_path)
    result = runner.invoke(pit_rank.app, ["check-data"])
    assert result.exit_code == 1
    assert "releases/tag/data-v1" in result.output
    assert "unzip pit-stock-ranking_data_v1.zip" in result.output


@pytest.mark.parametrize("fee_bps", [0, 10, 20, 50])
def test_report_all_fee_levels(fee_bps: int) -> None:
    result = runner.invoke(pit_rank.app, ["report", "--fee-bps", str(fee_bps)])
    assert result.exit_code == 0
    for name in pit_rank.ALL_CANDIDATES:
        assert name in result.output
    assert "INCONCLUSIVE" in result.output


def test_report_core_and_unnetted() -> None:
    core_res = runner.invoke(pit_rank.app, ["report", "--candidates", "core", "--fee-bps", "50"])
    assert core_res.exit_code == 0
    for name in ("B0", "B1", "B1_Ex99_ortho", "B3"):
        assert name in core_res.output
    assert "B2" not in core_res.output
    assert "Ex99_raw" not in core_res.output

    unnetted_res = runner.invoke(pit_rank.app, ["report", "--unnetted", "--fee-bps", "50"])
    assert unnetted_res.exit_code == 0
    assert "20 bps" in unnetted_res.output
    assert "un-netted, 20 bps one-way" in unnetted_res.output


def test_report_invalid_fee_exits_cleanly() -> None:
    result = runner.invoke(pit_rank.app, ["report", "--fee-bps", "15"])
    assert result.exit_code == 1
    assert "Invalid --fee-bps=15" in result.output
    assert result.exception is None or isinstance(result.exception, SystemExit)


def test_run_commands_require_data_gracefully(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pit_rank, "ROOT", tmp_path)
    for cmd in ("run-eval", "run-news"):
        result = runner.invoke(pit_rank.app, [cmd])
        assert result.exit_code == 1
        assert "Missing 8 required data file(s)" in result.output
        assert "releases/tag/data-v1" in result.output
