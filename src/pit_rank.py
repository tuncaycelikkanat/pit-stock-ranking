"""Parameterized CLI entrypoint (`pit-rank`) for `pit-stock-ranking`."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from datetime import date
from enum import Enum
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

ROOT = Path(__file__).resolve().parents[1]
RELEASE_URL = "https://github.com/tuncaycelikkanat/pit-stock-ranking/releases/tag/data-v1"
EVAL_JSON = ROOT / "artifacts" / "audit" / "canonical_eval_all7.json"

REQUIRED_DATA_FILES: list[str] = [
    "data/processed/panel_full.parquet",
    "data/interim/prices_full.parquet",
    "data/interim/ohlcv_full.parquet",
    "data/interim/macro_daily.parquet",
    "data/interim/sec_8k_full_archive.parquet",
    "data/interim/sec_8k_exhibit99_1_full.parquet",
    "data/raw/macro/ff5_daily.zip",
    "data/raw/macro/mom_daily.zip",
]

CORE_CANDIDATES = ["B0", "B1", "B1_Ex99_ortho", "B3"]
ALL_CANDIDATES = ["B0", "B1", "B2", "B3", "Ex99_raw", "Ex99_ortho", "B1_Ex99_ortho"]
VALID_FEE_BPS = (0, 10, 20, 50)

app = typer.Typer(
    name="pit-rank",
    help="CLI for point-in-time S&P 500 equity ranking (research-freeze-2027-v1).",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_show_locals=False,
)
console = Console()


class CandidateGroup(str, Enum):
    all = "all"
    core = "core"


def _fmt_size(num_bytes: int) -> str:
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.1f} MB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes} B"


def _missing_data_files() -> list[str]:
    return [rel for rel in REQUIRED_DATA_FILES if not (ROOT / rel).is_file()]


def _require_data() -> None:
    missing = _missing_data_files()
    if missing:
        console.print(f"[red]Missing {len(missing)} required data file(s):[/red]")
        for rel in missing:
            console.print(f"  - {rel}")
        console.print(
            f"\nDownload [bold]pit-stock-ranking_data_v1.zip[/bold] from:\n  {RELEASE_URL}\n"
            "Then extract it in the repository root:\n  [cyan]unzip pit-stock-ranking_data_v1.zip[/cyan]"
        )
        raise typer.Exit(code=1)


def _run_module(module: str, *args: str) -> None:
    cmd = [sys.executable, "-m", module, *args]
    console.print(f"[dim]Running: {' '.join(cmd)}[/dim]")
    result = subprocess.run(cmd, cwd=ROOT)
    if result.returncode != 0:
        raise typer.Exit(code=result.returncode)


@app.command("check-data")
def check_data() -> None:
    """Verify that all 8 core dataset files are present in data/."""
    table = Table(title="pit-stock-ranking · Data Integrity Check")
    table.add_column("File", style="cyan")
    table.add_column("Status", style="bold")
    table.add_column("Size", justify="right")

    missing = 0
    for rel in REQUIRED_DATA_FILES:
        path = ROOT / rel
        if path.is_file():
            table.add_row(rel, "[green]OK[/green]", _fmt_size(path.stat().st_size))
        else:
            table.add_row(rel, "[red]MISSING[/red]", "-")
            missing += 1

    console.print(table)
    if missing:
        console.print(
            f"\n[yellow]{missing} file(s) missing.[/yellow] Download "
            f"[bold]pit-stock-ranking_data_v1.zip[/bold] from:\n  {RELEASE_URL}\n"
            "Extract in the repository root with: [cyan]unzip pit-stock-ranking_data_v1.zip[/cyan]"
        )
        raise typer.Exit(code=1)
    console.print("[green]All 8 core data files are ready.[/green]")


@app.command("test")
def run_tests(
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Show individual test names.")] = False,
) -> None:
    """Run the core verification tests (14 research + 10 CLI + 4 shadow + 3 two-layer + 3 graph)."""
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "tests/test_lab.py",
        "tests/test_canonical_pnl.py",
        "tests/test_sec_calendar.py",
        "tests/test_pit_rank_cli.py",
        "tests/test_shadow_2027.py",
        "tests/test_two_layer_arch.py",
        "tests/test_graph_gnn.py",
    ]
    if verbose:
        cmd.append("-v")
    result = subprocess.run(cmd, cwd=ROOT)
    raise typer.Exit(code=result.returncode)


@app.command("report")
def report(
    fee_bps: Annotated[
        int,
        typer.Option("--fee-bps", help="One-way transaction cost in bps (0, 10, 20, or 50)."),
    ] = 20,
    candidates: Annotated[
        CandidateGroup,
        typer.Option("--candidates", help="Show all 7 evaluated models or only the 4 core deck contenders."),
    ] = CandidateGroup.all,
    unnetted: Annotated[
        bool,
        typer.Option("--unnetted", help="Show un-netted upper-bound cost accounting (fixed at 20 bps)."),
    ] = False,
) -> None:
    """Print the audited 2017–2025 results table from canonical_eval_all7.json."""
    if not EVAL_JSON.is_file():
        console.print(f"[red]Evaluation file not found:[/red] {EVAL_JSON}")
        raise typer.Exit(code=1)

    if unnetted and fee_bps != 20:
        console.print("[yellow]Note:[/yellow] --unnetted accounting is saved only at 20 bps; displaying unnetted 20 bps.")
        fee_bps = 20

    if fee_bps not in VALID_FEE_BPS:
        console.print(f"[red]Invalid --fee-bps={fee_bps}.[/red] Choose one of: {VALID_FEE_BPS}.")
        raise typer.Exit(code=1)

    payload = json.loads(EVAL_JSON.read_text(encoding="utf-8"))
    results = payload["canonical_102_dates"]
    names = CORE_CANDIDATES if candidates == CandidateGroup.core else ALL_CANDIDATES

    mode_label = "un-netted, 20 bps one-way" if unnetted else f"netted, {fee_bps} bps one-way"
    console.print(f"\n[bold]Audited Results (2017–2025 · 102 dates · {mode_label})[/bold]")
    header = (
        f"{'Model':<14} {'RawIC':>7} {'NtrIC':>7} {'Net%':>6} "
        f"{'CAGR%':>6} {'Sh':>5} {'MDD%':>6} {'TO%':>4} {'α (t21)':>13}"
    )
    console.print(f"[bold]{header}[/bold]")
    console.print("─" * len(header))

    for name in names:
        row = results[name]
        stats = row["unnetted_20bps"] if unnetted else row["netted_by_bps"][f"{fee_bps}bps"]
        ff = row["ff5_mom_daily_nw_lag21"]
        alpha_str = f"{ff['alpha_ann_pct']:+.2f}({ff['nw_t']:+.2f})"
        console.print(
            f"[cyan]{name:<14}[/cyan] {row['raw_ic']:>+7.4f} {row['neutral_ic']:>+7.4f} "
            f"{stats['cum_net_pct']:>+6.1f} {stats['cagr_net_pct']:>+6.1f} "
            f"{stats['daily_ann_sharpe_net']:>+5.2f} {stats['max_dd_net_pct']:>+6.1f} "
            f"{stats['ann_oneway_turnover_pct']:>4.0f} {alpha_str:>13}",
            soft_wrap=True,
        )

    console.print("─" * len(header))
    console.print(
        "[bold]Verdict:[/bold] Technical Freeze: [green]GO[/green] · "
        "Scientific Evidence: [yellow]INCONCLUSIVE[/yellow] (max |t21| = 1.44 < 2.0)\n"
    )


@app.command("run-eval")
def run_eval() -> None:
    """Re-run the full canonical evaluation across all 7 candidates (B0–B3 + News)."""
    _require_data()
    _run_module("src.audit.canonical_eval_all7")


@app.command("run-news")
def run_news() -> None:
    """Re-run the Exhibit 99.1 earnings press release study and ticker-masking test."""
    _require_data()
    _run_module("src.lab.exhibit99_causal_portfolio")
    _run_module("src.audit.audit_2_masking_fast")


@app.command("shadow-init")
def shadow_init() -> None:
    """Initialize the live 2027 shadow news database."""
    _run_module("src.lab.shadow_2027_collector", "--init-only")


@app.command("shadow-collect")
def shadow_collect() -> None:
    """Fetch live SEC 8-K & Fed RSS items into SQLite and export Parquet."""
    _run_module("src.lab.shadow_2027_collector", "--collect", "--export-parquet")


@app.command("shadow-score")
def shadow_score(
    limit: Annotated[int | None, typer.Option("--limit", help="Maximum unscored items to process.")] = None,
) -> None:
    """Score unscored live 2027+ shadow news items with pinned FinBERT (Channel B)."""
    args = ["--export-parquet"]
    if limit is not None:
        args.extend(["--limit", str(limit)])
    _run_module("src.lab.shadow_2027_finbert", *args)


@app.command("shadow-status")
def shadow_status() -> None:
    """Inspect the live 2027 shadow news archive and countdown to start date."""
    db_path = ROOT / "data" / "shadow_2027" / "live_news_2027.sqlite"
    if not db_path.is_file():
        console.print(
            f"[yellow]Shadow database not found:[/yellow] {db_path}\n"
            "Initialize it with: [cyan]pit-rank shadow-init[/cyan]"
        )
        raise typer.Exit(code=0)

    conn = sqlite3.connect(db_path)
    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        total_items = 0
        sources = 0
        min_ts = "-"
        max_ts = "-"
        if "shadow_news" in tables:
            row = conn.execute(
                "SELECT COUNT(*), COUNT(DISTINCT source_id), MIN(ingested_at_utc), MAX(ingested_at_utc) FROM shadow_news"
            ).fetchone()
            total_items, sources = int(row[0] or 0), int(row[1] or 0)
            min_ts = str(row[2] or "-")
            max_ts = str(row[3] or "-")

        scored_items = 0
        matched_items = 0
        if "finbert_scores" in tables:
            srow = conn.execute(
                "SELECT COUNT(*), COUNT(matched_cik) FROM finbert_scores"
            ).fetchone()
            scored_items, matched_items = int(srow[0] or 0), int(srow[1] or 0)
    finally:
        conn.close()

    days_left = (date(2027, 1, 15) - date.today()).days
    countdown = f"{days_left} day(s) until 2027-01-15" if days_left > 0 else f"Live since 2027-01-15 ({-days_left}d)"

    table = Table(title="pit-stock-ranking · 2027 Live Shadow Status")
    table.add_column("Metric", style="cyan")
    table.add_column("Value")
    table.add_row("Database", str(db_path))
    table.add_row("Total News Items", str(total_items))
    table.add_row("Distinct Sources", str(sources))
    table.add_row("FinBERT Scored", str(scored_items))
    table.add_row("Matched to Universe", str(matched_items))
    table.add_row("First Ingested (UTC)", min_ts)
    table.add_row("Latest Ingested (UTC)", max_ts)
    table.add_row("Forward Test Start", countdown)
    console.print(table)


if __name__ == "__main__":
    app()
