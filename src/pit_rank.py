"""Parameterized CLI entrypoint (`pit-rank`) for `pit-stock-ranking`."""

from __future__ import annotations

import json
import os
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
LIVE_OUT_DIR = ROOT / "data" / "live_signals"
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


class PaperMode(str, Enum):
    long_only = "long_only"
    long_short = "long_short"


def _load_dotenv_if_present() -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env", override=False)
    except ImportError:
        pass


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
    """Run the core verification tests (14 research + 10 CLI + 4 shadow + 3 two-layer + 3 graph + 4 paper + 3 live)."""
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
        "tests/test_alpaca_paper.py",
        "tests/test_predict_live.py",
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


@app.command("paper-status")
def paper_status() -> None:
    """Show Alpaca Paper Trading account equity, cash, and open positions."""
    _load_dotenv_if_present()
    key = os.getenv("APCA_API_KEY_ID", "").strip()
    secret = os.getenv("APCA_API_SECRET_KEY", "").strip()
    if not key or not secret:
        console.print(
            "[yellow]Alpaca Paper keys not configured.[/yellow]\n"
            "1. Create a free paper account at [cyan]https://app.alpaca.markets[/cyan]\n"
            "2. Add [bold]APCA_API_KEY_ID[/bold] and [bold]APCA_API_SECRET_KEY[/bold] to [cyan].env[/cyan]"
        )
        raise typer.Exit(code=0)

    from src.live.alpaca_paper import AlpacaPaperClient

    client = AlpacaPaperClient(key, secret)
    acct = client.get_account()
    positions = client.get_positions()

    table = Table(title="pit-stock-ranking · Alpaca Paper Account")
    table.add_column("Metric", style="cyan")
    table.add_column("Value")
    table.add_row("Endpoint", client.base_url)
    table.add_row("Status", str(acct.get("status", "-")))
    table.add_row("Equity (USD)", f"${float(acct.get('equity', 0.0)):,.2f}")
    table.add_row("Cash (USD)", f"${float(acct.get('cash', 0.0)):,.2f}")
    table.add_row("Buying Power", f"${float(acct.get('buying_power', 0.0)):,.2f}")
    table.add_row("Open Positions", str(len(positions)))
    console.print(table)


@app.command("paper-plan")
def paper_plan(
    signals: Annotated[Path, typer.Option("--signals", help="Signal .parquet or .csv file.")],
    score_col: Annotated[str | None, typer.Option("--score-col", help="Score column name.")] = None,
    mode: Annotated[PaperMode, typer.Option("--mode", help="Portfolio mode: long_only or long_short.")] = PaperMode.long_only,
    equity: Annotated[float, typer.Option("--equity", help="Portfolio equity (USD) for dry-run sizing.")] = 100000.0,
    entry_q: Annotated[float, typer.Option("--entry-q", help="Entry quantile (e.g. 0.20 = Top 20%).")] = 0.20,
    exit_q: Annotated[float, typer.Option("--exit-q", help="Buffer exit quantile (e.g. 0.35).")] = 0.35,
    cash_buffer: Annotated[float, typer.Option("--cash-buffer", help="Fraction of equity kept as cash cushion (e.g. 0.02 = 2%).")] = 0.02,
    min_trade_usd: Annotated[float, typer.Option("--min-trade-usd", help="Skip orders smaller than this USD amount.")] = 25.0,
    execute: Annotated[bool, typer.Option("--execute", help="Submit orders to Alpaca PAPER API (default is dry-run).")] = False,
) -> None:
    """Generate (dry-run default) or execute a paper-trading rebalance blotter."""
    import requests

    from src.live.alpaca_paper import (
        AlpacaPaperClient,
        build_rebalance_orders,
        compute_target_weights,
        load_signal_file,
        write_rebalance_audit_log,
    )

    _load_dotenv_if_present()
    scores_df, chosen_col, sig_date = load_signal_file(signals, score_col=score_col, root=ROOT)

    client: AlpacaPaperClient | None = None
    current_positions: dict[str, float] = {}
    acct_equity = float(equity)
    if execute:
        key = os.getenv("APCA_API_KEY_ID", "").strip()
        secret = os.getenv("APCA_API_SECRET_KEY", "").strip()
        client = AlpacaPaperClient(key, secret)
        acct = client.get_account()
        acct_equity = float(acct["equity"])
        current_positions = client.get_positions()

    deploy_equity = acct_equity * max(0.0, 1.0 - float(cash_buffer))
    target_weights = compute_target_weights(
        scores_df,
        mode=mode.value,
        entry_q=entry_q,
        exit_q=exit_q,
        current_positions=current_positions,
    )
    orders = build_rebalance_orders(target_weights, current_positions, deploy_equity, min_trade_usd=min_trade_usd)

    n_buys = sum(1 for o in orders if o["side"] == "buy")
    n_sells = sum(1 for o in orders if o["side"] == "sell")
    buy_usd = sum(o["notional_usd"] for o in orders if o["side"] == "buy")
    sell_usd = sum(o["notional_usd"] for o in orders if o["side"] == "sell")
    tag = "EXECUTE (PAPER)" if execute else "DRY-RUN"

    console.print(
        f"\n[bold]{tag}[/bold] · mode=[cyan]{mode.value}[/cyan] · col=[cyan]{chosen_col}[/cyan] "
        f"· date={sig_date} · equity=${acct_equity:,.2f} (deploy=${deploy_equity:,.2f}, cash_buf={cash_buffer:.1%}) "
        f"· buffer={entry_q:.2f}/{exit_q:.2f}"
    )
    table = Table(title=f"Rebalance Blotter ({len(orders)} orders: {n_sells} sells / {n_buys} buys — showing top 20)")
    table.add_column("Ticker", style="cyan")
    table.add_column("Side")
    table.add_column("Notional USD", justify="right")
    table.add_column("Target Wt", justify="right")
    for o in orders[:20]:
        side_str = f"[red]{o['side'].upper()}[/red]" if o["side"] == "sell" else f"[green]{o['side'].upper()}[/green]"
        table.add_row(o["ticker"], side_str, f"${o['notional_usd']:,.2f}", f"{o['target_weight']:+.2%}")
    console.print(table)
    console.print(f"Total Sell: ${sell_usd:,.2f} · Total Buy: ${buy_usd:,.2f} · Target Positions: {len(target_weights)}")

    submissions: list[dict] = []
    if execute and client is not None:
        accepted = 0
        rejected = 0
        for o in orders:
            try:
                resp = client.submit_notional_order(o["ticker"], o["side"], o["notional_usd"])
                submissions.append({"ticker": o["ticker"], "order_id": resp.get("id"), "status": resp.get("status")})
                accepted += 1
            except requests.RequestException as exc:
                detail = exc.response.text if getattr(exc, "response", None) is not None else str(exc)
                console.print(f"[yellow]Rejected {o['side'].upper()} {o['ticker']}:[/yellow] {detail}")
                submissions.append({"ticker": o["ticker"], "status": "rejected", "error": detail})
                rejected += 1
        console.print(f"[green]Submitted {accepted} accepted / {rejected} rejected order(s) to Alpaca PAPER API.[/green]")

    log_path = write_rebalance_audit_log(
        mode=mode.value,
        dry_run=not execute,
        equity_usd=acct_equity,
        signal_path=signals,
        score_col=chosen_col,
        signal_date=sig_date,
        target_weights=target_weights,
        orders=orders,
        submissions=submissions,
        audit_dir=ROOT / "data" / "paper_trading",
    )
    console.print(f"[dim]Audit log saved: {log_path}[/dim]")


@app.command("predict-live")
def predict_live(
    as_of: Annotated[str | None, typer.Option("--as-of", help="Forecast date YYYY-MM-DD (uses prices strictly < as_of).")] = None,
    offline_prices: Annotated[bool, typer.Option("--offline-prices", help="Use local ohlcv_full.parquet instead of yfinance.")] = False,
) -> None:
    """Generate fresh strictly-causal B0/B1/B1_LiveNews rankings and SHA-256 manifest."""
    import pandas as pd

    from src.live.predict_live import (
        build_live_signals,
        fetch_recent_ohlcv,
        load_frozen_universe,
        load_latest_qmj,
        load_live_shadow_news,
        load_offline_ohlcv,
        save_live_signals,
    )

    as_of_ts = pd.Timestamp(as_of).normalize() if as_of else pd.Timestamp(date.today()).normalize()
    universe_df = load_frozen_universe(ROOT)

    if offline_prices:
        console.print(f"[dim]Loading local OHLCV strictly < {as_of_ts.date()}...[/dim]")
        ohlcv_df = load_offline_ohlcv(ROOT, universe_df, as_of_ts)
    else:
        console.print(f"[dim]Downloading yfinance OHLCV strictly < {as_of_ts.date()} for {len(universe_df)} tickers...[/dim]")
        ohlcv_df = fetch_recent_ohlcv(universe_df["ticker"].tolist(), as_of_ts)

    qmj_df = load_latest_qmj(as_of_ts, ROOT)
    news_df = load_live_shadow_news(as_of_ts, ROOT)
    sig_df = build_live_signals(universe_df, ohlcv_df, qmj_df, as_of_ts, news_df=news_df)
    pq_path, mf_path = save_live_signals(sig_df, as_of_ts, out_dir=LIVE_OUT_DIR)
    mf = json.loads(mf_path.read_text(encoding="utf-8"))

    console.print(
        f"\n[bold]Live Signals Ready[/bold] · as_of=[cyan]{mf['as_of_date']}[/cyan] "
        f"· max_price_date=[cyan]{mf['max_price_date_used']}[/cyan] "
        f"· n_tickers={mf['n_tickers']} · live_news={mf['n_with_live_news']}"
    )
    console.print(f"[dim]SHA-256: {mf['parquet_sha256']}[/dim]")

    top_tbl = Table(title=f"Top 10 & Bottom 10 (B1 · as_of {mf['as_of_date']})")
    top_tbl.add_column("Rank", style="dim")
    top_tbl.add_column("Top Ticker", style="green")
    top_tbl.add_column("B1", justify="right")
    top_tbl.add_column("Bottom Ticker", style="red")
    top_tbl.add_column("B1", justify="right")
    for i, (trow, brow) in enumerate(zip(mf["top_10_B1"], mf["bottom_10_B1"]), start=1):
        top_tbl.add_row(str(i), trow["ticker"], f"{trow['B1']:+.3f}", brow["ticker"], f"{brow['B1']:+.3f}")
    console.print(top_tbl)
    console.print(
        f"\n[bold]Next step (dry-run):[/bold]\n"
        f"  [cyan]pit-rank paper-plan --signals {pq_path} --score-col B1 --mode long_only[/cyan]"
    )


if __name__ == "__main__":
    app()
