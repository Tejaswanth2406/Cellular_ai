"""
CDCF — Constraint-Driven Cognitive Field
=========================================
Entry point. Supports three modes:

  python main.py                    # interactive CLI
  python main.py --demo             # run preset demo queries
  python main.py --api              # start FastAPI server
  python main.py --swarm "query"    # run swarm deliberation
  python main.py --evolve           # run evolution cycle
"""

from __future__ import annotations
import asyncio
import argparse
import sys
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.table import Table
from rich import box

console = Console()

DEMO_QUERIES = [
    "How should I build a fusion reactor startup?",
    "Design a civilization that survives 100,000 years.",
    "What are the most critical unsolved problems in AI safety?",
    "Design a comprehensive net-zero emissions strategy for 2050.",
]


def display_banner():
    console.print(Panel(
        "[bold cyan]Constraint-Driven Cognitive Field[/bold cyan]  [dim]v1.0[/dim]\n"
        "[dim]Intelligence emerges from field dynamics, not fixed agents.[/dim]",
        border_style="cyan", padding=(0, 2)
    ))


async def run_interactive(system):
    display_banner()
    console.print("[bold green]Interactive Mode[/bold green] — type [bold]exit[/bold] to quit\n")
    while True:
        try:
            query = console.input("[bold yellow]Query >[/bold yellow] ").strip()
            if query.lower() in ("exit", "quit", "q"):
                break
            if not query:
                continue
            await process_and_display(system, query)
        except KeyboardInterrupt:
            break


async def run_demo(system):
    display_banner()
    for query in DEMO_QUERIES:
        console.print(f"\n[bold cyan]Demo:[/bold cyan] {query}\n")
        await process_and_display(system, query)
        console.print()


async def process_and_display(system, query: str):
    from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
    with Progress(SpinnerColumn(), TextColumn("{task.description}"),
                  TimeElapsedColumn(), console=console, transient=True) as p:
        task = p.add_task("[cyan]Field processing...", total=None)
        result = await system.field.process(query)
        p.update(task, completed=True)

    # Stats table
    t = Table(box=box.SIMPLE, show_header=False, padding=(0, 1))
    t.add_column("Key",   style="dim",        width=26)
    t.add_column("Value", style="bold white",  width=20)
    t.add_row("Confidence",            f"{result.confidence:.1%}")
    t.add_row("Trajectories run",      str(result.trajectories_run))
    t.add_row("Trajectories survived", str(result.trajectories_survived))
    t.add_row("Field iterations",      str(result.iterations))
    t.add_row("Memory hits",           str(result.memory_hits))
    t.add_row("Tool calls",            str(result.tool_calls_made))
    t.add_row("Constraint violations", str(result.constraint_violations))
    t.add_row("Elapsed",               f"{result.elapsed_s:.3f}s")
    console.print(t)

    if result.warnings:
        for w in result.warnings[:3]:
            console.print(f"  [yellow]⚠ {w}[/yellow]")

    console.print(Markdown(result.answer))


async def run_swarm(system, query: str):
    display_banner()
    from core.models import AgentRole
    console.print(f"[bold cyan]Swarm Query:[/bold cyan] {query}\n")
    roles = [AgentRole.REASONING, AgentRole.SAFETY,
             AgentRole.ADVERSARIAL, AgentRole.SYNTHESIS, AgentRole.RETRIEVAL]
    consensus = await system.swarm.deliberate(query, roles)

    t = Table(title="Swarm Consensus", box=box.ROUNDED, border_style="cyan")
    t.add_column("Role",       style="bold yellow", width=14)
    t.add_column("Position",   width=45)
    t.add_column("Confidence", justify="center", width=12)
    for v in consensus.votes[-len(roles):]:
        t.add_row(v.role.value, v.position[:43], f"{v.confidence:.1%}")
    console.print(t)
    console.print(f"\n[bold green]Consensus:[/bold green] {consensus.winning_position}")
    console.print(f"[bold]Agreement:[/bold] {consensus.agreement_rate:.1%} | "
                  f"[bold]Confidence:[/bold] {consensus.consensus_confidence:.1%} | "
                  f"[bold]Rounds:[/bold] {consensus.rounds}")


async def run_evolve(system):
    display_banner()
    console.print("[bold cyan]Running evolution cycle...[/bold cyan]\n")
    report = system.evolution.evolve()
    console.print(f"[bold]Generation:[/bold] {report.generation}")
    console.print(f"[bold]Population:[/bold] {report.population_size}")
    console.print(f"[bold]Survivors:[/bold]  {report.survivors}")
    console.print(f"[bold]Offspring:[/bold]  {report.new_offspring}")
    console.print(f"[bold]Best fitness:[/bold] {report.best_fitness:.4f}")
    console.print(f"[bold]Avg fitness:[/bold]  {report.avg_fitness:.4f}")
    console.print(f"[bold]Dominant role:[/bold] {report.dominant_role}")
    if report.improvements:
        console.print("\n[bold green]Improvements:[/bold green]")
        for imp in report.improvements:
            console.print(f"  • {imp}")


def run_api(system):
    try:
        import uvicorn
        from api.routes import create_app
        app = create_app(system)
        console.print("[bold green]Starting CDCF API server...[/bold green]")
        console.print("[dim]Docs available at: http://localhost:8000/docs[/dim]")
        uvicorn.run(app, host="0.0.0.0", port=8000)
    except ImportError:
        console.print("[red]uvicorn not installed. Run: pip install uvicorn fastapi[/red]")
        sys.exit(1)


async def main_async(args):
    from core.system import CDCFSystem
    system = CDCFSystem()
    await system.initialize()

    try:
        if args.demo:
            await run_demo(system)
        elif args.swarm:
            await run_swarm(system, args.swarm)
        elif args.evolve:
            await run_evolve(system)
        elif args.api:
            await system.shutdown()     # release async handles before uvicorn takes over
            run_api(system)             # blocking
            return
        else:
            await run_interactive(system)
    finally:
        await system.shutdown()


def main():
    parser = argparse.ArgumentParser(
        description="CDCF — Constraint-Driven Cognitive Field"
    )
    parser.add_argument("--demo",   action="store_true",  help="Run preset demo queries")
    parser.add_argument("--api",    action="store_true",  help="Start FastAPI REST server")
    parser.add_argument("--swarm",  metavar="QUERY",      help="Run swarm deliberation on QUERY")
    parser.add_argument("--evolve", action="store_true",  help="Run one evolution cycle")
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
