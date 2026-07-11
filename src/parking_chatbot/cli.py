"""Terminal chat interface for the SmartPark assistant.

Run with:  poetry run parking-chat
(Requires the vector store and dynamic DB to be built first: `poetry run parking-ingest`.)
"""
from __future__ import annotations

from rich.console import Console
from rich.panel import Panel

from .chatbot import Chatbot

console = Console()

WELCOME = (
    "[bold cyan]SmartPark Central assistant[/bold cyan]\n"
    "Ask me about the garage (location, prices, opening hours, availability, EV "
    "charging, rules) or say 'I want to book a parking space'.\n"
    "Type [bold]exit[/bold] or [bold]quit[/bold] to leave."
)


def main() -> None:
    console.print(Panel(WELCOME, expand=False))
    bot = Chatbot(thread_id="cli-session")
    while True:
        try:
            user = console.input("[bold green]You:[/bold green] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Goodbye![/dim]")
            break
        if user.lower() in {"exit", "quit"}:
            console.print("[dim]Goodbye![/dim]")
            break
        if not user:
            continue
        try:
            reply = bot.chat(user)
        except Exception as exc:  # keep the REPL alive on transient errors
            console.print(f"[red]Error:[/red] {exc}")
            continue
        console.print(f"[bold blue]Assistant:[/bold blue] {reply}")


if __name__ == "__main__":
    main()
