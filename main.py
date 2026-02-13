"""
Multi-Step AI Agent — Interactive Chat
=======================================
Run with:  python main.py
"""

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.text import Text

from app.agent.agent import create_agent, get_memory_manager, TOOL_MAP

console = Console()


def print_banner():
    """Display a startup banner."""
    banner = Text.from_markup(
        "[bold cyan]🤖 Multi-Step AI Agent[/bold cyan]\n"
        "[dim]Powered by LangChain • Plan-and-Execute Architecture[/dim]\n"
        "[dim]Tools: PDF · SQL · CSV · Web Search · Email[/dim]\n"
        "[dim]Commands: /clear (reset memory) • /tools (list tools) • /quit (exit)[/dim]"
    )
    console.print(Panel(banner, border_style="cyan", padding=(1, 2)))


def print_tools():
    """Print available tools."""
    tools_text = (
        "**Available Tools:**\n\n"
        "1. `extract_pdf_text` — Extract raw text from a PDF file\n"
        "2. `summarize_text` — Summarize any text content\n"
        "3. `query_sqlite` — Run SQL on a SQLite database\n"
        "4. `read_csv` — Read and display a CSV file\n"
        "5. `search_google` — Search the web for information\n"
        "6. `scrape_url` — Visit a website and extract its content\n"
        "7. `generate_and_email_report` — Create a PDF report and email it\n"
        "8. `summarize_pdf_and_email` — Summarize a PDF and email it (all-in-one)\n\n"
        "*Just ask naturally — the agent plans and executes multi-step tasks!*"
    )
    console.print(Markdown(tools_text))


def make_step_callback():
    """Create a callback to display execution progress."""
    status_handle = [None]  # mutable reference

    def on_step(step_num, tool_name, status):
        if status == "planning":
            console.print(f"  [dim cyan]📋 Planning steps...[/dim cyan]")
        elif status == "running":
            console.print(f"  [dim yellow]⚙ Step {step_num}:[/dim yellow] [dim]{tool_name}[/dim]")
        elif status == "done":
            console.print(f"  [dim green]✓ Step {step_num} complete[/dim green]")

    return on_step


def main():
    """Run the interactive chat loop."""
    print_banner()
    console.print()

    # Initialize agent
    with console.status("[bold green]Starting agent...", spinner="dots"):
        agent = create_agent()
        memory = get_memory_manager()

    console.print("[green]✓[/green] Agent ready!\n")

    # Chat loop
    while True:
        try:
            user_input = console.input("[bold blue]You:[/bold blue] ").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye! 👋[/dim]")
            break

        if not user_input:
            continue

        # ── Slash commands ────────────────────────────────────────
        if user_input.lower() == "/quit":
            console.print("[dim]Goodbye! 👋[/dim]")
            break
        elif user_input.lower() == "/clear":
            memory.clear()
            console.print("[yellow]Memory cleared.[/yellow]\n")
            continue
        elif user_input.lower() == "/tools":
            print_tools()
            console.print()
            continue

        # ── Send to agent ─────────────────────────────────────────
        on_step = make_step_callback()

        console.print()
        try:
            answer = agent.chat(user_input, on_step=on_step)
        except Exception as e:
            answer = f"Error: {e}"

        # Display response
        console.print()
        console.print(Panel(
            Markdown(answer),
            title="[bold green]Agent[/bold green]",
            border_style="green",
            padding=(1, 2),
        ))
        console.print()


if __name__ == "__main__":
    main()