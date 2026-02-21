from __future__ import annotations
from rich.console import Console

console = Console()

def info(msg: str) -> None:
    console.print(f"[bold cyan][INFO][/bold cyan] {msg}")

def warn(msg: str) -> None:
    console.print(f"[bold yellow][WARN][/bold yellow] {msg}")

def err(msg: str) -> None:
    console.print(f"[bold red][ERR][/bold red] {msg}")
