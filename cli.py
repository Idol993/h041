from __future__ import annotations

import os
import platform
import subprocess
from datetime import datetime
from pathlib import Path

import click
import numpy as np
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from exporter import export_png, export_txt
from generator import generate_dungeon

console = Console()


def _make_filename(seed: int, ext: str) -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"dungeon_{ts}_seed{seed}.{ext}"


def _open_image(path: Path) -> None:
    system = platform.system()
    try:
        if system == "Windows":
            os.startfile(str(path))
        elif system == "Darwin":
            subprocess.run(["open", str(path)], check=False)
        else:
            subprocess.run(["xdg-open", str(path)], check=False)
    except Exception:
        console.print(f"[yellow]Could not open image automatically. File saved at: {path}[/yellow]")


def _generate_one(width: int, height: int, rooms: int, seed: int, output_dir: Path, no_png: bool, show: bool) -> None:
    console.print(f"[bold cyan]Generating dungeon[/bold cyan]  size={width}x{height}  rooms≈{rooms}  seed={seed}")

    dungeon = generate_dungeon(width, height, rooms, seed)

    room_type_counts = {"start": 0, "treasure": 0, "normal": 0}
    from generator import RoomType
    for room in dungeon.rooms:
        if room.room_type == RoomType.START:
            room_type_counts["start"] += 1
        elif room.room_type == RoomType.TREASURE:
            room_type_counts["treasure"] += 1
        else:
            room_type_counts["normal"] += 1

    table = Table(title=f"Dungeon Seed={seed}")
    table.add_column("Metric", style="bold")
    table.add_column("Value")
    table.add_row("Map Size", f"{width} x {height}")
    table.add_row("Total Rooms", str(len(dungeon.rooms)))
    table.add_row("Start Rooms", str(room_type_counts["start"]))
    table.add_row("Treasure Rooms", str(room_type_counts["treasure"]))
    table.add_row("Normal Rooms", str(room_type_counts["normal"]))
    table.add_row("Corridors", str(len(dungeon.corridors)))
    console.print(table)

    output_dir.mkdir(parents=True, exist_ok=True)

    txt_path = output_dir / _make_filename(seed, "txt")
    export_txt(dungeon, txt_path)
    console.print(f"[green]TXT saved:[/green] {txt_path}")

    if not no_png:
        png_path = output_dir / _make_filename(seed, "png")
        export_png(dungeon, png_path)
        console.print(f"[green]PNG saved:[/green] {png_path}")
        if show:
            _open_image(png_path)


@click.group()
def main() -> None:
    """Dungeon Generator - BSP-based Roguelike level generation tool"""
    pass


@main.command()
@click.option("--width", default=80, type=int, help="Map width in cells")
@click.option("--height", default=60, type=int, help="Map height in cells")
@click.option("--rooms", default=10, type=int, help="Approximate number of rooms (controls BSP splitting)")
@click.option("--seed", default=None, type=int, help="Random seed for reproducibility")
@click.option("--output", default="./output/", type=click.Path(), help="Output directory")
@click.option("--no-png", is_flag=True, default=False, help="Skip PNG generation, only output TXT")
@click.option("--show", is_flag=True, default=False, help="Open PNG in system viewer after generation")
@click.option("--count", default=1, type=int, help="Number of dungeons to generate (batch mode)")
def generate(width: int, height: int, rooms: int, seed: int | None, output: str, no_png: bool, show: bool, count: int) -> None:
    """Generate dungeon level(s) using BSP algorithm"""
    output_dir = Path(output)

    if count > 1:
        actual_output = output_dir if str(output_dir) != "." else Path("./batch/")
        actual_output.mkdir(parents=True, exist_ok=True)
        console.print(Panel(f"[bold]Batch generation: {count} dungeons[/bold]"))

        for i in range(count):
            s = seed + i if seed is not None else int(np.random.default_rng().integers(0, 2**31))
            console.print(f"\n[bold magenta]--- Dungeon {i + 1}/{count} ---[/bold magenta]")
            _generate_one(width, height, rooms, s, actual_output, no_png, show=False)

        console.print(Panel(f"[bold green]Batch complete! {count} dungeons saved to {actual_output}[/bold green]"))
    else:
        if seed is None:
            seed = int(np.random.default_rng().integers(0, 2**31))
        _generate_one(width, height, rooms, seed, output_dir, no_png, show)


if __name__ == "__main__":
    main()
