from __future__ import annotations

import os
import platform
import subprocess
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import click
import numpy as np
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from exporter import (
    GalleryItem,
    export_gallery_html,
    export_json,
    export_manifest_csv,
    export_manifest_json,
    export_png,
    export_txt,
)
from generator import DungeonQuality, RoomType, generate_dungeon, generate_dungeon_single

console = Console()


def _make_filename(seed: int, ext: str, ts: str) -> str:
    return f"dungeon_{ts}_seed{seed}.{ext}"


def _open_file(path: Path) -> None:
    system = platform.system()
    try:
        if system == "Windows":
            os.startfile(str(path))
        elif system == "Darwin":
            subprocess.run(["open", str(path)], check=False)
        else:
            subprocess.run(["xdg-open", str(path)], check=False)
    except Exception:
        console.print(f"[yellow]Could not open automatically: {path}[/yellow]")


def _room_type_counts(dungeon) -> dict[str, int]:
    counts = {"start": 0, "treasure": 0, "normal": 0}
    for room in dungeon.rooms:
        if room.room_type == RoomType.START:
            counts["start"] += 1
        elif room.room_type == RoomType.TREASURE:
            counts["treasure"] += 1
        else:
            counts["normal"] += 1
    return counts


def _print_dungeon_table(dungeon, quality: DungeonQuality) -> None:
    counts = _room_type_counts(dungeon)
    table = Table(title=f"Dungeon Seed={dungeon.seed}")
    table.add_column("Metric", style="bold")
    table.add_column("Value")
    table.add_row("Map Size", f"{dungeon.width} x {dungeon.height}")
    table.add_row("Total Rooms", str(len(dungeon.rooms)))
    table.add_row("Start Rooms", str(counts["start"]))
    table.add_row("Treasure Rooms", str(counts["treasure"]))
    table.add_row("Normal Rooms", str(counts["normal"]))
    table.add_row("Corridors", str(len(dungeon.corridors)))
    table.add_row("Avg Corridor Len", f"{quality.avg_corridor_length}")
    table.add_row("Dead Ends", str(quality.num_dead_ends))
    table.add_row("Map Coverage", f"{quality.map_coverage * 100:.1f}%")
    table.add_row("Score", f"[bold green]{quality.score:.2f}[/bold green]")
    console.print(table)


def _export_outputs(
    dungeon,
    quality: DungeonQuality,
    output_dir: Path,
    ts: str,
    no_png: bool,
    export_json_flag: bool,
) -> dict[str, str | None]:
    output_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, str | None] = {}

    txt_path = output_dir / _make_filename(dungeon.seed, "txt", ts)
    export_txt(dungeon, txt_path)
    result["txt"] = str(txt_path)

    png_path: str | None = None
    if not no_png:
        p = output_dir / _make_filename(dungeon.seed, "png", ts)
        export_png(dungeon, p)
        png_path = str(p)
    result["png"] = png_path

    json_path: str | None = None
    if export_json_flag:
        p = output_dir / _make_filename(dungeon.seed, "json", ts)
        export_json(dungeon, quality, p)
        json_path = str(p)
    result["json"] = json_path

    return result


def _print_saved(paths: dict[str, str | None], show: bool) -> None:
    console.print(f"[green]TXT saved:[/green] {paths['txt']}")
    if paths["png"]:
        console.print(f"[green]PNG saved:[/green] {paths['png']}")
        if show:
            _open_file(Path(paths["png"]))
    if paths["json"]:
        console.print(f"[green]JSON saved:[/green] {paths['json']}")


def _build_command_str(
    width: int, height: int, rooms: int, seed: int | None,
    min_rooms: int | None, max_dead_ends: int | None, min_corridor_length: int | None,
    export_json_flag: bool, no_png: bool,
) -> str:
    parts = ["dungeon-gen generate", f"--width {width}", f"--height {height}", f"--rooms {rooms}"]
    if seed is not None:
        parts.append(f"--seed {seed}")
    if min_rooms is not None:
        parts.append(f"--min-rooms {min_rooms}")
    if max_dead_ends is not None:
        parts.append(f"--max-dead-ends {max_dead_ends}")
    if min_corridor_length is not None:
        parts.append(f"--min-corridor-length {min_corridor_length}")
    if export_json_flag:
        parts.append("--json")
    if no_png:
        parts.append("--no-png")
    return " \\\n  ".join(parts)


def _make_manifest_entry(
    idx: int,
    dungeon,
    quality: DungeonQuality,
    paths: dict[str, str | None],
) -> dict[str, Any]:
    return {
        "index": idx,
        "seed": dungeon.seed,
        "width": dungeon.width,
        "height": dungeon.height,
        "num_rooms": len(dungeon.rooms),
        "num_treasure": sum(1 for r in dungeon.rooms if r.room_type == RoomType.TREASURE),
        "num_dead_ends": quality.num_dead_ends,
        "total_corridor_length": quality.total_corridor_length,
        "avg_corridor_length": quality.avg_corridor_length,
        "score": quality.score,
        "map_coverage": quality.map_coverage,
        "txt_path": paths["txt"] or "",
        "png_path": paths["png"] or "",
        "json_path": paths["json"] or "",
    }


def _print_filter_summary(
    discarded: Counter,
    kept: int,
) -> None:
    total_attempts = kept + sum(discarded.values())
    if total_attempts == 0:
        return
    table = Table(title="Generation & Filter Statistics")
    table.add_column("Item", style="bold")
    table.add_column("Count")
    table.add_row("Total Attempts", str(total_attempts))
    table.add_row("[green]Kept[/green]", f"[bold green]{kept}[/bold green]")
    table.add_row("[red]Discarded[/red]", f"[bold red]{sum(discarded.values())}[/bold red]")
    for reason, count in discarded.most_common():
        table.add_row(f"  · {reason}", str(count))
    console.print(table)


@click.group()
def main() -> None:
    """Dungeon Generator - BSP-based Roguelike level generation tool"""
    pass


@main.command()
@click.option("--width", default=80, type=int, help="Map width in cells")
@click.option("--height", default=60, type=int, help="Map height in cells")
@click.option("--rooms", default=10, type=int, help="Target number of rooms (affects BSP splitting)")
@click.option("--seed", default=None, type=int, help="Random seed for reproducibility")
@click.option(
    "--output",
    default=None,
    type=click.Path(),
    help="Output directory (single: ./output, batch: ./batch)",
)
@click.option("--no-png", is_flag=True, default=False, help="Skip PNG generation, only output TXT")
@click.option("--show", is_flag=True, default=False, help="Open PNG / gallery in system viewer")
@click.option("--count", default=1, type=int, help="Number of dungeons to generate (batch mode)")
@click.option("--min-rooms", default=None, type=int, help="Discard maps with fewer rooms than this")
@click.option("--max-dead-ends", default=None, type=int, help="Discard maps with more dead ends than this")
@click.option(
    "--min-corridor-length",
    default=None,
    type=int,
    help="Discard maps with shorter total corridor length",
)
@click.option(
    "--json",
    "export_json_flag",
    is_flag=True,
    default=False,
    help="Also export JSON data for game editors",
)
@click.option(
    "--index/--no-index",
    default=True,
    help="Output index manifest (CSV + JSON) in batch mode (default: on)",
)
@click.option(
    "--gallery/--no-gallery",
    default=True,
    help="Output interactive HTML gallery in batch mode (default: on)",
)
@click.option("--max-retries", default=500, type=int, help="Max total generation attempts")
def generate(
    width: int,
    height: int,
    rooms: int,
    seed: int | None,
    output: str | None,
    no_png: bool,
    show: bool,
    count: int,
    min_rooms: int | None,
    max_dead_ends: int | None,
    min_corridor_length: int | None,
    export_json_flag: bool,
    index: bool,
    gallery: bool,
    max_retries: int,
) -> None:
    """Generate dungeon level(s) using BSP algorithm"""
    has_filters = any(x is not None for x in (min_rooms, max_dead_ends, min_corridor_length))

    is_batch = count > 1

    if output is not None:
        base_output = Path(output)
    elif is_batch:
        base_output = Path("./batch/")
    else:
        base_output = Path("./output/")

    ts_now = datetime.now().strftime("%Y%m%d_%H%M%S")

    if is_batch:
        base_output.mkdir(parents=True, exist_ok=True)
        console.print(
            Panel(
                f"[bold]Batch generation: {count} dungeons[/bold]\n"
                f"Output: {base_output.resolve()}\n"
                f"Filters: min_rooms={min_rooms}  max_dead_ends={max_dead_ends}  "
                f"min_corridor={min_corridor_length}"
            )
        )

        kept_entries: list[dict[str, Any]] = []
        gallery_items: list[GalleryItem] = []
        discarded: Counter = Counter()
        kept_count = 0
        attempt = 0

        base_rng = np.random.default_rng(seed if seed is not None else None)

        while kept_count < count and attempt < max_retries:
            attempt += 1
            s = (
                seed + attempt * 7919
                if seed is not None
                else int(base_rng.integers(0, 2**31))
            )

            try:
                result = generate_dungeon_single(
                    width,
                    height,
                    rooms,
                    s,
                    min_rooms=min_rooms,
                    max_dead_ends=max_dead_ends,
                    min_corridor_length=min_corridor_length,
                )
            except Exception as exc:
                discarded[f"exception: {type(exc).__name__}"] += 1
                continue

            if not result.ok or result.dungeon is None or result.quality is None:
                if result.reason:
                    discarded[result.reason] += 1
                else:
                    discarded["unknown"] += 1
                continue

            dungeon = result.dungeon
            quality = result.quality

            kept_count += 1
            console.print(
                f"\n[bold magenta]--- Dungeon {kept_count}/{count} "
                f"(attempt {attempt}/{max_retries}) ---[/bold magenta]"
            )
            console.print(
                f"[bold cyan]Generating dungeon[/bold cyan]  "
                f"size={width}x{height}  target_rooms≈{rooms}  seed={s}"
            )
            _print_dungeon_table(dungeon, quality)

            paths = _export_outputs(
                dungeon, quality, base_output, ts_now, no_png, export_json_flag
            )
            _print_saved(paths, show=False)

            entry = _make_manifest_entry(kept_count, dungeon, quality, paths)
            kept_entries.append(entry)

            if gallery:
                gallery_items.append(
                    GalleryItem(
                        seed=dungeon.seed,
                        score=quality.score,
                        score_breakdown=quality.score_breakdown,
                        num_rooms=len(dungeon.rooms),
                        num_treasure=sum(
                            1 for r in dungeon.rooms if r.room_type == RoomType.TREASURE
                        ),
                        num_dead_ends=quality.num_dead_ends,
                        total_corridor_length=quality.total_corridor_length,
                        avg_corridor_length=quality.avg_corridor_length,
                        num_corridors=len(dungeon.corridors),
                        map_coverage=quality.map_coverage,
                        width=dungeon.width,
                        height=dungeon.height,
                        txt_path=paths["txt"] or "",
                        png_path=paths["png"],
                        json_path=paths["json"],
                        command=_build_command_str(
                            width, height, rooms, dungeon.seed,
                            min_rooms, max_dead_ends, min_corridor_length,
                            export_json_flag, no_png,
                        ),
                        dungeon=dungeon if not no_png else None,
                    )
                )

        if kept_count < count or discarded:
            _print_filter_summary(discarded, kept_count)
            if kept_count < count:
                console.print(
                    f"[yellow]Warning: only {kept_count}/{count} maps passed filters "
                    f"after {attempt} attempts. "
                    f"Try relaxing filters or increasing --max-retries.[/yellow]"
                )

        generated_files: list[Path] = []

        batch_meta: dict[str, Any] = {
            "width": width,
            "height": height,
            "rooms": rooms,
            "filters": {
                "min_rooms": min_rooms,
                "max_dead_ends": max_dead_ends,
                "min_corridor_length": min_corridor_length,
            },
            "total_attempts": attempt,
            "kept": kept_count,
            "discarded": sum(discarded.values()),
            "discard_reasons": dict(discarded.most_common()),
        }

        if index and kept_entries:
            csv_path = base_output / f"_index_{ts_now}.csv"
            json_path = base_output / f"_index_{ts_now}.json"
            export_manifest_csv(kept_entries, csv_path)
            export_manifest_json(kept_entries, json_path, batch_meta=batch_meta)
            console.print(f"\n[cyan]Index CSV:[/cyan] {csv_path}")
            console.print(f"[cyan]Index JSON:[/cyan] {json_path}")
            generated_files += [csv_path, json_path]

            score_table = Table(title="Top Scored Maps")
            score_table.add_column("Rank", style="bold")
            score_table.add_column("Seed")
            score_table.add_column("Rooms")
            score_table.add_column("Score", style="green")
            score_table.add_column("File")
            for i, entry in enumerate(
                sorted(kept_entries, key=lambda e: e["score"], reverse=True)[:10],
                1,
            ):
                fname = (
                    Path(entry["png_path"]).name
                    if entry["png_path"]
                    else Path(entry["txt_path"]).name
                )
                score_table.add_row(
                    str(i),
                    str(entry["seed"]),
                    str(entry["num_rooms"]),
                    f"{entry['score']:.2f}",
                    fname,
                )
            console.print(score_table)

        if gallery and gallery_items:
            gallery_path = base_output / f"_gallery_{ts_now}.html"
            export_gallery_html(
                gallery_items,
                gallery_path,
                title=f"Dungeon Gallery {ts_now} ({kept_count} maps, {width}x{height})",
                batch_meta=batch_meta,
            )
            console.print(f"[cyan]HTML Gallery:[/cyan] {gallery_path}")
            generated_files.append(gallery_path)

        console.print(
            Panel(
                f"[bold green]Batch complete![/bold green]  "
                f"{kept_count} dungeons saved to {base_output}"
            )
        )

        if show and generated_files:
            for gf in generated_files:
                if gf.suffix == ".html":
                    _open_file(gf)
                    break
    else:
        if seed is None:
            seed = int(np.random.default_rng().integers(0, 2**31))

        console.print(
            f"[bold cyan]Generating dungeon[/bold cyan]  "
            f"size={width}x{height}  target_rooms≈{rooms}  seed={seed}"
        )

        discarded: Counter = Counter()
        dungeon = None
        quality = None
        for attempt in range(max_retries):
            s = seed + attempt * 7919
            result = generate_dungeon_single(
                width,
                height,
                rooms,
                s,
                min_rooms=min_rooms,
                max_dead_ends=max_dead_ends,
                min_corridor_length=min_corridor_length,
            )
            if result.ok and result.dungeon and result.quality:
                dungeon = result.dungeon
                quality = result.quality
                dungeon.seed = seed
                break
            if result.reason:
                discarded[result.reason] += 1

        if dungeon is None or quality is None:
            fallback_d, fallback_q = generate_dungeon(
                width, height, rooms, seed, max_retries=max_retries
            )
            dungeon = fallback_d
            quality = fallback_q
            console.print(
                f"[yellow]Warning: filters could not be satisfied; saved best-effort fallback.[/yellow]"
            )

        if has_filters and discarded:
            _print_filter_summary(discarded, 1)

        _print_dungeon_table(dungeon, quality)

        base_output.mkdir(parents=True, exist_ok=True)
        paths = _export_outputs(
            dungeon, quality, base_output, ts_now, no_png, export_json_flag
        )
        _print_saved(paths, show)


if __name__ == "__main__":
    main()
