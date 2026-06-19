from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from generator import DungeonMap, DungeonQuality, Room, RoomType

COLOR_WALL = (0x2D, 0x2D, 0x2D)
COLOR_FLOOR = (0x80, 0x80, 0x80)
COLOR_START = (0x00, 0x80, 0xFF)
COLOR_TREASURE = (0xFF, 0xD7, 0x00)
COLOR_CORRIDOR = (0xFF, 0xFF, 0xFF)

CHAR_WALL = "#"
CHAR_FLOOR = "."
CHAR_START = "S"
CHAR_TREASURE = "T"
CHAR_CORRIDOR = "."


def _cell_to_rgb(cell_value: int) -> tuple[int, int, int]:
    mapping = {
        DungeonMap.WALL: COLOR_WALL,
        DungeonMap.FLOOR: COLOR_FLOOR,
        DungeonMap.START: COLOR_START,
        DungeonMap.TREASURE: COLOR_TREASURE,
        DungeonMap.CORRIDOR: COLOR_CORRIDOR,
    }
    return mapping.get(cell_value, COLOR_WALL)


def _room_type_name(room_type: RoomType) -> str:
    mapping = {
        RoomType.NORMAL: "normal",
        RoomType.START: "start",
        RoomType.TREASURE: "treasure",
    }
    return mapping.get(room_type, "normal")


def export_png(dungeon: DungeonMap, path: Path) -> Path:
    try:
        from PIL import Image
    except ImportError:
        raise RuntimeError("Pillow is required for PNG export. Install with: pip install Pillow")

    path.parent.mkdir(parents=True, exist_ok=True)

    img_data = np.zeros((dungeon.height, dungeon.width, 3), dtype=np.uint8)
    for y in range(dungeon.height):
        for x in range(dungeon.width):
            img_data[y, x] = _cell_to_rgb(dungeon.grid[y, x])

    img = Image.fromarray(img_data, "RGB")
    img.save(str(path))
    return path


def export_txt(dungeon: DungeonMap, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)

    mapping = {
        DungeonMap.WALL: CHAR_WALL,
        DungeonMap.FLOOR: CHAR_FLOOR,
        DungeonMap.START: CHAR_START,
        DungeonMap.TREASURE: CHAR_TREASURE,
        DungeonMap.CORRIDOR: CHAR_CORRIDOR,
    }

    lines: list[str] = []
    for y in range(dungeon.height):
        row_chars: list[str] = []
        for x in range(dungeon.width):
            row_chars.append(mapping.get(dungeon.grid[y, x], CHAR_WALL))
        lines.append("".join(row_chars))

    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def export_json(dungeon: DungeonMap, quality: DungeonQuality, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)

    data: dict[str, Any] = {
        "seed": dungeon.seed,
        "size": {"width": dungeon.width, "height": dungeon.height},
        "quality": {
            "num_rooms": quality.num_rooms,
            "num_treasure": quality.num_treasure,
            "num_corridors": quality.num_corridors,
            "total_corridor_length": quality.total_corridor_length,
            "avg_corridor_length": quality.avg_corridor_length,
            "num_dead_ends": quality.num_dead_ends,
            "room_area_total": quality.room_area_total,
            "room_area_avg": quality.room_area_avg,
            "map_coverage": quality.map_coverage,
            "score": quality.score,
        },
        "start": None,
        "treasures": [],
        "rooms": [],
        "corridors": [],
    }

    for room in dungeon.rooms:
        room_entry = {
            "type": _room_type_name(room.room_type),
            "x": room.x,
            "y": room.y,
            "width": room.w,
            "height": room.h,
            "center": list(room.center),
            "area": room.area,
        }
        data["rooms"].append(room_entry)
        if room.room_type == RoomType.START:
            data["start"] = {
                "x": room.x,
                "y": room.y,
                "width": room.w,
                "height": room.h,
                "center": list(room.center),
            }
        elif room.room_type == RoomType.TREASURE:
            data["treasures"].append(
                {
                    "x": room.x,
                    "y": room.y,
                    "width": room.w,
                    "height": room.h,
                    "center": list(room.center),
                }
            )

    for corridor in dungeon.corridors:
        path_cells = sorted(corridor.cells)
        data["corridors"].append(
            {
                "length": corridor.length,
                "cells": [list(c) for c in path_cells],
            }
        )

    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def export_manifest_csv(entries: list[Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "index",
        "seed",
        "width",
        "height",
        "num_rooms",
        "num_treasure",
        "num_dead_ends",
        "total_corridor_length",
        "avg_corridor_length",
        "score",
        "map_coverage",
        "txt_path",
        "png_path",
        "json_path",
    ]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for entry in entries:
            writer.writerow(
                {
                    "index": entry["index"],
                    "seed": entry["seed"],
                    "width": entry["width"],
                    "height": entry["height"],
                    "num_rooms": entry["num_rooms"],
                    "num_treasure": entry["num_treasure"],
                    "num_dead_ends": entry["num_dead_ends"],
                    "total_corridor_length": entry["total_corridor_length"],
                    "avg_corridor_length": entry["avg_corridor_length"],
                    "score": entry["score"],
                    "map_coverage": entry["map_coverage"],
                    "txt_path": entry["txt_path"],
                    "png_path": entry.get("png_path") or "",
                    "json_path": entry.get("json_path") or "",
                }
            )
    return path


def export_manifest_json(entries: list[Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
