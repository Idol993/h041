from __future__ import annotations

from pathlib import Path

import numpy as np

from generator import DungeonMap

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
