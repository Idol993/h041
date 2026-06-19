from __future__ import annotations

import base64
import csv
import html
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from generator import DungeonMap, DungeonQuality, RoomType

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


def _render_png_bytes(dungeon: DungeonMap) -> bytes | None:
    try:
        from PIL import Image
    except ImportError:
        return None
    img_data = np.zeros((dungeon.height, dungeon.width, 3), dtype=np.uint8)
    for y in range(dungeon.height):
        for x in range(dungeon.width):
            img_data[y, x] = _cell_to_rgb(dungeon.grid[y, x])
    img = Image.fromarray(img_data, "RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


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
        data["corridors"].append(
            {
                "from": list(corridor.from_center),
                "to": list(corridor.to_center),
                "length": corridor.length,
                "cells": [list(c) for c in corridor.path],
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


@dataclass
class GalleryItem:
    seed: int
    score: float
    num_rooms: int
    num_treasure: int
    num_dead_ends: int
    total_corridor_length: int
    avg_corridor_length: float
    map_coverage: float
    width: int
    height: int
    txt_path: str
    png_path: str | None
    json_path: str | None
    dungeon: DungeonMap | None = None


def _item_dict(g: GalleryItem) -> dict[str, Any]:
    return {
        "seed": g.seed,
        "score": g.score,
        "num_rooms": g.num_rooms,
        "num_treasure": g.num_treasure,
        "num_dead_ends": g.num_dead_ends,
        "total_corridor_length": g.total_corridor_length,
        "avg_corridor_length": g.avg_corridor_length,
        "map_coverage": g.map_coverage,
        "width": g.width,
        "height": g.height,
        "txt_path": g.txt_path,
        "png_path": g.png_path,
        "json_path": g.json_path,
    }


def export_gallery_html(
    items: list[GalleryItem],
    path: Path,
    *,
    title: str = "Dungeon Gallery",
) -> Path:
    """Generate an interactive HTML gallery with sortable columns, thumbnails, and file links."""
    path.parent.mkdir(parents=True, exist_ok=True)

    rows: list[str] = []
    for g in items:
        thumb = ""
        if g.dungeon is not None:
            png_bytes = _render_png_bytes(g.dungeon)
            if png_bytes:
                thumb = base64.b64encode(png_bytes).decode("ascii")

        score_class = "good" if g.score >= 90 else ("mid" if g.score >= 70 else "low")

        file_links: list[str] = []
        file_links.append(f'<a href="{html.escape(g.txt_path)}" target="_blank" class="flink">TXT</a>')
        if g.png_path:
            file_links.append(f'<a href="{html.escape(g.png_path)}" target="_blank" class="flink">PNG</a>')
        if g.json_path:
            file_links.append(f'<a href="{html.escape(g.json_path)}" target="_blank" class="flink">JSON</a>')

        img_html = ""
        if thumb:
            if g.png_path:
                img_html = f'<a href="{html.escape(g.png_path)}" target="_blank"><img src="data:image/png;base64,{thumb}" alt="seed {g.seed}" class="thumb"></a>'
            else:
                img_html = f'<img src="data:image/png;base64,{thumb}" alt="seed {g.seed}" class="thumb">'
        else:
            img_html = '<div class="thumb no-png">(no PNG)</div>'

        rows.append(
            f"""<tr class="row"
 data-score="{g.score}"
 data-rooms="{g.num_rooms}"
 data-treasure="{g.num_treasure}"
 data-deadends="{g.num_dead_ends}"
 data-corridor="{g.total_corridor_length}"
 data-seed="{g.seed}"
 data-coverage="{g.map_coverage}">
  <td class="thumbcell">{img_html}</td>
  <td class="seed">{g.seed}</td>
  <td class="num">{g.num_rooms}</td>
  <td class="num">{g.num_treasure}</td>
  <td class="num">{g.num_dead_ends}</td>
  <td class="num">{g.total_corridor_length}</td>
  <td class="score {score_class}">{g.score:.2f}</td>
  <td class="links">{' '.join(file_links)}</td>
</tr>"""
        )

    items_json = json.dumps([_item_dict(g) for g in items], ensure_ascii=False)

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{html.escape(title)}</title>
<style>
  body {{ font-family: -apple-system, "Segoe UI", Roboto, sans-serif; background:#1e1e1e; color:#e0e0e0; margin:16px; }}
  h1 {{ color:#ffd700; font-size:1.3em; margin-bottom:12px; }}
  .toolbar {{ margin-bottom:12px; display:flex; flex-wrap:wrap; gap:8px; align-items:center; }}
  .toolbar label {{ color:#aaa; font-size:0.85em; }}
  .toolbar button {{ background:#333; color:#eee; border:1px solid #555; padding:4px 10px; border-radius:4px; cursor:pointer; font-size:0.85em; }}
  .toolbar button:hover {{ background:#444; }}
  .toolbar button.active {{ background:#0080ff; border-color:#0080ff; }}
  table {{ border-collapse:collapse; width:100%; }}
  th, td {{ border:1px solid #333; padding:6px 10px; text-align:left; font-size:0.85em; vertical-align:top; }}
  th {{ background:#2a2a2a; color:#ccc; cursor:pointer; user-select:none; position:sticky; top:0; }}
  th:hover {{ background:#333; }}
  th .arrow {{ color:#ffd700; margin-left:4px; }}
  tr.row:nth-child(even) {{ background:#262626; }}
  tr.row:hover {{ background:#2d3e50; }}
  td.thumb {{ width:160px; }}
  .thumb {{ width:160px; height:auto; image-rendering:pixelated; border:1px solid #444; background:#2d2d2d; display:block; }}
  .thumb.no-png {{ width:160px; height:100px; display:flex; align-items:center; justify-content:center; color:#888; font-size:0.8em; }}
  td.seed {{ font-family: monospace; color:#88ccff; }}
  td.num {{ text-align:center; }}
  td.score.good {{ color:#7fff7f; font-weight:bold; }}
  td.score.mid {{ color:#ffd700; font-weight:bold; }}
  td.score.low {{ color:#ff7f7f; font-weight:bold; }}
  td.links {{ white-space:nowrap; }}
  a.flink {{ color:#88ccff; margin-right:8px; text-decoration:none; }}
  a.flink:hover {{ text-decoration:underline; }}
</style>
</head>
<body>
<h1>{html.escape(title)} — {len(items)} maps</h1>
<div class="toolbar">
  <span>Sort by:</span>
  <button data-sort="score" class="sort-btn active">Score ↓</button>
  <button data-sort="rooms" class="sort-btn">Rooms</button>
  <button data-sort="treasure" class="sort-btn">Treasure</button>
  <button data-sort="deadends" class="sort-btn">Dead Ends ↑</button>
  <button data-sort="corridor" class="sort-btn">Corridor Len</button>
  <button data-sort="seed" class="sort-btn">Seed</button>
  <span style="margin-left:12px;">
    <label>Min rooms: <input type="number" id="min-rooms" value="0" min="0" style="width:60px;"></label>
    <label>Min score: <input type="number" id="min-score" value="0" min="0" max="100" step="0.1" style="width:60px;"></label>
    <label>Max dead ends: <input type="number" id="max-deadends" value="" style="width:60px;"></label>
    <button id="reset-filters">Reset</button>
  </span>
</div>
<table id="gallery">
  <thead>
    <tr>
      <th>Preview</th>
      <th data-col="seed">Seed</th>
      <th data-col="rooms">Rooms</th>
      <th data-col="treasure">Treasure</th>
      <th data-col="deadends">Dead Ends</th>
      <th data-col="corridor">Corridor</th>
      <th data-col="score">Score</th>
      <th>Files</th>
    </tr>
  </thead>
  <tbody>
    {''.join(rows)}
  </tbody>
</table>
<script>
(function () {{
  const tbody = document.querySelector('#gallery tbody');
  const rows = Array.from(tbody.querySelectorAll('tr.row'));
  let currentSort = {{ key: 'score', desc: true }};

  function getVal(row, key) {{
    const v = row.getAttribute('data-' + key);
    if (v === null) return 0;
    const n = parseFloat(v);
    return isNaN(n) ? v : n;
  }}

  function applyFilters() {{
    const minRooms = parseInt(document.getElementById('min-rooms').value) || 0;
    const minScore = parseFloat(document.getElementById('min-score').value) || 0;
    const maxDeRaw = document.getElementById('max-deadends').value;
    const maxDead = maxDeRaw === '' ? null : parseInt(maxDeRaw);
    rows.forEach(r => {{
      const rooms = parseFloat(r.getAttribute('data-rooms'));
      const score = parseFloat(r.getAttribute('data-score'));
      const de = parseFloat(r.getAttribute('data-deadends'));
      const ok = rooms >= minRooms && score >= minScore && (maxDead === null || de <= maxDead);
      r.style.display = ok ? '' : 'none';
    }});
  }}

  function sortRows() {{
    const {{ key, desc }} = currentSort;
    rows.sort((a, b) => {{
      const va = getVal(a, key);
      const vb = getVal(b, key);
      if (va < vb) return desc ? 1 : -1;
      if (va > vb) return desc ? -1 : 1;
      return 0;
    }});
    rows.forEach(r => tbody.appendChild(r));
    document.querySelectorAll('.sort-btn').forEach(b => {{
      const sk = b.getAttribute('data-sort');
      if (sk === key) {{
        b.classList.add('active');
        b.textContent = b.textContent.replace(/[↑↓]/, '') + (desc ? ' ↓' : ' ↑');
      }} else {{
        b.classList.remove('active');
        b.textContent = b.textContent.replace(/[↑↓]/, '').trim();
      }}
    }});
  }}

  document.querySelectorAll('.sort-btn').forEach(btn => {{
    btn.addEventListener('click', () => {{
      const k = btn.getAttribute('data-sort');
      if (currentSort.key === k) currentSort.desc = !currentSort.desc;
      else {{ currentSort.key = k; currentSort.desc = (k !== 'deadends'); }}
      sortRows();
    }});
  }});

  ['min-rooms', 'min-score', 'max-deadends'].forEach(id => {{
    document.getElementById(id).addEventListener('input', applyFilters);
  }});
  document.getElementById('reset-filters').addEventListener('click', () => {{
    document.getElementById('min-rooms').value = 0;
    document.getElementById('min-score').value = 0;
    document.getElementById('max-deadends').value = '';
    applyFilters();
  }});

  sortRows();
  applyFilters();
}})();
</script>
</body>
</html>"""

    path.write_text(html_doc, encoding="utf-8")
    return path
