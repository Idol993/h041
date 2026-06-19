from __future__ import annotations

import base64
import csv
import html as html_mod
import io
import json
from dataclasses import dataclass, field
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
    return {RoomType.NORMAL: "normal", RoomType.START: "start", RoomType.TREASURE: "treasure"}.get(
        room_type, "normal"
    )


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


def _rel_path(abs_or_cwd_path: str, base_dir: Path) -> str:
    p = Path(abs_or_cwd_path)
    try:
        return p.resolve().relative_to(base_dir.resolve()).as_posix()
    except ValueError:
        if p.is_absolute():
            return p.as_posix()
        try:
            return Path.cwd().joinpath(p).resolve().relative_to(base_dir.resolve()).as_posix()
        except ValueError:
            return p.name


def _abs_path_display(cwd_path: str) -> str:
    p = Path(cwd_path)
    if p.is_absolute():
        return str(p)
    return str(p.resolve())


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
            data["start"] = {"x": room.x, "y": room.y, "width": room.w, "height": room.h, "center": list(room.center)}
        elif room.room_type == RoomType.TREASURE:
            data["treasures"].append({"x": room.x, "y": room.y, "width": room.w, "height": room.h, "center": list(room.center)})
    for corridor in dungeon.corridors:
        data["corridors"].append(
            {"from": list(corridor.from_center), "to": list(corridor.to_center), "length": corridor.length, "cells": [list(c) for c in corridor.path]}
        )
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def export_manifest_csv(entries: list[Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "index", "seed", "width", "height", "num_rooms", "num_treasure", "num_dead_ends",
        "total_corridor_length", "avg_corridor_length", "score", "map_coverage",
        "txt_path", "png_path", "json_path",
    ]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for entry in entries:
            writer.writerow({
                "index": entry["index"], "seed": entry["seed"], "width": entry["width"], "height": entry["height"],
                "num_rooms": entry["num_rooms"], "num_treasure": entry["num_treasure"],
                "num_dead_ends": entry["num_dead_ends"], "total_corridor_length": entry["total_corridor_length"],
                "avg_corridor_length": entry["avg_corridor_length"], "score": entry["score"],
                "map_coverage": entry["map_coverage"], "txt_path": entry["txt_path"],
                "png_path": entry.get("png_path") or "", "json_path": entry.get("json_path") or "",
            })
    return path


def export_manifest_json(
    entries: list[Any],
    path: Path,
    *,
    batch_meta: dict[str, Any] | None = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc: dict[str, Any] = {"maps": entries}
    if batch_meta:
        doc["batch_meta"] = batch_meta
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


@dataclass
class GalleryItem:
    seed: int
    score: float
    score_breakdown: dict[str, float] = field(default_factory=dict)
    num_rooms: int = 0
    num_treasure: int = 0
    num_dead_ends: int = 0
    total_corridor_length: int = 0
    avg_corridor_length: float = 0.0
    num_corridors: int = 0
    map_coverage: float = 0.0
    width: int = 0
    height: int = 0
    txt_path: str = ""
    png_path: str | None = None
    json_path: str | None = None
    command: str = ""
    dungeon: DungeonMap | None = None


def _item_dict(g: GalleryItem) -> dict[str, Any]:
    return {
        "seed": g.seed, "score": g.score, "score_breakdown": g.score_breakdown,
        "num_rooms": g.num_rooms, "num_treasure": g.num_treasure,
        "num_dead_ends": g.num_dead_ends, "total_corridor_length": g.total_corridor_length,
        "avg_corridor_length": g.avg_corridor_length, "num_corridors": g.num_corridors,
        "map_coverage": g.map_coverage, "width": g.width, "height": g.height,
        "txt_path": g.txt_path, "png_path": g.png_path, "json_path": g.json_path,
        "command": g.command,
    }


def export_gallery_html(
    items: list[GalleryItem],
    path: Path,
    *,
    title: str = "Dungeon Gallery",
    batch_meta: dict[str, Any] | None = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    base_dir = path.parent

    rows: list[str] = []
    for idx, g in enumerate(items):
        thumb = ""
        if g.dungeon is not None:
            png_bytes = _render_png_bytes(g.dungeon)
            if png_bytes:
                thumb = base64.b64encode(png_bytes).decode("ascii")

        score_class = "good" if g.score >= 90 else ("mid" if g.score >= 70 else "low")

        txt_rel = _rel_path(g.txt_path, base_dir) if g.txt_path else ""
        png_rel = _rel_path(g.png_path, base_dir) if g.png_path else ""
        json_rel = _rel_path(g.json_path, base_dir) if g.json_path else ""

        txt_abs = html_mod.escape(_abs_path_display(g.txt_path)) if g.txt_path else ""
        png_abs = html_mod.escape(_abs_path_display(g.png_path)) if g.png_path else ""
        json_abs = html_mod.escape(_abs_path_display(g.json_path)) if g.json_path else ""

        file_links: list[str] = []
        if txt_rel:
            file_links.append(f'<a href="{html_mod.escape(txt_rel)}" target="_blank" class="flink" data-abs="{txt_abs}">TXT</a>')
        if png_rel:
            file_links.append(f'<a href="{html_mod.escape(png_rel)}" target="_blank" class="flink" data-abs="{png_abs}">PNG</a>')
        if json_rel:
            file_links.append(f'<a href="{html_mod.escape(json_rel)}" target="_blank" class="flink" data-abs="{json_abs}">JSON</a>')

        img_html = ""
        if thumb:
            if png_rel:
                img_html = f'<a href="{html_mod.escape(png_rel)}" target="_blank"><img src="data:image/png;base64,{thumb}" alt="seed {g.seed}" class="thumb"></a>'
            else:
                img_html = f'<img src="data:image/png;base64,{thumb}" alt="seed {g.seed}" class="thumb">'
        else:
            img_html = '<div class="thumb no-png">(no PNG)</div>'

        bd = g.score_breakdown
        rooms_pts = bd.get("rooms", 0)
        corridor_pts = bd.get("corridor", 0)
        deadends_pts = bd.get("dead_ends", 0)
        treasure_pts = bd.get("treasure", 0)
        coverage_pts = bd.get("coverage", 0)
        coverage_pct = f"{g.map_coverage * 100:.1f}%"

        detail = f"""<div class="detail-panel" id="detail-{idx}">
  <button class="close-detail" onclick="this.parentElement.classList.remove('open')">&times;</button>
  <div class="detail-grid">
    <div class="detail-section">
      <h3>Seed &amp; Command</h3>
      <div class="detail-row"><span class="dl">Seed</span><span class="dv mono">{g.seed}</span></div>
      <div class="detail-row"><span class="dl">Command</span><span class="dv mono small">{html_mod.escape(g.command)}</span></div>
      <div class="detail-row"><span class="dl">Size</span><span class="dv">{g.width} &times; {g.height}</span></div>
    </div>
    <div class="detail-section">
      <h3>Score Breakdown</h3>
      <div class="detail-row"><span class="dl">Rooms ({g.num_rooms}/10)</span><span class="dv">{rooms_pts:.1f}/25</span></div>
      <div class="detail-row"><span class="dl">Corridor (avg {g.avg_corridor_length})</span><span class="dv">{corridor_pts:.1f}/15</span></div>
      <div class="detail-row"><span class="dl">Dead Ends ({g.num_dead_ends})</span><span class="dv">{deadends_pts:.1f}/20</span></div>
      <div class="detail-row"><span class="dl">Treasure ({g.num_treasure})</span><span class="dv">{treasure_pts:.1f}/15</span></div>
      <div class="detail-row"><span class="dl">Coverage ({coverage_pct})</span><span class="dv">{coverage_pts:.1f}/25</span></div>
      <div class="detail-row total"><span class="dl">Total</span><span class="dv">{g.score:.2f}/100</span></div>
    </div>
    <div class="detail-section">
      <h3>Room / Corridor Stats</h3>
      <div class="detail-row"><span class="dl">Rooms</span><span class="dv">{g.num_rooms} ({g.num_treasure} treasure)</span></div>
      <div class="detail-row"><span class="dl">Corridors</span><span class="dv">{g.num_corridors} (total {g.total_corridor_length} cells)</span></div>
      <div class="detail-row"><span class="dl">Dead Ends</span><span class="dv">{g.num_dead_ends}</span></div>
      <div class="detail-row"><span class="dl">Map Coverage</span><span class="dv">{coverage_pct}</span></div>
    </div>
    <div class="detail-section">
      <h3>File Paths <span class="hint">(click to copy)</span></h3>
      {f'<div class="detail-row path-row" onclick="copyPath(this)" title="Click to copy"><span class="dl">TXT</span><span class="dv mono small copyable">{txt_abs}</span></div>' if txt_abs else ''}
      {f'<div class="detail-row path-row" onclick="copyPath(this)" title="Click to copy"><span class="dl">PNG</span><span class="dv mono small copyable">{png_abs}</span></div>' if png_abs else ''}
      {f'<div class="detail-row path-row" onclick="copyPath(this)" title="Click to copy"><span class="dl">JSON</span><span class="dv mono small copyable">{json_abs}</span></div>' if json_abs else ''}
    </div>
  </div>
</div>"""

        rows.append(
            f"""<tr class="row"
 data-score="{g.score}" data-rooms="{g.num_rooms}" data-treasure="{g.num_treasure}"
 data-deadends="{g.num_dead_ends}" data-corridor="{g.total_corridor_length}"
 data-seed="{g.seed}" data-coverage="{g.map_coverage}" data-idx="{idx}">
  <td class="thumbcell">{img_html}</td>
  <td class="seed">{g.seed}</td>
  <td class="num">{g.num_rooms}</td>
  <td class="num">{g.num_treasure}</td>
  <td class="num">{g.num_dead_ends}</td>
  <td class="num">{g.total_corridor_length}</td>
  <td class="score {score_class}">{g.score:.2f}</td>
  <td class="links">{' '.join(file_links)}</td>
</tr>
<tr class="detail-row" id="detail-row-{idx}"><td colspan="8">{detail}</td></tr>"""
        )

    meta_html = ""
    if batch_meta:
        filters = batch_meta.get("filters", {})
        filter_lines = []
        if filters.get("min_rooms") is not None:
            filter_lines.append(f"min_rooms={filters['min_rooms']}")
        if filters.get("max_dead_ends") is not None:
            filter_lines.append(f"max_dead_ends={filters['max_dead_ends']}")
        if filters.get("min_corridor_length") is not None:
            filter_lines.append(f"min_corridor={filters['min_corridor_length']}")
        filter_str = ", ".join(filter_lines) if filter_lines else "none"

        discard_lines = []
        for reason, cnt in batch_meta.get("discard_reasons", {}).items():
            discard_lines.append(f"<span class=\"tag\">{html_mod.escape(reason)}: {cnt}</span>")
        discard_str = " ".join(discard_lines) if discard_lines else "none"

        meta_html = f"""<div class="meta-panel">
  <div class="meta-grid">
    <div><span class="ml">Map Size</span><span class="mv">{batch_meta.get('width','?')} &times; {batch_meta.get('height','?')}</span></div>
    <div><span class="ml">Target Rooms</span><span class="mv">{batch_meta.get('rooms','?')}</span></div>
    <div><span class="ml">Filters</span><span class="mv">{html_mod.escape(filter_str)}</span></div>
    <div><span class="ml">Total Attempts</span><span class="mv">{batch_meta.get('total_attempts','?')}</span></div>
    <div><span class="ml">Kept / Discarded</span><span class="mv">{batch_meta.get('kept','?')} / {batch_meta.get('discarded','?')}</span></div>
    <div><span class="ml">Discard Reasons</span><span class="mv">{discard_str}</span></div>
  </div>
</div>"""

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{html_mod.escape(title)}</title>
<style>
  body {{ font-family: -apple-system, "Segoe UI", Roboto, sans-serif; background:#1e1e1e; color:#e0e0e0; margin:16px; }}
  h1 {{ color:#ffd700; font-size:1.3em; margin-bottom:8px; }}
  .meta-panel {{ background:#252535; border:1px solid #444; border-radius:6px; padding:12px 16px; margin-bottom:12px; }}
  .meta-grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(200px,1fr)); gap:6px 20px; }}
  .ml {{ color:#888; font-size:0.8em; display:block; }}
  .mv {{ color:#e0e0e0; font-size:0.9em; }}
  .tag {{ display:inline-block; background:#333; border:1px solid #555; border-radius:3px; padding:1px 6px; margin:2px 4px 2px 0; font-size:0.78em; color:#ccc; }}
  .toolbar {{ margin-bottom:12px; display:flex; flex-wrap:wrap; gap:8px; align-items:center; }}
  .toolbar label {{ color:#aaa; font-size:0.85em; }}
  .toolbar button {{ background:#333; color:#eee; border:1px solid #555; padding:4px 10px; border-radius:4px; cursor:pointer; font-size:0.85em; }}
  .toolbar button:hover {{ background:#444; }}
  .toolbar button.active {{ background:#0080ff; border-color:#0080ff; }}
  table {{ border-collapse:collapse; width:100%; }}
  th, td {{ border:1px solid #333; padding:6px 10px; text-align:left; font-size:0.85em; vertical-align:top; }}
  th {{ background:#2a2a2a; color:#ccc; cursor:pointer; user-select:none; position:sticky; top:0; z-index:2; }}
  th:hover {{ background:#333; }}
  tr.row {{ cursor:pointer; }}
  tr.row:nth-child(4n+1) {{ background:#262626; }}
  tr.row:hover {{ background:#2d3e50; }}
  tr.detail-row {{ display:none; }}
  tr.detail-row.visible {{ display:table-row; }}
  tr.detail-row td {{ padding:0; border:none; }}
  .detail-panel {{ display:none; background:#1a1a2e; padding:16px; border:1px solid #444; border-radius:6px; margin:4px 0; }}
  .detail-panel.open {{ display:block; }}
  .close-detail {{ float:right; background:#444; color:#fff; border:none; border-radius:50%; width:24px; height:24px; cursor:pointer; font-size:14px; line-height:24px; text-align:center; }}
  .close-detail:hover {{ background:#666; }}
  .detail-grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(240px,1fr)); gap:16px; }}
  .detail-section h3 {{ color:#ffd700; font-size:0.85em; margin:0 0 6px 0; border-bottom:1px solid #444; padding-bottom:4px; }}
  .detail-row {{ display:flex; justify-content:space-between; padding:2px 0; font-size:0.82em; }}
  .detail-row.total {{ border-top:1px solid #555; font-weight:bold; margin-top:4px; padding-top:4px; }}
  .dl {{ color:#888; }}
  .dv {{ color:#e0e0e0; text-align:right; }}
  .dv.mono {{ font-family:monospace; }}
  .dv.small, .small {{ font-size:0.78em; word-break:break-all; }}
  .path-row {{ cursor:pointer; border-radius:3px; padding:2px 4px; }}
  .path-row:hover {{ background:#2a2a3e; }}
  .copyable {{ color:#88ccff; }}
  .hint {{ color:#666; font-weight:normal; font-size:0.75em; }}
  td.thumbcell {{ width:160px; }}
  .thumb {{ width:160px; height:auto; image-rendering:pixelated; border:1px solid #444; background:#2d2d2d; display:block; }}
  .thumb.no-png {{ width:160px; height:100px; display:flex; align-items:center; justify-content:center; color:#888; font-size:0.8em; }}
  td.seed {{ font-family:monospace; color:#88ccff; }}
  td.num {{ text-align:center; }}
  td.score.good {{ color:#7fff7f; font-weight:bold; }}
  td.score.mid {{ color:#ffd700; font-weight:bold; }}
  td.score.low {{ color:#ff7f7f; font-weight:bold; }}
  td.links {{ white-space:nowrap; }}
  a.flink {{ color:#88ccff; margin-right:8px; text-decoration:none; }}
  a.flink:hover {{ text-decoration:underline; }}
  .copied-toast {{ position:fixed; bottom:20px; right:20px; background:#0080ff; color:#fff; padding:8px 16px; border-radius:6px; font-size:0.85em; display:none; z-index:999; }}
</style>
</head>
<body>
<h1>{html_mod.escape(title)} — {len(items)} maps</h1>
{meta_html}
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
<div class="copied-toast" id="copied-toast">Copied!</div>
<script>
(function () {{
  const tbody = document.querySelector('#gallery tbody');
  const allRows = Array.from(tbody.querySelectorAll('tr'));
  const dataRows = allRows.filter(r => r.classList.contains('row'));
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
    dataRows.forEach(r => {{
      const rooms = parseFloat(r.getAttribute('data-rooms'));
      const score = parseFloat(r.getAttribute('data-score'));
      const de = parseFloat(r.getAttribute('data-deadends'));
      const idx = r.getAttribute('data-idx');
      const dr = document.getElementById('detail-row-' + idx);
      const ok = rooms >= minRooms && score >= minScore && (maxDead === null || de <= maxDead);
      r.style.display = ok ? '' : 'none';
      if (dr) dr.style.display = (ok && dr.classList.contains('visible')) ? '' : 'none';
    }});
  }}

  function sortRows() {{
    const {{ key, desc }} = currentSort;
    const pairs = [];
    for (let i = 0; i < dataRows.length; i++) {{
      pairs.push({{ row: dataRows[i], idx: dataRows[i].getAttribute('data-idx') }});
    }}
    pairs.sort((a, b) => {{
      const va = getVal(a.row, key);
      const vb = getVal(b.row, key);
      if (va < vb) return desc ? 1 : -1;
      if (va > vb) return desc ? -1 : 1;
      return 0;
    }});
    pairs.forEach(p => {{
      tbody.appendChild(p.row);
      const dr = document.getElementById('detail-row-' + p.idx);
      if (dr) tbody.appendChild(dr);
    }});
    document.querySelectorAll('.sort-btn').forEach(b => {{
      const sk = b.getAttribute('data-sort');
      if (sk === key) {{
        b.classList.add('active');
        b.textContent = b.textContent.replace(/[↑↓]/, '').trim() + (desc ? ' ↓' : ' ↑');
      }} else {{
        b.classList.remove('active');
        b.textContent = b.textContent.replace(/[↑↓]/, '').trim();
      }}
    }});
  }}

  dataRows.forEach(r => {{
    r.addEventListener('click', function(e) {{
      if (e.target.closest('a')) return;
      const idx = r.getAttribute('data-idx');
      const dr = document.getElementById('detail-row-' + idx);
      const dp = document.getElementById('detail-' + idx);
      if (!dr || !dp) return;
      const wasOpen = dp.classList.contains('open');
      document.querySelectorAll('.detail-panel.open').forEach(p => p.classList.remove('open'));
      document.querySelectorAll('tr.detail-row.visible').forEach(tr => tr.classList.remove('visible'));
      if (!wasOpen) {{
        dp.classList.add('open');
        dr.classList.add('visible');
        dr.style.display = '';
      }}
    }});
  }});

  window.copyPath = function(el) {{
    const dv = el.querySelector('.dv');
    if (!dv) return;
    const text = dv.textContent.trim();
    navigator.clipboard.writeText(text).then(() => {{
      const toast = document.getElementById('copied-toast');
      toast.style.display = 'block';
      setTimeout(() => {{ toast.style.display = 'none'; }}, 1200);
    }});
  }};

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
