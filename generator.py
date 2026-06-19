from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional

import numpy as np


class RoomType(Enum):
    NORMAL = auto()
    START = auto()
    TREASURE = auto()


@dataclass
class Room:
    x: int
    y: int
    w: int
    h: int
    room_type: RoomType = RoomType.NORMAL

    @property
    def center(self) -> tuple[int, int]:
        return (self.x + self.w // 2, self.y + self.h // 2)

    @property
    def cells(self) -> set[tuple[int, int]]:
        result = set()
        for dy in range(self.h):
            for dx in range(self.w):
                result.add((self.x + dx, self.y + dy))
        return result

    @property
    def area(self) -> int:
        return self.w * self.h


@dataclass
class Corridor:
    path: list[tuple[int, int]] = field(default_factory=list)
    from_center: tuple[int, int] = (0, 0)
    to_center: tuple[int, int] = (0, 0)

    @property
    def cells(self) -> set[tuple[int, int]]:
        return set(self.path)

    @property
    def length(self) -> int:
        return len(self.path)


@dataclass
class BSPNode:
    x: int
    y: int
    w: int
    h: int
    depth: int = 0
    left: Optional[BSPNode] = None
    right: Optional[BSPNode] = None
    room: Optional[Room] = None

    @property
    def is_leaf(self) -> bool:
        return self.left is None and self.right is None


MIN_ROOM_W = 8
MIN_ROOM_H = 6
MAX_ROOM_W = 16
MAX_ROOM_H = 12
MAX_DEPTH = 4
MIN_SPLIT_SIZE_BASE = 16


def _target_to_params(target_rooms: int, width: int, height: int) -> tuple[int, int, bool]:
    target = max(2, target_rooms)
    area_per_room_est = MIN_ROOM_W * MIN_ROOM_H * 2
    total_area = width * height
    max_possible = max(2, total_area // area_per_room_est)
    effective_target = min(target, max_possible)

    min_depth = max(1, math.ceil(math.log2(max(2, effective_target))))
    max_depth = max(min_depth, min(MAX_DEPTH, math.floor(math.log2(max(2, effective_target * 2)))))

    split_factor = max(0.5, min(1.5, effective_target / max(2, max_possible)))
    min_split_size = max(12, int(MIN_SPLIT_SIZE_BASE / split_factor))

    return max_depth, min_split_size, False


def _split(
    rng: np.random.Generator,
    node: BSPNode,
    max_depth: int,
    min_split_size: int,
    force_all_leaves: bool,
    target_leaves: int,
) -> None:
    if node.depth >= max_depth:
        return

    can_split_h = node.h >= min_split_size * 2
    can_split_v = node.w >= min_split_size * 2

    if not can_split_h and not can_split_v:
        return

    if can_split_h and can_split_v:
        horizontal = rng.random() < 0.5
    elif can_split_h:
        horizontal = True
    else:
        horizontal = False

    if horizontal:
        min_pos = min_split_size
        max_pos = node.h - min_split_size
        if max_pos <= min_pos:
            return
        split = int(rng.integers(min_pos, max_pos + 1))
        node.left = BSPNode(node.x, node.y, node.w, split, node.depth + 1)
        node.right = BSPNode(node.x, node.y + split, node.w, node.h - split, node.depth + 1)
    else:
        min_pos = min_split_size
        max_pos = node.w - min_split_size
        if max_pos <= min_pos:
            return
        split = int(rng.integers(min_pos, max_pos + 1))
        node.left = BSPNode(node.x, node.y, split, node.h, node.depth + 1)
        node.right = BSPNode(node.x + split, node.y, node.w - split, node.h, node.depth + 1)

    _split(rng, node.left, max_depth, min_split_size, force_all_leaves, target_leaves)
    _split(rng, node.right, max_depth, min_split_size, force_all_leaves, target_leaves)

    if force_all_leaves and node.depth == max_depth - 1:
        return

    if node.depth < max_depth - 1:
        current_leaves = len(_collect_leaves(node))
        if current_leaves < target_leaves:
            child_to_split = node.left if (node.left and node.left.is_leaf and rng.random() < 0.5) else node.right
            if child_to_split and child_to_split.is_leaf:
                _split(rng, child_to_split, max_depth, min_split_size, False, target_leaves)


def _generate_room(rng: np.random.Generator, node: BSPNode) -> Room:
    margin = 1
    max_w = min(MAX_ROOM_W, node.w - margin * 2)
    max_h = min(MAX_ROOM_H, node.h - margin * 2)
    if max_w < MIN_ROOM_W:
        max_w = MIN_ROOM_W
    if max_h < MIN_ROOM_H:
        max_h = MIN_ROOM_H

    w = int(rng.integers(MIN_ROOM_W, max_w + 1))
    h = int(rng.integers(MIN_ROOM_H, max_h + 1))
    max_x = node.x + node.w - w - margin
    max_y = node.y + node.h - h - margin
    if max_x < node.x + margin:
        max_x = node.x + margin
    if max_y < node.y + margin:
        max_y = node.y + margin

    x = int(rng.integers(node.x + margin, max_x + 1)) if max_x >= node.x + margin else node.x + margin
    y = int(rng.integers(node.y + margin, max_y + 1)) if max_y >= node.y + margin else node.y + margin

    x = max(node.x + margin, min(x, node.x + node.w - w - margin))
    y = max(node.y + margin, min(y, node.y + node.h - h - margin))

    return Room(x, y, w, h)


def _assign_rooms(rng: np.random.Generator, node: BSPNode) -> None:
    if node.is_leaf:
        try:
            node.room = _generate_room(rng, node)
        except Exception:
            node.room = Room(
                node.x + 1,
                node.y + 1,
                max(MIN_ROOM_W, node.w - 2),
                max(MIN_ROOM_H, node.h - 2),
            )
        return
    if node.left:
        _assign_rooms(rng, node.left)
    if node.right:
        _assign_rooms(rng, node.right)


def _collect_leaves(node: BSPNode) -> list[BSPNode]:
    if node.is_leaf:
        return [node]
    result: list[BSPNode] = []
    if node.left:
        result.extend(_collect_leaves(node.left))
    if node.right:
        result.extend(_collect_leaves(node.right))
    return result


def _max_depth_leaf(node: BSPNode) -> Optional[BSPNode]:
    if node.is_leaf:
        return node
    candidates: list[BSPNode] = []
    if node.left:
        c = _max_depth_leaf(node.left)
        if c:
            candidates.append(c)
    if node.right:
        c = _max_depth_leaf(node.right)
        if c:
            candidates.append(c)
    if not candidates:
        return None
    return max(candidates, key=lambda n: n.depth)


def _connect_rooms(room_a: Room, room_b: Room, rng: np.random.Generator) -> Corridor:
    ax, ay = room_a.center
    bx, by = room_b.center
    path: list[tuple[int, int]] = []

    if rng.random() < 0.5:
        xs = range(ax, bx + 1) if ax <= bx else range(ax, bx - 1, -1)
        for x in xs:
            path.append((x, ay))
        ys = range(ay, by + 1) if ay <= by else range(ay, by - 1, -1)
        for y in ys:
            if (bx, y) != path[-1]:
                path.append((bx, y))
    else:
        ys = range(ay, by + 1) if ay <= by else range(ay, by - 1, -1)
        for y in ys:
            path.append((ax, y))
        xs = range(ax, bx + 1) if ax <= bx else range(ax, bx - 1, -1)
        for x in xs:
            if (x, by) != path[-1]:
                path.append((x, by))

    return Corridor(path=path, from_center=room_a.center, to_center=room_b.center)


def _connect_siblings(rng: np.random.Generator, node: BSPNode) -> list[Corridor]:
    if node.is_leaf:
        return []
    corridors: list[Corridor] = []
    if node.left and node.right:
        left_leaves = _collect_leaves(node.left)
        right_leaves = _collect_leaves(node.right)
        lr = left_leaves[int(rng.integers(0, len(left_leaves)))].room
        rr = right_leaves[int(rng.integers(0, len(right_leaves)))].room
        if lr and rr:
            corridors.append(_connect_rooms(lr, rr, rng))
    if node.left:
        corridors.extend(_connect_siblings(rng, node.left))
    if node.right:
        corridors.extend(_connect_siblings(rng, node.right))
    return corridors


def _build_floor_graph(
    rooms: list[Room], corridors: list[Corridor]
) -> tuple[set[tuple[int, int]], dict[tuple[int, int], set[tuple[int, int]]]]:
    floor_cells: set[tuple[int, int]] = set()
    for room in rooms:
        floor_cells |= room.cells
    for corridor in corridors:
        floor_cells |= corridor.cells

    adj: dict[tuple[int, int], set[tuple[int, int]]] = {}
    for cell in floor_cells:
        adj[cell] = set()
    for cell in floor_cells:
        cx, cy = cell
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            neighbor = (cx + dx, cy + dy)
            if neighbor in floor_cells:
                adj[cell].add(neighbor)
    return floor_cells, adj


def _check_connectivity(rooms: list[Room], corridors: list[Corridor]) -> bool:
    if len(rooms) <= 1:
        return True

    floor_cells, adj = _build_floor_graph(rooms, corridors)

    start = rooms[0].center
    if start not in adj:
        return False

    visited = set()
    queue = deque([start])
    visited.add(start)
    while queue:
        cell = queue.popleft()
        for neighbor in adj.get(cell, set()):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)

    for room in rooms:
        if room.center not in visited:
            reachable = False
            for cell in room.cells:
                if cell in visited:
                    reachable = True
                    break
            if not reachable:
                return False

    return True


@dataclass
class DungeonQuality:
    num_rooms: int
    num_treasure: int
    num_corridors: int
    total_corridor_length: int
    avg_corridor_length: float
    num_dead_ends: int
    room_area_total: int
    room_area_avg: float
    map_coverage: float
    score: float
    score_breakdown: dict[str, float] = field(default_factory=dict)


def _count_dead_ends(
    rooms: list[Room], corridors: list[Corridor]
) -> int:
    floor_cells, adj = _build_floor_graph(rooms, corridors)

    room_cell_set: set[tuple[int, int]] = set()
    for room in rooms:
        room_cell_set |= room.cells

    corridor_only = floor_cells - room_cell_set
    dead_ends = 0
    for cell in corridor_only:
        neighbor_count = len(adj[cell])
        if neighbor_count == 1:
            dead_ends += 1
    return dead_ends


def evaluate_quality(
    dungeon: "DungeonMap",
) -> DungeonQuality:
    num_rooms = len(dungeon.rooms)
    num_treasure = sum(1 for r in dungeon.rooms if r.room_type == RoomType.TREASURE)
    num_corridors = len(dungeon.corridors)
    total_corridor_length = sum(c.length for c in dungeon.corridors)
    avg_corridor_length = total_corridor_length / num_corridors if num_corridors > 0 else 0.0
    num_dead_ends = _count_dead_ends(dungeon.rooms, dungeon.corridors)
    room_area_total = sum(r.area for r in dungeon.rooms)
    room_area_avg = room_area_total / num_rooms if num_rooms > 0 else 0.0

    total_area = dungeon.width * dungeon.height
    corridor_overlap: set[tuple[int, int]] = set()
    for r in dungeon.rooms:
        corridor_overlap |= r.cells
    unique_corridor = 0
    for c in dungeon.corridors:
        unique_corridor += len(c.cells - corridor_overlap)
    map_coverage = (room_area_total + unique_corridor) / total_area if total_area > 0 else 0.0

    s_rooms = min(num_rooms / 10.0, 1.0) * 25.0
    s_corridor = min(avg_corridor_length / 10.0, 1.0) * 15.0
    s_dead_ends = max(0.0, 1.0 - num_dead_ends / max(1, num_rooms * 2)) * 20.0
    s_treasure = min(num_treasure / 3.0, 1.0) * 15.0
    s_coverage = min(map_coverage / 0.25, 1.0) * 25.0
    score = s_rooms + s_corridor + s_dead_ends + s_treasure + s_coverage

    return DungeonQuality(
        num_rooms=num_rooms,
        num_treasure=num_treasure,
        num_corridors=num_corridors,
        total_corridor_length=total_corridor_length,
        avg_corridor_length=round(avg_corridor_length, 2),
        num_dead_ends=num_dead_ends,
        room_area_total=room_area_total,
        room_area_avg=round(room_area_avg, 2),
        map_coverage=round(map_coverage, 4),
        score=round(score, 2),
        score_breakdown={
            "rooms": round(s_rooms, 2),
            "corridor": round(s_corridor, 2),
            "dead_ends": round(s_dead_ends, 2),
            "treasure": round(s_treasure, 2),
            "coverage": round(s_coverage, 2),
        },
    )


@dataclass
class DungeonMap:
    width: int
    height: int
    rooms: list[Room]
    corridors: list[Corridor]
    grid: np.ndarray
    seed: int

    WALL = 0
    FLOOR = 1
    START = 2
    TREASURE = 3
    CORRIDOR = 4

    @property
    def start_room(self) -> Optional[Room]:
        for r in self.rooms:
            if r.room_type == RoomType.START:
                return r
        return None

    @property
    def treasure_rooms(self) -> list[Room]:
        return [r for r in self.rooms if r.room_type == RoomType.TREASURE]


@dataclass
class GenAttempt:
    ok: bool
    reason: str | None = None
    dungeon: Optional[DungeonMap] = None
    quality: Optional[DungeonQuality] = None


def _assign_room_types(
    rng: np.random.Generator,
    root: BSPNode,
    rooms: list[Room],
) -> None:
    deepest = _max_depth_leaf(root)
    if deepest and deepest.room:
        deepest.room.room_type = RoomType.START

    non_start = [r for r in rooms if r.room_type != RoomType.START]
    if non_start:
        treasure_count = int(rng.integers(2, 4))
        treasure_count = min(treasure_count, len(non_start))
        treasure_indices = rng.choice(len(non_start), size=treasure_count, replace=False)
        for idx in treasure_indices:
            non_start[idx].room_type = RoomType.TREASURE


def _build_grid(width: int, height: int, rooms: list[Room], corridors: list[Corridor]) -> np.ndarray:
    grid = np.full((height, width), DungeonMap.WALL, dtype=np.int8)
    for room in rooms:
        for dy in range(room.h):
            for dx in range(room.w):
                y = room.y + dy
                x = room.x + dx
                if 0 <= y < height and 0 <= x < width:
                    if room.room_type == RoomType.START:
                        grid[y, x] = DungeonMap.START
                    elif room.room_type == RoomType.TREASURE:
                        grid[y, x] = DungeonMap.TREASURE
                    else:
                        grid[y, x] = DungeonMap.FLOOR
    for corridor in corridors:
        for cx, cy in corridor.path:
            if 0 <= cy < height and 0 <= cx < width:
                if grid[cy, cx] == DungeonMap.WALL:
                    grid[cy, cx] = DungeonMap.CORRIDOR
    return grid


def generate_dungeon_single(
    width: int,
    height: int,
    rooms_hint: int,
    seed: int,
    *,
    min_rooms: int | None = None,
    max_dead_ends: int | None = None,
    min_corridor_length: int | None = None,
) -> GenAttempt:
    """Run a single dungeon generation attempt and report pass/fail with reason."""
    target_rooms = max(2, rooms_hint)
    rng = np.random.default_rng(seed)
    max_depth, min_split_size, force_all_leaves = _target_to_params(target_rooms, width, height)

    root = BSPNode(0, 0, width, height)
    _split(rng, root, max_depth, min_split_size, force_all_leaves, target_rooms)

    all_leaves = _collect_leaves(root)

    while len(all_leaves) < max(2, target_rooms - 1):
        grew = False
        for leaf in list(all_leaves):
            if len(_collect_leaves(root)) >= target_rooms:
                break
            can_h = leaf.h >= MIN_SPLIT_SIZE_BASE * 2
            can_v = leaf.w >= MIN_SPLIT_SIZE_BASE * 2
            if not (can_h or can_v):
                continue
            if rng.random() < 0.7:
                _split(rng, leaf, MAX_DEPTH, MIN_SPLIT_SIZE_BASE, False, target_rooms)
                grew = True
        if not grew:
            break
        all_leaves = _collect_leaves(root)

    _assign_rooms(rng, root)

    valid_leaves = [l for l in all_leaves if l.room is not None]
    if len(valid_leaves) < 2:
        return GenAttempt(ok=False, reason=f"too_few_valid_leaves ({len(valid_leaves)})")

    corridors = _connect_siblings(rng, root)
    rooms = [leaf.room for leaf in valid_leaves if leaf.room is not None]

    _assign_room_types(rng, root, rooms)

    if not _check_connectivity(rooms, corridors):
        return GenAttempt(ok=False, reason="not_connected")

    if min_rooms is not None and len(rooms) < min_rooms:
        return GenAttempt(ok=False, reason=f"rooms<{min_rooms} ({len(rooms)})")

    grid = _build_grid(width, height, rooms, corridors)
    dungeon = DungeonMap(width=width, height=height, rooms=rooms, corridors=corridors, grid=grid, seed=seed)
    quality = evaluate_quality(dungeon)

    if max_dead_ends is not None and quality.num_dead_ends > max_dead_ends:
        return GenAttempt(ok=False, reason=f"dead_ends>{max_dead_ends} ({quality.num_dead_ends})")

    if min_corridor_length is not None and quality.total_corridor_length < min_corridor_length:
        return GenAttempt(
            ok=False,
            reason=f"corridor<{min_corridor_length} ({quality.total_corridor_length})",
        )

    return GenAttempt(ok=True, dungeon=dungeon, quality=quality)


def generate_dungeon(
    width: int,
    height: int,
    rooms_hint: int,
    seed: int,
    *,
    min_rooms: int | None = None,
    max_dead_ends: int | None = None,
    min_corridor_length: int | None = None,
    max_retries: int = 50,
) -> tuple[DungeonMap, DungeonQuality]:
    """Keep generating until success (or fallback). Returns (dungeon, quality)."""
    for attempt in range(max_retries):
        r = generate_dungeon_single(
            width,
            height,
            rooms_hint,
            seed + attempt * 7919,
            min_rooms=min_rooms,
            max_dead_ends=max_dead_ends,
            min_corridor_length=min_corridor_length,
        )
        if r.ok and r.dungeon and r.quality:
            r.dungeon.seed = seed
            return r.dungeon, r.quality

    fallback_r = generate_dungeon_single(width, height, rooms_hint, seed)
    if fallback_r.ok and fallback_r.dungeon and fallback_r.quality:
        fallback_r.dungeon.seed = seed
        return fallback_r.dungeon, fallback_r.quality

    rng = np.random.default_rng(seed)
    root = BSPNode(0, 0, width, height)
    max_depth, min_split_size, force_all = _target_to_params(max(2, rooms_hint), width, height)
    _split(rng, root, max_depth, min_split_size, force_all, max(2, rooms_hint))
    _assign_rooms(rng, root)
    leaves = _collect_leaves(root)
    corridors = _connect_siblings(rng, root)
    rooms = [leaf.room for leaf in leaves if leaf.room is not None]
    if not rooms:
        rooms = [Room(width // 4, height // 4, min(MAX_ROOM_W, width // 2), min(MAX_ROOM_H, height // 2))]
    _assign_room_types(rng, root, rooms)
    grid = _build_grid(width, height, rooms, corridors)
    dungeon = DungeonMap(width=width, height=height, rooms=rooms, corridors=corridors, grid=grid, seed=seed)
    return dungeon, evaluate_quality(dungeon)
