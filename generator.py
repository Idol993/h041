from __future__ import annotations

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


@dataclass
class Corridor:
    cells: set[tuple[int, int]] = field(default_factory=set)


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
MIN_SPLIT_SIZE = 16


def _split(rng: np.random.Generator, node: BSPNode) -> None:
    if node.depth >= MAX_DEPTH:
        return
    if node.w < MIN_SPLIT_SIZE * 2 and node.h < MIN_SPLIT_SIZE * 2:
        return

    can_split_h = node.h >= MIN_SPLIT_SIZE * 2
    can_split_v = node.w >= MIN_SPLIT_SIZE * 2

    if not can_split_h and not can_split_v:
        return

    if can_split_h and can_split_v:
        horizontal = rng.random() < 0.5
    elif can_split_h:
        horizontal = True
    else:
        horizontal = False

    if horizontal:
        min_pos = MIN_SPLIT_SIZE
        max_pos = node.h - MIN_SPLIT_SIZE
        if max_pos <= min_pos:
            return
        split = int(rng.integers(min_pos, max_pos + 1))
        node.left = BSPNode(node.x, node.y, node.w, split, node.depth + 1)
        node.right = BSPNode(node.x, node.y + split, node.w, node.h - split, node.depth + 1)
    else:
        min_pos = MIN_SPLIT_SIZE
        max_pos = node.w - MIN_SPLIT_SIZE
        if max_pos <= min_pos:
            return
        split = int(rng.integers(min_pos, max_pos + 1))
        node.left = BSPNode(node.x, node.y, split, node.h, node.depth + 1)
        node.right = BSPNode(node.x + split, node.y, node.w - split, node.h, node.depth + 1)

    _split(rng, node.left)
    _split(rng, node.right)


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
    x = int(rng.integers(node.x + margin, node.x + node.w - w - margin + 1))
    y = int(rng.integers(node.y + margin, node.y + node.h - h - margin + 1))

    x = max(node.x + margin, min(x, node.x + node.w - w - margin))
    y = max(node.y + margin, min(y, node.y + node.h - h - margin))

    return Room(x, y, w, h)


def _assign_rooms(rng: np.random.Generator, node: BSPNode) -> None:
    if node.is_leaf:
        node.room = _generate_room(rng, node)
        return
    if node.left:
        _assign_rooms(rng, node.left)
    if node.right:
        _assign_rooms(rng, node.right)


def _collect_leaves(node: BSPNode) -> list[BSPNode]:
    if node.is_leaf:
        return [node]
    result = []
    if node.left:
        result.extend(_collect_leaves(node.left))
    if node.right:
        result.extend(_collect_leaves(node.right))
    return result


def _max_depth_leaf(node: BSPNode) -> Optional[BSPNode]:
    if node.is_leaf:
        return node
    candidates = []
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
    cells: set[tuple[int, int]] = set()

    if rng.random() < 0.5:
        for x in range(min(ax, bx), max(ax, bx) + 1):
            cells.add((x, ay))
        for y in range(min(ay, by), max(ay, by) + 1):
            cells.add((bx, y))
    else:
        for y in range(min(ay, by), max(ay, by) + 1):
            cells.add((ax, y))
        for x in range(min(ax, bx), max(ax, bx) + 1):
            cells.add((x, by))

    return Corridor(cells)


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


def _check_connectivity(rooms: list[Room], corridors: list[Corridor], width: int, height: int) -> bool:
    if len(rooms) <= 1:
        return True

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


def generate_dungeon(width: int, height: int, rooms_hint: int, seed: int) -> DungeonMap:
    rng = np.random.default_rng(seed)

    for _ in range(50):
        root = BSPNode(0, 0, width, height)
        _split(rng, root)
        _assign_rooms(rng, root)
        leaves = _collect_leaves(root)
        corridors = _connect_siblings(rng, root)

        if len(leaves) < 2:
            continue

        rooms = [leaf.room for leaf in leaves if leaf.room is not None]

        deepest = _max_depth_leaf(root)
        if deepest and deepest.room:
            deepest.room.room_type = RoomType.START

        non_start = [r for r in rooms if r.room_type != RoomType.START]
        treasure_count = int(rng.integers(2, 4))
        treasure_count = min(treasure_count, len(non_start))
        treasure_indices = rng.choice(len(non_start), size=treasure_count, replace=False)
        for idx in treasure_indices:
            non_start[idx].room_type = RoomType.TREASURE

        if _check_connectivity(rooms, corridors, width, height):
            break
    else:
        pass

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
        for cx, cy in corridor.cells:
            if 0 <= cy < height and 0 <= cx < width:
                if grid[cy, cx] == DungeonMap.WALL:
                    grid[cy, cx] = DungeonMap.CORRIDOR

    return DungeonMap(
        width=width,
        height=height,
        rooms=rooms,
        corridors=corridors,
        grid=grid,
        seed=seed,
    )
