"""几何工具（大纲 §6.1 / §11 test_geometry 的被测对象）。

只做纯几何计算，不依赖地图以外的状态；坐标变换不在这里，
只在 src/maps/grid_map.py 里（大纲 §3.1 的约定）。
"""

from __future__ import annotations

import math


def normalize_angle(angle: float) -> float:
    """把角度归一化到 (-pi, pi]。"""
    while angle <= -math.pi:
        angle += 2.0 * math.pi
    while angle > math.pi:
        angle -= 2.0 * math.pi
    return angle


def euclidean_distance(x1: float, y1: float, x2: float, y2: float) -> float:
    return math.hypot(x2 - x1, y2 - y1)


def point_circle_collision(px: float, py: float, cx: float, cy: float, radius: float) -> bool:
    """点 (px, py) 是否落在以 (cx, cy) 为圆心、radius 为半径的圆内（含边界）。"""
    return (px - cx) ** 2 + (py - cy) ** 2 <= radius * radius


def segment_circle_collision(
    x1: float, y1: float, x2: float, y2: float, cx: float, cy: float, radius: float
) -> bool:
    """线段 (x1,y1)-(x2,y2) 是否碰到圆。用于路径点之间的碰撞检查。"""
    dx, dy = x2 - x1, y2 - y1
    length_sq = dx * dx + dy * dy
    if length_sq == 0.0:
        return point_circle_collision(x1, y1, cx, cy, radius)
    t = max(0.0, min(1.0, ((cx - x1) * dx + (cy - y1) * dy) / length_sq))
    closest_x, closest_y = x1 + t * dx, y1 + t * dy
    return point_circle_collision(closest_x, closest_y, cx, cy, radius)


def bresenham_cells(r0: int, c0: int, r1: int, c1: int):
    """Bresenham 直线经过的栅格（含起点和终点），供 LOS 检测用。"""
    dr, dc = abs(r1 - r0), abs(c1 - c0)
    sr = 1 if r0 < r1 else -1
    sc = 1 if c0 < c1 else -1
    err = dr - dc
    r, c = r0, c0
    while True:
        yield r, c
        if r == r1 and c == c1:
            return
        e2 = 2 * err
        if e2 > -dc:
            err -= dc
            r += sr
        if e2 < dr:
            err += dr
            c += sc


def line_of_sight_free(grid_map, x1: float, y1: float, x2: float, y2: float) -> bool:
    """两点之间在膨胀栅格上是否直线可达（D6 视线剪枝用）。

    grid_map: GridMap 实例；坐标为世界坐标。
    """
    r0, c0 = grid_map.world_to_grid(x1, y1)
    r1, c1 = grid_map.world_to_grid(x2, y2)
    for r, c in bresenham_cells(r0, c0, r1, c1):
        if not grid_map.is_free(r, c, inflated=True):
            return False
    return True
