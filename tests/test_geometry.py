"""test_geometry：角度归一化边界、点-圆碰撞、LOS 全通/全阻/擦边（大纲 §11）。"""

import math

import numpy as np

from src.common.geometry import (
    bresenham_cells,
    line_of_sight_free,
    normalize_angle,
    point_circle_collision,
    segment_circle_collision,
)
from src.maps.grid_map import GridMap


def test_normalize_angle_boundaries():
    assert normalize_angle(0.0) == 0.0
    assert normalize_angle(math.pi) == math.pi
    assert normalize_angle(-math.pi) == math.pi  # (-pi, pi]：-pi 归一化为 pi
    assert normalize_angle(3 * math.pi) == math.pi
    assert normalize_angle(-3 * math.pi) == math.pi
    assert abs(normalize_angle(4.0) - (4.0 - 2 * math.pi)) < 1e-9


def test_point_circle_collision():
    assert point_circle_collision(0.0, 0.0, 0.0, 0.0, 1.0)  # 圆心
    assert point_circle_collision(1.0, 0.0, 0.0, 0.0, 1.0)  # 边界上算碰撞
    assert not point_circle_collision(1.01, 0.0, 0.0, 0.0, 1.0)


def test_segment_circle_collision():
    assert segment_circle_collision(0, 0, 2, 0, 1, 0, 0.5)  # 线段穿过圆
    assert not segment_circle_collision(0, 0, 2, 0, 1, 2, 0.5)  # 线段在圆外
    assert segment_circle_collision(0, 0, 0, 2, 0, 1, 0.5)  # 端点在圆内


def test_bresenham_cells_includes_endpoints():
    cells = list(bresenham_cells(0, 0, 0, 3))
    assert cells == [(0, 0), (0, 1), (0, 2), (0, 3)]


def _empty_map():
    return GridMap(np.zeros((10, 10), dtype=np.int8), resolution=1.0, inflation_radius_m=0.0)


def test_line_of_sight_free_empty_map():
    grid = _empty_map()
    assert line_of_sight_free(grid, 0.5, 9.5, 9.5, 0.5)


def test_line_of_sight_blocked():
    grid = GridMap(np.zeros((20, 20), dtype=np.int8), resolution=1.0, inflation_radius_m=0.0)
    # 直线从 (row 10, col 0) 到 (row 19, col 9)，对角线经过 (row 15, col 5)
    grid.grid[15, 5] = 1
    grid.inflated = grid._inflate()
    assert not line_of_sight_free(grid, 0.5, 9.5, 9.5, 0.5)


def test_line_of_sight_grazing_misses_obstacle():
    # 直线沿第 0 行走，障碍在第 5 行，不应挡住（擦边情形）
    grid = _empty_map()
    grid.grid[5, 5] = 1
    grid.inflated = grid._inflate()
    assert line_of_sight_free(grid, 0.5, 9.5, 9.5, 9.5)
