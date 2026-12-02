"""test_grid_map：世界↔栅格坐标往返一致、膨胀、窄通道、仓库图尺寸（大纲 §11）。"""

import numpy as np

from src.maps.grid_map import GridMap
from src.maps.warehouse import GOAL, START, build_warehouse_map


def test_world_grid_round_trip():
    grid = GridMap(np.zeros((80, 100), dtype=np.int8), resolution=0.25)
    for x, y in [(0.1, 0.1), (2.0, 10.0), (12.5, 10.0), (23.0, 10.0), (24.9, 19.9)]:
        row, col = grid.world_to_grid(x, y)
        x2, y2 = grid.grid_to_world(row, col)
        assert abs(x - x2) < 0.25 and abs(y - y2) < 0.25, (x, y, x2, y2)


def test_warehouse_size_and_start_goal_free():
    grid = build_warehouse_map()
    assert (grid.rows, grid.cols) == (80, 100)
    assert abs(grid.width_m - 25.0) < 1e-9 and abs(grid.height_m - 20.0) < 1e-9
    assert grid.is_free_world(*START, inflated=True), "起点在膨胀后应可通行"
    assert grid.is_free_world(*GOAL, inflated=True), "目标在膨胀后应可通行"


def test_inflation_blocks_immediate_neighbours():
    # 单个障碍：中心距离 <= 0.40m 的格子被膨胀（正交 0.25m、斜向约 0.35m），
    # 2 格外（0.50m）不被膨胀。
    grid = np.zeros((11, 11), dtype=np.int8)
    grid[5, 5] = 1
    g = GridMap(grid, resolution=0.25, inflation_radius_m=0.40)
    assert not g.is_free(5, 6, inflated=True)  # 0.25m
    assert not g.is_free(6, 6, inflated=True)  # 约 0.35m
    assert g.is_free(5, 7, inflated=True)  # 0.50m
    assert g.is_free(5, 6, inflated=False)  # 原始栅格不受膨胀影响


def _wall_with_gap(gap_cols: int) -> GridMap:
    """20×20 图，中间一堵横墙，只留 gap_cols 格宽的缺口；用于窄通道测试。"""
    grid = np.zeros((20, 20), dtype=np.int8)
    grid[10, :] = 1
    start = (20 - gap_cols) // 2
    grid[10, start:start + gap_cols] = 0
    return GridMap(grid, resolution=0.25, inflation_radius_m=0.40)


def test_narrow_channel_blocked_and_wide_channel_open():
    # 缺口 2 格（约 0.5m，接近大纲说的 0.6m 窄通道）：膨胀后两侧墙各吃掉 0.40m，
    # 缺口内所有格子都被膨胀，上下不连通。
    narrow = _wall_with_gap(2)
    assert not any(narrow.is_free(10, c, inflated=True) for c in range(20))
    # 缺口 4 格（1.0m）：中间格子距墙中心 0.50m > 0.40m，仍可通行。
    wide = _wall_with_gap(4)
    assert any(wide.is_free(10, c, inflated=True) for c in range(20))
