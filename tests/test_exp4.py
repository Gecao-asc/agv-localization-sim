"""D12 验收测试：实验四对子生成与指标纯函数（不跑 simulator）。

跑：pytest tests/test_exp4.py -v
验三件事：对子可复现且合法、轨迹长计算、碰撞占比计算。
"""
import math
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "experiments"))

import numpy as np

from exp4_closed_loop import (MIN_PAIR_DIST_M, collide_frac,
                              polyline_length, sample_pairs)
from src.maps.warehouse import build_warehouse_map
from src.planner.astar import AStarPlanner


def test_sample_pairs_deterministic_and_legal():
    grid = build_warehouse_map()
    planner = AStarPlanner()
    a = sample_pairs(grid, planner, 5)
    b = sample_pairs(grid, planner, 5)
    assert [(s, g) for s, g, _ in a] == [(s, g) for s, g, _ in b], "同种子应抽出同一批对子"
    seen = set()
    for start, goal, path in a:
        assert grid.is_free_world(*start, inflated=True)
        assert grid.is_free_world(*goal, inflated=True)
        assert math.hypot(start[0] - goal[0], start[1] - goal[1]) >= MIN_PAIR_DIST_M
        assert (start, goal) not in seen
        seen.add((start, goal))
        assert len(path) >= 2


def test_polyline_length():
    assert polyline_length([(0.0, 0.0), (3.0, 0.0), (3.0, 4.0)]) == 7.0
    assert polyline_length([(1.0, 1.0)]) == 0.0


def test_collide_frac():
    grid = build_warehouse_map()
    free_pts = [(2.0, 2.0, 0.0)] * 4  # 已知空地（exp3 起点）
    assert collide_frac(grid, free_pts) == 0.0
    occ = np.argwhere(grid.grid > 0)[0]
    ox, oy = grid.grid_to_world(int(occ[0]), int(occ[1]))
    assert collide_frac(grid, [(ox, oy, 0.0)]) == 1.0
