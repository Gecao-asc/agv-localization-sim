"""A* 基线（大纲 §6.2，D2 完成）。

规格（锁死）：
- 8 邻域移动；对角移动代价 sqrt(2)；对角穿越两正交邻格均为障碍时禁止该对角移动
  （防穿墙角：对角线经过的两个正交邻格任一为障碍即禁止）。
- 启发函数：Octile 距离（与 8 邻域代价一致，保证 admissible）。
- 优先队列用 heapq；closed 用 dict 记录 g 值；同格点更优 g 值允许更新。
- expanded_nodes = 从 open list 弹出的节点数（真实计数，JPS 对照用同一口径）。
"""

from __future__ import annotations

import heapq
import math
import time

from src.common.types import PlanResult, Pose
from src.maps.grid_map import GridMap
from src.planner.base import BasePlanner

SQRT2 = math.sqrt(2.0)
# (d_row, d_col, cost)：8 邻域
NEIGHBORS = [
    (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
    (-1, -1, SQRT2), (-1, 1, SQRT2), (1, -1, SQRT2), (1, 1, SQRT2),
]


def octile_distance(r0: int, c0: int, r1: int, c1: int) -> float:
    """Octile 启发：dx, dy 为格数；与 8 邻域代价一致。"""
    dx, dy = abs(c1 - c0), abs(r1 - r0)
    return max(dx, dy) + (SQRT2 - 1.0) * min(dx, dy)


class AStarPlanner(BasePlanner):
    def plan(self, grid: GridMap, start: Pose, goal: Pose) -> PlanResult:
        t0 = time.perf_counter()
        start_rc = grid.world_to_grid(start.x, start.y)
        goal_rc = grid.world_to_grid(goal.x, goal.y)

        if not grid.is_free(*start_rc, inflated=True):
            return PlanResult(success=False, failure_reason="start_blocked",
                              planning_time_ms=(time.perf_counter() - t0) * 1000.0)
        if not grid.is_free(*goal_rc, inflated=True):
            return PlanResult(success=False, failure_reason="goal_blocked",
                              planning_time_ms=(time.perf_counter() - t0) * 1000.0)

        # open: (f, tie_breaker, row, col)；tie_breaker 保证 heap 元素可比
        counter = 0
        open_heap: list[tuple[float, int, int, int]] = []
        heapq.heappush(open_heap, (octile_distance(*start_rc, *goal_rc), counter, *start_rc))
        g_score = {start_rc: 0.0}
        came_from: dict[tuple[int, int], tuple[int, int]] = {}
        expanded = 0

        while open_heap:
            _, _, r, c = heapq.heappop(open_heap)
            current = (r, c)
            expanded += 1
            if current == goal_rc:
                path_rc = [current]
                while current in came_from:
                    current = came_from[current]
                    path_rc.append(current)
                path_rc.reverse()
                path = [grid.grid_to_world(rr, cc) for rr, cc in path_rc]
                length = sum(
                    math.hypot(path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1])
                    for i in range(len(path) - 1)
                )
                return PlanResult(path=path, success=True, expanded_nodes=expanded,
                                  planning_time_ms=(time.perf_counter() - t0) * 1000.0,
                                  path_length_m=length)
            for dr, dc, cost in NEIGHBORS:
                nr, nc = r + dr, c + dc
                if not grid.is_free(nr, nc, inflated=True):
                    continue
                if dr != 0 and dc != 0:
                    # 防穿墙角：对角线经过的两个正交邻格任一被占即禁止
                    if not grid.is_free(r + dr, c, inflated=True) or not grid.is_free(r, c + dc, inflated=True):
                        continue
                tentative_g = g_score[current] + cost
                neighbour = (nr, nc)
                if tentative_g < g_score.get(neighbour, math.inf):
                    g_score[neighbour] = tentative_g
                    came_from[neighbour] = current
                    counter += 1
                    f = tentative_g + octile_distance(nr, nc, *goal_rc)
                    heapq.heappush(open_heap, (f, counter, nr, nc))

        return PlanResult(success=False, expanded_nodes=expanded,
                          planning_time_ms=(time.perf_counter() - t0) * 1000.0,
                          failure_reason="no_path")
