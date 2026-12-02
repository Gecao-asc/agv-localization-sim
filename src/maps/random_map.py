"""随机图生成器（大纲 §5、D3 用；实验一的随机图对照组）。

固定随机种子可复现；保证起点到目标在膨胀栅格上连通，
否则换种子重试（最多 100 次），还不通就沿直线“挖”一条通道兜底。
"""

from __future__ import annotations

from collections import deque

import numpy as np

from src.maps.grid_map import GridMap


def _connected(grid: np.ndarray, start_rc: tuple[int, int], goal_rc: tuple[int, int]) -> bool:
    rows, cols = grid.shape
    seen = {start_rc}
    queue = deque([start_rc])
    while queue:
        r, c = queue.popleft()
        if (r, c) == goal_rc:
            return True
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and grid[nr, nc] == 0 and (nr, nc) not in seen:
                seen.add((nr, nc))
                queue.append((nr, nc))
    return False


def generate_random_map(rows: int = 80, cols: int = 100, obstacle_density: float = 0.25,
                        seed: int = 0, resolution: float = 0.25,
                        inflation_radius_m: float = 0.40) -> GridMap:
    """生成随机图。density 为障碍占比（不含外墙）；起点左下、目标右上附近，固定在空闲区。"""
    rng = np.random.default_rng(seed)
    start_rc, goal_rc = (rows - 5, 4), (4, cols - 5)
    for _ in range(100):
        grid = (rng.random((rows, cols)) < obstacle_density).astype(np.int8)
        grid[0, :] = grid[-1, :] = 1
        grid[:, 0] = grid[:, -1] = 1
        # 起点/目标周围 3×3 清空，保证落点合法
        for r0, c0 in (start_rc, goal_rc):
            grid[max(0, r0 - 1):r0 + 2, max(0, c0 - 1):c0 + 2] = 0
        candidate = GridMap(grid, resolution=resolution, inflation_radius_m=inflation_radius_m)
        if _connected(candidate.inflated, start_rc, goal_rc):
            return candidate
    # 兜底：沿起点→目标的直线挖通（100 次重试都没连通时才走这里）
    grid = (rng.random((rows, cols)) < obstacle_density).astype(np.int8)
    grid[0, :] = grid[-1, :] = 1
    grid[:, 0] = grid[:, -1] = 1
    r, c = start_rc
    while (r, c) != goal_rc:
        grid[max(0, r - 1):r + 2, max(0, c - 1):c + 2] = 0
        if r != goal_rc[0]:
            r += 1 if goal_rc[0] > r else -1
        elif c != goal_rc[1]:
            c += 1 if goal_rc[1] > c else -1
    # 循环在到达目标时退出，目标周围的 3×3 也必须清空，否则附近障碍膨胀后
    # 可能把目标格压住（曾导致 seed=7 的目标点 goal_blocked）。
    grid[max(0, goal_rc[0] - 1):goal_rc[0] + 2,
         max(0, goal_rc[1] - 1):goal_rc[1] + 2] = 0
    candidate = GridMap(grid, resolution=resolution, inflation_radius_m=inflation_radius_m)
    if _connected(candidate.inflated, start_rc, goal_rc):
        return candidate
    # 最后兜底：空图一定连通（牺牲随机性，保证可用）
    return GridMap(np.zeros((rows, cols), dtype=np.int8), resolution=resolution,
                   inflation_radius_m=inflation_radius_m)
