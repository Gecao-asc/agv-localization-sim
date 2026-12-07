"""模拟 2D 激光雷达（规划书 §3.2 / §6.2，D2 实现）。

原理：在原始栅格（inflated=False）上，从给定真值位姿出发，
对每束光沿其方向做 Bresenham 步进，第一次遇到占据格即停，
距离 = 步数 * 分辨率；超过 max_range 记 max_range（无回波）。
最后给每束加 N(0, sigma_true) 高斯噪声并裁剪到 [0.1, max_range]。

"""

from __future__ import annotations

import numpy as np
import math

from src.common.types import Pose, Scan
from src.maps.grid_map import GridMap


def cast_scan(grid: GridMap, pose: Pose, n_beams: int = 72, max_range: float = 8.0,
              sigma_true: float = 0.03, rng: np.random.Generator | None = None) -> Scan:
    angle_min = -math.pi
    inc = 2*math.pi/n_beams
    ranges = np.full(n_beams, max_range)
    step = grid.resolution / 2

    for b in range(n_beams):
        ang = pose.theta + angle_min + b * inc      # 这束光朝哪
        dx, dy = math.cos(ang), math.sin(ang)                 # 朝向的单位向量

        r = 0.0                                     # 从原点出发, 距离从 0 开始攒
        while r < max_range:
            r += step                               # 往前挪半格, r 就变大一点
            px = pose.x + dx * r                    # 当前探到的点在哪
            py = pose.y + dy * r
            row, col = grid.world_to_grid(px, py)
            if grid.grid[row, col] == 1:            # 这个点落进障碍格了
                break                               # 停, 此时的 r 就是距离
        ranges[b] = min(r, max_range)

    if rng is not None and sigma_true > 0:
        hit = ranges < max_range                      # 打到东西的束
        noise = rng.normal(0.0, sigma_true, n_beams)
        ranges = np.where(hit, ranges + noise, ranges)  # 未命中束原样保持 8.0
        ranges = np.clip(ranges, 0.1, max_range)

    return Scan(ranges = ranges, angle_min = angle_min, angle_increment = inc, max_range = max_range)
