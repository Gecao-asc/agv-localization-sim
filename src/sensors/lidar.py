"""模拟 2D 激光雷达（规划书 §3.2 / §6.2，D2 实现）。

原理：在原始栅格（inflated=False）上，从给定真值位姿出发，
对每束光沿其方向做 Bresenham 步进，第一次遇到占据格即停，
距离 = 步数 * 分辨率；超过 max_range 记 max_range（无回波）。
最后给每束加 N(0, sigma_true) 高斯噪声并裁剪到 [0.1, max_range]。

伪代码（D2 照此写）：
    for 每束 b:
        ang = pose.theta + angle_min + b * angle_increment   # 绝对方向
        沿 (cos ang, sin ang) 在原始栅格上步进:
            用 world_to_grid 查当前点，grid==1 -> 停
            走满 max_range 还没撞 -> range = max_range
        ranges[b] = 步行距离
    ranges += rng.normal(0, sigma_true, size=n_beams)
    ranges = clip(ranges, 0.1, max_range)

注意：全项目只有"真车"调用本函数；粒子打分走似然场，不许在这里给粒子投射。
"""

from __future__ import annotations

import numpy as np

from src.common.types import Pose, Scan
from src.maps.grid_map import GridMap


def cast_scan(grid: GridMap, pose: Pose, n_beams: int = 72, max_range: float = 8.0,
              sigma_true: float = 0.03, rng: np.random.Generator | None = None) -> Scan:
    """在 pose 处生成一次扫描。rng 为 None 时不加噪声（单测用）。"""
    raise NotImplementedError("TODO (D2): 按文件头伪代码实现 ray casting。")
