"""似然场观测模型（规划书 §6.3，D4 实现，本项目核心卖点之一）。

预计算：对原始栅格做 distance_transform_edt，得到每格到最近障碍的距离（单位 m）。
    dist_field_m = distance_transform_edt(grid.grid == 0) * grid.resolution
    （edt 给的是"每个自由格到最近障碍格的格数距离"，障碍格本身为 0。）

打分（全向量化，禁止逐粒子循环）：
    输入 particles (N,3)、scan、抽样束在车体系下的方向角 beams_rad (B,)
    端点（世界系）: ex = x + r*cos(theta + beams), ey = y + r*sin(theta + beams)  # (N,B)
    把端点换成栅格浮点坐标后最近邻查 dist_field_m -> d (N,B)
    每束似然: p = (1-p_rand) * exp(-d^2 / (2*sigma_hit^2)) + p_rand / max_range
    log_w = sum(log(p), axis=1)          # 必须对数域累加，连乘必下溢
    跳过 r >= max_range 的束（无回波不提供信息）: 那几束不计入 sum
    归一化: w = exp(log_w - max(log_w)); w /= sum(w)

伪代码细节见每日清单 D4。
"""

from __future__ import annotations

import numpy as np

from src.maps.grid_map import GridMap
from scipy.ndimage import distance_transform_edt


class LikelihoodField:
    def __init__(self, grid: GridMap):
        self.dist_field_m = distance_transform_edt(grid.grid == 0) * grid.resolution
        self.grid = grid

    def log_weights(self, particles: np.ndarray, ranges: np.ndarray,
                    beam_angles: np.ndarray, max_range: float,
                    sigma_hit: float, p_rand: float) -> np.ndarray:
        valid = ranges < max_range
        r = ranges[valid]
        ang = beam_angles[valid]
        ex = particles[:, 0:1] + r * np.cos(particles[:, 2:3] + ang)
        ey = particles[:, 1:2] + r * np.sin(particles[:, 2:3] + ang)

        col_f = ex / self.grid.resolution
        row_f = (self.grid.height_m - ey) / self.grid.resolution

        cf = np.clip(col_f - 0.5, 0, self.grid.cols - 1.001)
        rf = np.clip(row_f - 0.5, 0, self.grid.rows - 1.001)
        c0 = np.floor(cf).astype(int); r0 = np.floor(rf).astype(int)
        dc = cf - c0; dr = rf - r0
        F = self.dist_field_m
        d = (F[r0, c0] * (1 - dc) * (1 - dr) + F[r0, c0 + 1] * dc * (1 - dr)
            + F[r0 + 1, c0] * (1 - dc) * dr + F[r0 + 1, c0 + 1] * dc * dr)

        p = (1 - p_rand) * np.exp(-d ** 2/(2 * sigma_hit ** 2)) + p_rand/ max_range

        return np.sum(np.log(p), axis = 1)
