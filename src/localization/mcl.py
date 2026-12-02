"""MCL 主类（规划书 §6.5，D6 拼装 / D10 扩展全局模式）。

状态：particles (N,3) 数组、weights (N,) 数组。
step(delta, scan) 顺序锁死：
    1. particles = sample_motion(particles, *delta, ...)          # 预测
    2. log_w = field.log_weights(particles, scan 抽样束...)        # 加权
    3. weights = normalize(exp(log_w - max))
    4. est = estimate()                                            # 圆均值
    5. if ESS < ess_ratio * N: particles = particles[resample()]; weights = 1/N
    6. (仅 global 模式) 绑架监测: 记录最近 10 步平均最大权重，过低则下一步注入随机粒子
位姿估计：
    x_bar = sum(w * x); y_bar = sum(w * y)
    theta_bar = atan2(sum(w * sin(theta)), sum(w * cos(theta)))   # 圆均值，禁止算术平均
初始化：
    tracking: 在给定 pose 附近撒高斯 (sigma_xy, sigma_theta)
    global:   xy 在原始栅格自由格内均匀（落障碍的重撒），theta 在 (-pi, pi] 均匀
"""

from __future__ import annotations

import numpy as np

from src.common.types import Estimate, Pose, Scan
from src.maps.grid_map import GridMap


class MCLocalizer:
    def __init__(self, grid: GridMap, cfg, rng: np.random.Generator):
        raise NotImplementedError("TODO (D6): 建似然场、备好粒子数组。")

    def initialize(self, mode: str, pose: Pose | None = None) -> None:
        raise NotImplementedError("TODO (D6 tracking / D10 global): 两种撒点。")

    def step(self, d_trans: float, d_rot: float, scan: Scan) -> Estimate:
        raise NotImplementedError("TODO (D6): 按文件头顺序拼装五步。")
