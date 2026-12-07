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
from src.localization.likelihood_field import LikelihoodField
from time import perf_counter
from src.localization.motion_model import sample_motion
from src.localization.resampling import effective_sample_size, low_variance_resample

class MCLocalizer:
    def __init__(self, grid: GridMap, cfg, rng: np.random.Generator):
        self.grid, self.cfg, self.rng = grid, cfg, rng
        self.field = LikelihoodField(grid) 
        self.particles = None
        self.weights = None
    
    def initialize(self, mode: str, pose: Pose | None = None) -> None:
        if mode != "tracking":
            raise NotImplementedError("global 模式是 D10 的事，D6 只实现tracking。")
        if pose is None:
            raise ValueError("tracking 模式必须给 pose。")
        N = self.cfg.mcl.n_particles
        self.particles = np.column_stack([
            self.rng.normal(pose.x, self.cfg.mcl.init_sigma_xy_m, N),
            self.rng.normal(pose.y, self.cfg.mcl.init_sigma_xy_m, N),
            self.rng.normal(pose.theta, self.cfg.mcl.init_sigma_theta_rad, N),
            ])
        self.particles[:, 2] = (self.particles[:, 2] + np.pi) % (2 * np.pi) - np.pi #撒点后归一化
        self.weights = np.full(N, 1.0 / N)

    def step(self, d_trans: float, d_rot: float, scan: Scan) -> Estimate:
        if self.particles is None:
            raise RuntimeError("先调 initialize() 再调 step()。")
        t0 = perf_counter()
        N = self.particles.shape[0]

        self.particles = sample_motion(self.particles, d_trans, d_rot, self.cfg.odometry,
                                       self.cfg.mcl.model_scale, self.rng)

        idx = np.linspace(0, len(scan.ranges) - 1, self.cfg.lidar.score_beams).astype(int)
        angles = scan.angle_min + np.arange(len(scan.ranges)) * scan.angle_increment
        log_w = self.field.log_weights(self.particles, scan.ranges[idx], angles[idx], scan.max_range,
                                    self.cfg.mcl.sigma_hit_m, self.cfg.mcl.p_rand)
        w = np.exp(log_w - np.max(log_w))
        w /= np.sum(w)

        x_bar = np.sum(w * self.particles[:, 0])
        y_bar = np.sum(w * self.particles[:, 1])
        theta_bar = np.arctan2(np.sum(w * np.sin(self.particles[:, 2])), np.sum(w * np.cos(self.particles[:, 2])))
        cov_xy = np.sum(w * ((self.particles[:, 0] - x_bar) ** 2 + (self.particles[:, 1] - y_bar) ** 2))
        ess = effective_sample_size(w)

        if ess < self.cfg.mcl.ess_ratio * N:
            self.particles = self.particles[low_variance_resample(w,self.rng)]
            w = np.full(N, 1.0 / N)
        self.weights = w

        return Estimate(Pose(x_bar, y_bar, theta_bar), cov_xy=cov_xy,
                        ess=ess, update_time_ms=(perf_counter() - t0) * 1000)
