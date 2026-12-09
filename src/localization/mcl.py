
from __future__ import annotations

import numpy as np
import math

from src.common.types import Estimate, Pose, Scan
from src.maps.grid_map import GridMap
from src.localization.likelihood_field import LikelihoodField
from time import perf_counter
from src.localization.motion_model import sample_motion
from src.localization.resampling import effective_sample_size, low_variance_resample

GLOBAL_N = 2000 # global/重启粒子数（tracking 仍用 cfg 的 500）
ANNEAL_SIGMA0 = 1.0 # 退火起始 sigma
ANNEAL_DECAY = 0.96 # 每更新衰减
ANNEAL_STEPS = 55 # 退火步数（约 11 s）
LML_THRESHOLD = -1.0 # 绑架触发阈值（健康 -0.44 / 丢定位 -3.6）
LML_WINDOW = 10 # 触发判定的滑动窗口（更新步）
RESTART_COOLDOWN = 20 # 两次重启最小间隔（更新步）

class MCLocalizer:
    def __init__(self, grid: GridMap, cfg, rng: np.random.Generator):
        self.grid, self.cfg, self.rng = grid, cfg, rng
        self.field = LikelihoodField(grid) 
        self.particles = None
        self.weights = None
        fr, fc = np.where(grid.grid == 0)
        self.free_xy = np.column_stack([(fc + 0.5) * grid.resolution, grid.height_m - (fr + 0.5) * grid.resolution])
        self.base_n = cfg.mcl.n_particles
        self.mode = "tracking"
        self.global_steps = 0
        self.lml_hist = []
        self.inject_enabled = False
        self.inject_next = False
        self.inject_count = 0
        self.cooldown = 0
        self.just_shrank = False
        self.last_lml = float("nan")

    def _sample_uniform(self, n):
        idx = self.rng.integers(0, len(self.free_xy), n)
        xy = self.free_xy[idx] + self.rng.uniform(-self.grid.resolution / 2, self.grid.resolution / 2, (n, 2))
        th = self.rng.uniform(-np.pi, np.pi, n)
        return np.column_stack([xy, th])
    
    def initialize(self, mode, pose = None, inject = None):
        self.mode = mode
        self.global_steps = 0
        self.lml_hist = []
        self.inject_next = False
        self.inject_count = 0
        self.cooldown = 0
        self.just_shrank = False
        self.inject_enabled = (mode == "global") if inject is None else inject
        if mode == "global":
            self.N = max(self.base_n, GLOBAL_N)
            self.particles = self._sample_uniform(self.N)
        else:
            if pose is None:
                raise ValueError("tracking 模式必须给 pose")
            self.N = self.base_n
            self.particles = np.column_stack([
                        self.rng.normal(pose.x, self.cfg.mcl.init_sigma_xy_m, self.N),
                        self.rng.normal(pose.y, self.cfg.mcl.init_sigma_xy_m, self.N),
                        self.rng.normal(pose.theta, self.cfg.mcl.init_sigma_theta_rad, self.N),
                        ])
        self.weights = np.full(self.N, 1.0 / self.N)
        
    def step(self, d_trans: float, d_rot: float, scan: Scan) -> Estimate:
        if self.particles is None:
            raise RuntimeError("先调 initialize() 再调 step()。")
        t0 = perf_counter()

        # 0) 绑架重启：全图均匀重撒
        if self.inject_enabled and self.inject_next:
            self.particles = self._sample_uniform(max(self.base_n, GLOBAL_N))
            self.inject_count += 1
            self.inject_next = False
            self.cooldown = RESTART_COOLDOWN

        # 1) 预测（不变）
        self.particles = sample_motion(self.particles, d_trans, d_rot, self.cfg.odometry,
                                    self.cfg.mcl.model_scale, self.rng)

        # 2) 打分：global 时 sigma 退火；障碍/界外粒子清零
        idx = np.linspace(0, len(scan.ranges) - 1, self.cfg.lidar.score_beams).astype(int)
        angles = scan.angle_min + np.arange(len(scan.ranges)) * scan.angle_increment
        if self.mode == "global":
            sigma_eff = max(self.cfg.mcl.sigma_hit_m,
                            ANNEAL_SIGMA0 * ANNEAL_DECAY ** self.global_steps)
            self.global_steps += 1
        else:
            sigma_eff = self.cfg.mcl.sigma_hit_m
        log_w = self.field.log_weights(self.particles, scan.ranges[idx], angles[idx],
                                    scan.max_range, sigma_eff, self.cfg.mcl.p_rand)
        valid = self._valid_mask()
        log_w = np.where(valid, log_w, -1e6)
        w = np.exp(log_w - np.max(log_w))
        w /= np.sum(w)
        self.weights = w
        ess = effective_sample_size(w)

        # 3) 估计（global 走最重簇，tracking 走你原来的加权均值，都在 _estimate 里）
        est_pose = self._estimate()
        cov_xy = np.sum(w * ((self.particles[:, 0] - est_pose.x) ** 2
                            + (self.particles[:, 1] - est_pose.y) ** 2))

        # 4) 绑架监测（仅 inject_enabled 时）
        if self.inject_enabled:
            log_w_det = self.field.log_weights(self.particles, scan.ranges[idx], angles[idx],
                                            scan.max_range, self.cfg.mcl.sigma_hit_m,
                                            self.cfg.mcl.p_rand)
            lv = log_w_det[valid] if np.any(valid) else log_w_det
            n_scored = max(1, int(np.sum(scan.ranges[idx] < scan.max_range - 1e-9)))
            m = np.max(lv)
            lml = (m + np.log(np.mean(np.exp(lv - m)))) / n_scored
            self.lml_hist.append(lml)
            self.last_lml = lml
            if self.cooldown > 0:
                self.cooldown -= 1
            elif self.mode == "global" and self.global_steps < ANNEAL_STEPS:
                pass  # 退火中不判重启
            elif len(self.lml_hist) >= LML_WINDOW:
                if np.mean(self.lml_hist[-LML_WINDOW:]) < LML_THRESHOLD:
                    self.inject_next = True
                    self.mode = "global"
                    self.global_steps = 0
                elif self.mode == "global" and self.global_steps >= ANNEAL_STEPS:
                    self.mode = "tracking"
                    if self.particles.shape[0] > self.base_n:
                        k = self.particles.shape[0] // self.base_n
                        sidx = low_variance_resample(self.weights, self.rng)[::k][:self.base_n]
                        self.particles = self.particles[sidx]
                        self.weights = np.full(self.base_n, 1.0 / self.base_n)
                        self.just_shrank = True

        # 5) 重采样：退火期阈值 0.5N + 粗化；刚缩过粒子本步跳过
        N = self.particles.shape[0]
        annealing = (self.mode == "global" and self.global_steps < ANNEAL_STEPS)
        ess_thresh = (0.5 if annealing else self.cfg.mcl.ess_ratio) * N
        if self.just_shrank:
            self.just_shrank = False
        elif ess < ess_thresh:
            self.particles = self.particles[low_variance_resample(self.weights, self.rng)]
            self.weights = np.full(N, 1.0 / N)
            if annealing:
                self.particles[:, 0] += self.rng.normal(0, 0.2, N)
                self.particles[:, 1] += self.rng.normal(0, 0.2, N)
                self.particles[:, 2] = (self.particles[:, 2]
                                        + self.rng.normal(0, 0.15, N) + np.pi) % (2 * np.pi) - np.pi

        return Estimate(est_pose, cov_xy=cov_xy,
                        ess=ess, update_time_ms=(perf_counter() - t0) * 1000)

    def _estimate(self):
        w = self.weights
        if self.mode == "global":
            W = int(self.grid.width_m)
            cx = np.clip((self.particles[:, 0]).astype(int), 0, W - 1)
            cy = np.clip((self.particles[:, 1]).astype(int), 0, int(self.grid.height_m) - 1)
            key = cy * W + cx
            tot = np.bincount(key, weights=w, minlength=W * int(self.grid.height_m))
            sel = key == int(np.argmax(tot))
            ws = w[sel] / w[sel].sum()
            x = float(np.sum(ws * self.particles[sel, 0]))
            y = float(np.sum(ws * self.particles[sel, 1]))
            th = math.atan2(float(np.sum(ws * np.sin(self.particles[sel, 2]))),
            float(np.sum(ws * np.cos(self.particles[sel, 2]))))
            return Pose(x, y, th)

        x_bar = np.sum(w * self.particles[:, 0])
        y_bar = np.sum(w * self.particles[:, 1])
        theta_bar = np.arctan2(np.sum(w * np.sin(self.particles[:, 2])),
                            np.sum(w * np.cos(self.particles[:, 2])))
        return Pose(x_bar, y_bar, theta_bar)

    def _valid_mask(self):
        px, py = self.particles[:, 0], self.particles[:, 1]
        cols = np.clip((px / self.grid.resolution).astype(int), 0, self.grid.cols - 1)
        rows = np.clip(((self.grid.height_m - py) / self.grid.resolution).astype(int),
                       0, self.grid.rows - 1)
        return ((px >= 0) & (px < self.grid.width_m) & (py >= 0) & (py < self.grid.height_m)
                & (self.grid.grid[rows, cols] == 0))    