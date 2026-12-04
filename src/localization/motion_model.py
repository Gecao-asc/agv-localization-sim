"""里程计运动模型（规划书 §6.4，D5 实现）。

对每个粒子独立采样一份带噪增量，再积分传播：
    s_t = sigma_trans_const*model_scale + sigma_trans_prop*model_scale*|d_trans|
    s_r = sigma_rot_const*model_scale   + sigma_rot_prop*model_scale*|d_rot|
    dt_i = d_trans + N(0, s_t)   # (N,) 一次采样完，不要循环
    dr_i = d_rot   + N(0, s_r)
    用与 odometry.integrate_delta 完全相同的积分口径批量更新 (N,3)，角度归一化。

验收对拍：噪声置 0 时，sample_motion 的结果必须与逐个 integrate_delta 一致。
"""

from __future__ import annotations

import numpy as np
import math

def sample_motion(particles: np.ndarray, d_trans: float, d_rot: float,
                  cfg, model_scale: float, rng: np.random.Generator) -> np.ndarray:
    N = particles.shape[0]

    s_t = (cfg.sigma_trans_const + cfg.sigma_trans_prop * abs(d_trans)) * model_scale
    s_r = (cfg.sigma_rot_const + cfg.sigma_rot_prop * abs(d_rot)) * model_scale

    dt_i = d_trans + rng.normal(0, s_t, N)
    dr_i = d_rot + rng.normal(0, s_r, N)

    theta_new = (particles[:, 2] + dr_i + math.pi) % (2 * math.pi) - math.pi
    x_new = particles[:, 0] + dt_i * np.cos(theta_new)
    y_new = particles[:, 1] + dt_i * np.sin(theta_new)

    return np.column_stack([x_new, y_new, theta_new])