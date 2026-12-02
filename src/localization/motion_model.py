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


def sample_motion(particles: np.ndarray, d_trans: float, d_rot: float,
                  cfg, model_scale: float, rng: np.random.Generator) -> np.ndarray:
    """particles (N,3) -> 传播后的 (N,3)。不修改入参。"""
    raise NotImplementedError("TODO (D5): 向量化采样 + 批量积分 + 角度归一化。")
