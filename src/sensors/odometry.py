"""带噪里程计（规划书 §3.3，D3 实现）。

里程计只报相邻两步的运动增量 (d_trans, d_rot)，不报绝对位姿。
真值增量从相邻真值位姿反算（车体系）：
    dx = x2 - x1; dy = y2 - y1
    d_rot = normalize(theta2 - theta1)
    d_trans = dx*cos(theta1) + dy*sin(theta1)   # 投影到车头方向（本项目无倒车，取带符号值）
加噪口径（真值噪声，生成端）：
    d_trans_noisy = d_trans * (1 + scale_drift) + N(0, sigma_trans_const + sigma_trans_prop*|d_trans|)
    d_rot_noisy   = d_rot + N(0, sigma_rot_const + sigma_rot_prop*|d_rot|)
航位推算（基线）：把带噪增量按运动学逐个积分，得到 odom_pose，全程不纠正。

伪代码在每日清单 D3；本文件两个函数：
    noisy_delta(prev, cur, cfg, rng) -> (d_trans, d_rot)
    integrate_delta(pose, d_trans, d_rot) -> Pose   # 与运动模型共用同一个积分写法
"""

from __future__ import annotations

import numpy as np
import math
from src.common.types import Pose
from src.common.geometry import normalize_angle


def noisy_delta(prev: Pose, cur: Pose, cfg, rng: np.random.Generator) -> tuple[float, float]:
    
    dx = cur.x - prev.x
    dy = cur.y - prev.y
    d_rot = normalize_angle(cur.theta - prev.theta)
    d_trans = dx * math.cos(prev.theta) + dy * math.sin(prev.theta)

    s_t = cfg.sigma_trans_const + cfg.sigma_trans_prop * abs(d_trans)
    s_r = cfg.sigma_rot_const +cfg.sigma_rot_prop * abs(d_rot)

    d_trans_noisy = d_trans * (1 + cfg.scale_drift) + (rng.normal(0, s_t) if rng is not None else 0)
    d_rot_noisy = d_rot + (rng.normal(0, s_r) if rng is not None else 0)

    return d_trans_noisy, normalize_angle(d_rot_noisy)

def integrate_delta(pose: Pose, d_trans: float, d_rot: float) -> Pose:

    theta_new = normalize_angle(pose.theta + d_rot)
    
    return Pose(pose.x + d_trans * math.cos(theta_new), 
                pose.y + d_trans * math.sin(theta_new), 
                theta_new) 
