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

from src.common.types import Pose


def noisy_delta(prev: Pose, cur: Pose, cfg, rng: np.random.Generator) -> tuple[float, float]:
    raise NotImplementedError("TODO (D3): 真值增量反算 + 比例噪声 + 尺度漂移。")


def integrate_delta(pose: Pose, d_trans: float, d_rot: float) -> Pose:
    raise NotImplementedError("TODO (D3): 先转再走还是先走再转，全项目统一一种并写进注释。")
