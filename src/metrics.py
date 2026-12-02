"""定位指标（规划书 §7 通用规则）：位置/航向 RMSE、收敛时间、成功率。

误差口径全项目统一：
    pos_err = hypot(est.x - true.x, est.y - true.y)
    ang_err = |normalize(est.theta - true.theta)|
收敛时间：pos_err 首次 < 阈值且之后连续保持 2 s 的时刻（每日清单 D8 给伪代码）。
"""

from __future__ import annotations

import numpy as np


def pose_errors(est: np.ndarray, true: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """est/true 均为 (T,3) -> (pos_err (T,), ang_err (T,))。"""
    raise NotImplementedError("TODO (D8): 向量化误差序列。")
