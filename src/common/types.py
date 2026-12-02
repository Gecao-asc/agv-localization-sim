"""统一数据结构（大纲 §6.1）。全项目共用，改字段先改这里。"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Pose:
    """世界坐标位姿：原点在地图左下角，x 向右、y 向上，单位 m；角度弧度，逆时针为正。"""

    x: float
    y: float
    theta: float = 0.0


@dataclass
class PlanResult:
    """全局规划一次调用的完整结果。"""

    path: list[tuple[float, float]] = field(default_factory=list)  # 世界坐标路径点，可为空
    success: bool = False
    expanded_nodes: int = 0  # 扩展节点数：从 open list 弹出的节点数（A*/JPS 必须真实计数）
    planning_time_ms: float = 0.0  # time.perf_counter() 计时
    path_length_m: float = 0.0
    failure_reason: str | None = None  # 如 "start_blocked" / "goal_blocked" / "no_path"


@dataclass
class Scan:
    """一次激光扫描（规划书 §6.1）：ranges 单位 m，无回波处 = max_range。"""

    ranges: np.ndarray  # shape (n_beams,)
    angle_min: float = -3.141592653589793  # 第一束相对车头的角度（-π）
    angle_increment: float = 0.08726646259971647  # 2π/72
    max_range: float = 8.0


@dataclass
class Estimate:
    """MCL 一次更新的输出（规划书 §6.1）。"""

    pose: Pose
    cov_xy: float = 0.0  # 粒子集 xy 协方差的迹，发散监测用
    ess: float = 0.0  # 本步有效样本数
    update_time_ms: float = 0.0
