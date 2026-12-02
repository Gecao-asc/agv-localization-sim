"""差速运动学（大纲 §3.2，D7 实现，全项目唯一实现）。

x' = x + v·cos(θ)·dt
y' = y + v·sin(θ)·dt
θ' = normalize(θ + ω·dt)
"""

from __future__ import annotations

from src.common.types import Pose
from src.common.geometry import normalize_angle

import math



def update_pose(pose:Pose, v, omega, dt = 0.1):
    x_new = pose.x + v * math.cos(pose.theta) * dt
    y_new = pose.y + v * math.sin(pose.theta) * dt
    theta_new = normalize_angle(pose.theta + omega * dt)
    return Pose(x_new, y_new, theta_new)
