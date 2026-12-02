"""Pure Pursuit 轨迹跟踪（大纲 §6.4，D7 实现）。

前视距离 Ld = clamp(k·v, 0.4, 1.2)，k=0.8；在平滑路径上找距机器人 >= Ld 的
第一个点为追踪点；ω = 2·v·sin(α)/Ld；弯道按曲率降速。
分工（写进 README）：Pure Pursuit 决定“想往哪走”，DWA 决定“现在能怎么走”。
"""

from __future__ import annotations
from src.common.types import Pose
from src.common.geometry import normalize_angle

import math

def pure_pursuit_control(pose:Pose, path:list[tuple[float,float]], v_current, v_max = 1.0, omega_max = 1.5, k = 0.8, 
                         ld_min = 0.4, ld_max = 1.2):
    Ld = max(ld_min, min(ld_max, k * v_current))
    d_com = math.inf
    length = len(path)
    for i in range(0,length):
        d = math.hypot(path[i][0] - pose.x, path[i][1] - pose.y)
        if d < d_com:
            nearest = i
            d_com = d
    flag = False
    for i in range(nearest,length):
        if math.hypot(path[i][0] - pose.x, path[i][1] - pose.y) >= Ld:
            pursuit_point = path[i]
            flag = True
            break
    if not flag:
        pursuit_point = path[length-1]
    tx, ty = pursuit_point    # 追踪点先解包成两个数
    alpha = normalize_angle(math.atan2(ty - pose.y, tx - pose.x) - pose.theta)
    omega = 2 * v_current * math.sin(alpha) / Ld
    omega = max(-omega_max, min(omega_max, omega))
    v = v_max * (1 - 0.5 * abs(omega) / omega_max)
    v = max(0.2, v)
    return (v, omega)


    
