"""路径平滑（大纲 §6.2，D6 实现）。

两步：1) 视线剪枝（LOS 贪心连最远可见点）；2) B 样条平滑（scipy splprep/splev，
按 0.1m 间隔重采样）。3) 平滑后碰撞复检（必做）：重采样点逐点查膨胀栅格，
任一点碰撞则回退到剪枝后路径，回退事件要计数。
"""

from __future__ import annotations

from src.maps.grid_map import GridMap
from src.common.geometry import line_of_sight_free
from scipy.interpolate import splprep, splev
from src.metrics import path_length
import math
import numpy as np


def prune_path(grid:GridMap, path:list[tuple[float,float]]):
    length =  len(path)
    if length <= 2:
        return path
    out = [path[0]]
    i = 0
    while i < len(path) - 1:
        j = len(path) - 1
        while not line_of_sight_free(grid, *path[i], *path[j]):
            j -= 1
        out.append(path[j])
        i = j
    return out


def _densify(path:list[tuple[float,float]], spacing_m=1.0):
    dense = [path[0]]
    for a, b in zip(path, path[1:]):
        L = math.hypot(b[0] - a[0], b[1] - a[1])
        m = max(1, math.ceil(L / spacing_m))
        for k in range(1, m):
            t = k / m
            x = a[0] + t * (b[0] - a[0])
            y = a[1] + t * (b[1] - a[1])
            dense.append((x, y))
        dense.append(b)
    return dense


def smooth_path(grid:GridMap, path:list[tuple[float,float]], resample_interval_m=0.1):
    pruned = prune_path(grid, path)
    if len(pruned) < 4:
        return (pruned, False)
    dense = _densify(pruned)
    xs = [p[0] for p in dense]   # 把每个点的 x 挑出来，排成一列
    ys = [p[1] for p in dense]   # 把每个点的 y 挑出来，排成一列     
    tck, _ = splprep([xs, ys], s=0.0, k=3)
    total = path_length(pruned)
    n = int(total / resample_interval_m) + 1
    new_xs, new_ys = splev(np.linspace(0,1,n), tck)
    for x, y in zip(new_xs, new_ys):
        if not grid.is_free_world(x, y, inflated = True):
            return (pruned, True)
    smoothed = list(zip(new_xs, new_ys))
    return (smoothed, False)

