"""固定仓库图（大纲 §3.1）：25m × 20m，100 × 80 栅格，分辨率 0.25m。

布局（行 row 从上往下 0–79，列 col 从左往右 0–99）：
- 四周墙体：最外圈 1 格。
- 4 排货架：行带 rows 14–21、30–37、46–53、62–69（每排深 2m），
  每排分左右两块，列 20–47 与 52–79。
- 通道：横向 5 条（rows 1–13、22–29、38–45、54–61、70–78）；
  纵向 3 条（cols 1–19 左侧起点区、48–51 中间、80–98 右侧目标区）。
- 默认起点 (2.0, 10.0)（左侧起点区）、默认目标 (23.0, 10.0)（右侧目标区），
  都在中间横向通道（rows 38–45）上，膨胀后仍可通行。
"""

from __future__ import annotations

import numpy as np

from src.maps.grid_map import GridMap

ROWS, COLS = 80, 100
START = (2.0, 10.0)
GOAL = (23.0, 10.0)
SHELF_ROW_BANDS = [(14, 21), (30, 37), (46, 53), (62, 69)]
SHELF_COL_BLOCKS = [(20, 47), (52, 79)]


def build_warehouse_grid() -> np.ndarray:
    """返回 80×100 的原始栅格（0=空闲、1=障碍）。"""
    grid = np.zeros((ROWS, COLS), dtype=np.int8)
    grid[0, :] = 1
    grid[-1, :] = 1
    grid[:, 0] = 1
    grid[:, -1] = 1
    for r0, r1 in SHELF_ROW_BANDS:
        for c0, c1 in SHELF_COL_BLOCKS:
            grid[r0:r1 + 1, c0:c1 + 1] = 1
    return grid


def build_warehouse_map(resolution: float = 0.25, inflation_radius_m: float = 0.40) -> GridMap:
    return GridMap(build_warehouse_grid(), resolution=resolution,
                   inflation_radius_m=inflation_radius_m)
