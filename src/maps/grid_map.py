"""栅格地图（大纲 §3.1、§6）：GridMap 是全项目唯一的坐标变换出处。

坐标系约定（全项目统一）：
- 世界坐标：原点在地图左下角，x 向右、y 向上，单位 m。
- 栅格坐标：(row, col)，row 从上往下数（row=0 是地图最顶行）。
- 转换公式只允许出现在这一个文件里，其他模块禁止自己换算，
  一律调用 world_to_grid / grid_to_world。

膨胀（大纲 §3.1）：机器人半径 0.30m + 安全裕量 0.10m = 膨胀半径 0.40m。
实现口径：以障碍栅格中心为圆心，把中心距离 <= 0.40m 的栅格都标为膨胀障碍
（0.40 / 0.25 = 1.6 格，搜索窗口向上取整为 2 格）。规划一律在膨胀后的栅格上做，
原始栅格只用于渲染和动态障碍判定。
"""

from __future__ import annotations

import math

import numpy as np


class GridMap:
    def __init__(self, grid: np.ndarray, resolution: float = 0.25, inflation_radius_m: float = 0.40):
        """grid: 2D 数组，0=空闲、1=障碍，形状 (rows, cols)。"""
        grid = np.asarray(grid)
        if grid.ndim != 2:
            raise ValueError("grid 必须是二维数组")
        self.grid = (grid > 0).astype(np.int8)  # 原始栅格
        self.rows, self.cols = self.grid.shape
        self.resolution = float(resolution)
        self.inflation_radius_m = float(inflation_radius_m)
        self.width_m = self.cols * self.resolution
        self.height_m = self.rows * self.resolution
        self.inflated = self._inflate()

    # ---- 坐标变换（全项目唯一出处） ----
    def world_to_grid(self, x: float, y: float) -> tuple[int, int]:
        """世界坐标 -> (row, col)。超出边界时钳制到边界内。"""
        col = int(math.floor(x / self.resolution))
        row = int(math.floor((self.height_m - y) / self.resolution))
        col = min(max(col, 0), self.cols - 1)
        row = min(max(row, 0), self.rows - 1)
        return row, col

    def grid_to_world(self, row: int, col: int) -> tuple[float, float]:
        """栅格中心 -> 世界坐标。"""
        x = (col + 0.5) * self.resolution
        y = self.height_m - (row + 0.5) * self.resolution
        return x, y

    # ---- 查询 ----
    def in_bounds(self, row: int, col: int) -> bool:
        return 0 <= row < self.rows and 0 <= col < self.cols

    def is_free(self, row: int, col: int, inflated: bool = True) -> bool:
        """该栅格是否可通行。默认查膨胀栅格（规划用）；inflated=False 查原始栅格。"""
        if not self.in_bounds(row, col):
            return False
        grid = self.inflated if inflated else self.grid
        return bool(grid[row, col] == 0)

    def is_free_world(self, x: float, y: float, inflated: bool = True) -> bool:
        row, col = self.world_to_grid(x, y)
        return self.is_free(row, col, inflated=inflated)

    # ---- 膨胀 ----
    def _inflate(self) -> np.ndarray:
        inflated = self.grid.copy()
        if self.inflation_radius_m <= 0:
            return inflated
        radius_cells = self.inflation_radius_m / self.resolution
        window = int(math.ceil(radius_cells))
        occupied = np.argwhere(self.grid > 0)
        for r, c in occupied:
            for dr in range(-window, window + 1):
                for dc in range(-window, window + 1):
                    if dr * dr + dc * dc > radius_cells * radius_cells:
                        continue
                    nr, nc = r + dr, c + dc
                    if self.in_bounds(nr, nc):
                        inflated[nr, nc] = 1
        return inflated

    # ---- 可视化 ----
    def to_ascii(self, path: list[tuple[float, float]] | None = None,
                 start: tuple[float, float] | None = None,
                 goal: tuple[float, float] | None = None) -> str:
        """ASCII 打印：'#'=障碍，'.'=空闲，'S'=起点，'G'=目标，'*'=路径。"""
        chars = np.full((self.rows, self.cols), ".", dtype="<U1")
        chars[self.grid > 0] = "#"
        if path:
            for x, y in path:
                r, c = self.world_to_grid(x, y)
                if chars[r, c] == ".":
                    chars[r, c] = "*"
        if start is not None:
            r, c = self.world_to_grid(*start)
            chars[r, c] = "S"
        if goal is not None:
            r, c = self.world_to_grid(*goal)
            chars[r, c] = "G"
        return "\n".join("".join(row) for row in chars)
