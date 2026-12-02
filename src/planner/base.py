"""全局规划器统一接口（大纲 §6.2）。

所有全局规划器（A*、JPS）都实现这一个接口，评测口径完全一致：
只读膨胀栅格；起点/终点落在障碍内时返回 success=False + failure_reason，
禁止抛异常到主循环。
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from src.common.types import PlanResult, Pose
from src.maps.grid_map import GridMap


class BasePlanner(ABC):
    @abstractmethod
    def plan(self, grid: GridMap, start: Pose, goal: Pose) -> PlanResult:
        """在膨胀栅格上规划从 start 到 goal 的路径（世界坐标）。"""
        raise NotImplementedError
