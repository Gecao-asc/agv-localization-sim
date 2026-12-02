"""Pygame 渲染（规划书 §8，D13 实现）：地图/参考路径/三轨迹/激光束/粒子云/HUD。

沿用项目一 renderer 的分层与键盘经验：动作分发写在事件循环外、每帧先重置 action=None；
粒子用小圆点批量画（500 个点逐个 draw.circle 可接受，不要逐个建 Surface）。
"""

from __future__ import annotations


def _todo():
    raise NotImplementedError("TODO (D13): 渲染层。")
