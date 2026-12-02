"""D1 环境与复用层自检：配置能读、仓库图能建、A* 能出路径、旧测试口径一致。

运行: python check_setup.py   期望最后一行打印 CHECK SETUP OK
"""

from __future__ import annotations

from src.common.config import load_config
from src.common.types import Pose
from src.maps.warehouse import build_warehouse_map, START, GOAL
from src.planner.astar import AStarPlanner


def main() -> None:
    cfg = load_config()
    assert cfg.mcl.n_particles == 500 and cfg.lidar.n_beams == 72, "config 参数不对"
    grid = build_warehouse_map(cfg.map.resolution, cfg.map.inflation_radius_m)
    assert grid.grid.shape == (80, 100), f"栅格形状 {grid.grid.shape}"
    res = AStarPlanner().plan(grid, Pose(*START, 0.0), Pose(*GOAL, 0.0))
    assert res.success, f"A* 失败: {res.failure_reason}"
    print(f"A* warehouse: length={res.path_length_m:.2f} m, expanded={res.expanded_nodes}")
    print("CHECK SETUP OK")


if __name__ == "__main__":
    main()
