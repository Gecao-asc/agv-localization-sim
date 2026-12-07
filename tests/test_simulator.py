"""D7 验收测试：simulator.run_episode 主循环拼装（规划书 §4.1）。"""
import numpy as np
from src.common.config import AppConfig
from src.common.types import Pose
from src.maps.warehouse import build_warehouse_map
from src.planner.astar import AStarPlanner
from src.sim.simulator import run_episode

def _straight():
    grid = build_warehouse_map()
    return grid, [(6.0, 10.0), (18.0, 10.0)]

def test_straight_run_arrives_and_tracks():
    grid, path = _straight()
    out = run_episode(grid, path, AppConfig(), seed=42)
    assert out["arrived"]
    assert out["est"].shape[1] == 3 and out["est"].shape[0] > 20
    half = len(out["pos_err"]) // 2
    assert out["pos_err"][half:].mean() < 0.3
    assert np.all(np.isfinite(out["pos_err"]))

def test_full_path_run_tracks():
    grid = build_warehouse_map()
    plan = AStarPlanner().plan(grid, Pose(2.0, 2.0), Pose(22.0, 17.0))
    assert plan.success
    out = run_episode(grid, plan.path, AppConfig(), seed=42)
    assert out["arrived"]
    half = len(out["pos_err"]) // 2
    assert out["pos_err"][half:].mean() < 0.3, out["pos_err"][half:].mean()
    assert out["ang_err"][half:].mean() < 0.2

def test_same_seed_deterministic():
    grid, path = _straight()
    a = run_episode(grid, path, AppConfig(), seed=7)
    b = run_episode(grid, path, AppConfig(), seed=7)
    assert np.array_equal(a["est"], b["est"])

def test_odom_baseline_drifts_more_than_mcl():
    grid, path = _straight()
    out = run_episode(grid, path, AppConfig(), seed=42)
    odom_final = np.hypot(out["odom"][-1, 0] - out["true"][-1, 0],
                          out["odom"][-1, 1] - out["true"][-1, 1])
    assert odom_final > out["pos_err"][-1]
