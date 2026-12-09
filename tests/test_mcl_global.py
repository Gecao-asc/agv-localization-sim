"""D10 验收：global 初始化 / 有效性掩码 / 绑架监测与重启 / 端到端收敛与恢复。"""
import math

import numpy as np
import pytest

from src.common.config import AppConfig
from src.common.types import Pose
from src.localization.mcl import MCLocalizer
from src.maps.warehouse import build_warehouse_map
from src.planner.astar import AStarPlanner
from src.sensors.lidar import cast_scan
from src.sim.simulator import run_episode


def _mcl(seed=0):
    grid = build_warehouse_map()
    return grid, MCLocalizer(grid, AppConfig(), np.random.default_rng(seed))


def _path(grid):
    plan = AStarPlanner().plan(grid, Pose(2.0, 2.0), Pose(22.0, 17.0))
    assert plan.success
    return plan.path


def test_global_init_particles_all_free():
    grid, mcl = _mcl()
    mcl.initialize("global")
    assert mcl.N >= 2000
    for x, y, _ in mcl.particles[::37]:  # 抽查
        assert grid.is_free_world(float(x), float(y), inflated=False)
    assert np.allclose(mcl.weights, 1.0 / mcl.N)


def test_global_init_spread_and_theta_range():
    _, mcl = _mcl()
    mcl.initialize("global")
    assert mcl.particles[:, 0].std() > 3.0
    assert mcl.particles[:, 1].std() > 2.0
    assert np.all(np.abs(mcl.particles[:, 2]) <= np.pi + 1e-9)


def test_tracking_init_unchanged():
    _, mcl = _mcl()
    mcl.initialize("tracking", Pose(5.0, 5.0, 0.3))
    assert mcl.N == 500
    d = np.hypot(mcl.particles[:, 0] - 5.0, mcl.particles[:, 1] - 5.0)
    assert d.max() < 2.0


def test_obstacle_particles_get_zero_weight():
    grid, mcl = _mcl()
    pose = Pose(2.125, 1.875, math.pi / 4)
    mcl.initialize("tracking", pose)
    # 把 10% 粒子塞进障碍格（地图角落墙内）
    mcl.particles[:50, 0] = 0.1
    mcl.particles[:50, 1] = 0.1
    scan = cast_scan(grid, pose, rng=np.random.default_rng(1))
    mcl.step(0.0, 0.0, scan)
    # 障碍内粒子要么权重≈0（未重采样），要么已被重采样淘汰
    in_obs = np.array([not grid.is_free_world(float(x), float(y), inflated=False)
                       for x, y in mcl.particles[:, :2]])
    assert mcl.weights[in_obs].sum() < 0.01


def test_mode_estimate_picks_heavy_cluster():
    grid, mcl = _mcl()
    mcl.initialize("global")
    rng = np.random.default_rng(3)
    n = mcl.N
    # 60% 粒子聚在真值附近，40% 聚在远处
    truth = Pose(12.0, 10.0, 0.0)
    k = int(0.6 * n)
    mcl.particles[:k, 0] = truth.x + rng.normal(0, 0.1, k)
    mcl.particles[:k, 1] = truth.y + rng.normal(0, 0.1, k)
    mcl.particles[:k, 2] = rng.normal(0, 0.05, k)
    mcl.particles[k:, 0] = 3.0 + rng.normal(0, 0.1, n - k)
    mcl.particles[k:, 1] = 3.0 + rng.normal(0, 0.1, n - k)
    mcl.particles[k:, 2] = rng.normal(0, 0.05, n - k)
    scan = cast_scan(grid, truth, rng=np.random.default_rng(2))
    est = mcl.step(0.0, 0.0, scan)
    assert math.hypot(est.pose.x - truth.x, est.pose.y - truth.y) < 1.0


def test_kidnap_trigger_fires_on_wrong_scans():
    grid, mcl = _mcl()
    mcl.initialize("tracking", Pose(2.125, 1.875, math.pi / 4), inject=True)
    far_scan = cast_scan(grid, Pose(20.0, 16.0, 0.0), rng=np.random.default_rng(4))
    for _ in range(20):
        mcl.step(0.0, 0.0, far_scan)
        if mcl.inject_count >= 1:
            break
    assert mcl.inject_count >= 1


def test_no_false_trigger_when_healthy():
    grid, mcl = _mcl()
    pose = Pose(2.125, 1.875, math.pi / 4)
    mcl.initialize("tracking", pose, inject=True)
    rng = np.random.default_rng(5)
    for _ in range(30):
        scan = cast_scan(grid, pose, rng=rng)
        mcl.step(0.0, 0.0, scan)
    assert mcl.inject_count == 0


def test_global_episode_converges():
    grid = build_warehouse_map()
    out = run_episode(grid, _path(grid), AppConfig(), seed=0, mode="global")
    pe = out["pos_err"]
    # 收敛：存在 2s（10 个更新）连续 < 0.25，且末端误差小
    conv = any(np.all(pe[i:i + 10] < 0.25) for i in range(len(pe) - 9))
    assert conv
    assert pe[-1] < 0.30


def test_kidnap_episode_recovers_with_inject():
    grid = build_warehouse_map()
    out = run_episode(grid, _path(grid), AppConfig(), seed=3,
                      kidnap_at_s=10.0, inject=True)
    assert out["kidnap_t"] is not None
    pe = out["pos_err"]
    i0 = int(out["kidnap_t"] / 0.2)
    rec = any(np.all(pe[i:i + 10] < 0.25) for i in range(i0, len(pe) - 9))
    assert rec
    assert pe[-1] < 0.30


def test_kidnap_episode_lost_without_inject():
    grid = build_warehouse_map()
    out = run_episode(grid, _path(grid), AppConfig(), seed=3,
                      kidnap_at_s=10.0, inject=False)
    assert out["pos_err"][-1] > 0.5
