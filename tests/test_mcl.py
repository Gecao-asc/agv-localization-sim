"""D6 验收测试：MCL 主类 MCLocalizer（规划书 §6.5 / 每日清单 D6）。

口径：config 默认值（mcl: N=500 改小到 200 跑测试、sigma_hit=0.20、
p_rand=0.05、ess_ratio=0.5、model_scale=1.2；lidar: 72 束、打分抽样 36 束）。
扫描用 D2 的 cast_scan 在真值位姿上生成（rng=None，确定性）。
"""
import math

import numpy as np
import pytest

from src.common.config import AppConfig
from src.common.types import Pose
from src.localization.mcl import MCLocalizer
from src.maps.warehouse import build_warehouse_map
from src.sensors.lidar import cast_scan


def _cfg(n_particles=200, ess_ratio=0.5, init_sigma_theta=0.20):
    cfg = AppConfig()
    cfg.mcl.n_particles = n_particles
    cfg.mcl.ess_ratio = ess_ratio
    cfg.mcl.init_sigma_theta_rad = init_sigma_theta
    return cfg


def _scan_at(grid, pose):
    return cast_scan(grid, pose, rng=None)


def _angle_diff(a, b):
    return abs((a - b + math.pi) % (2 * math.pi) - math.pi)


def test_initialize_tracking_shape_and_uniform_weights():
    grid = build_warehouse_map()
    mcl = MCLocalizer(grid, _cfg(), np.random.default_rng(0))
    mcl.initialize("tracking", Pose(6.0, 10.0, 0.5))
    assert mcl.particles.shape == (200, 3)
    assert mcl.weights.shape == (200,)
    assert abs(mcl.weights.sum() - 1.0) < 1e-12
    assert np.allclose(mcl.weights, 1.0 / 200)
    assert abs(mcl.particles[:, 0].mean() - 6.0) < 0.15
    assert abs(mcl.particles[:, 1].mean() - 10.0) < 0.15
    assert _angle_diff(float(np.arctan2(
        np.sin(mcl.particles[:, 2]).mean(),
        np.cos(mcl.particles[:, 2]).mean())), 0.5) < 0.1


def test_initialize_tracking_requires_pose():
    grid = build_warehouse_map()
    mcl = MCLocalizer(grid, _cfg(), np.random.default_rng(0))
    with pytest.raises(ValueError):
        mcl.initialize("tracking")


def test_step_before_initialize_raises():
    grid = build_warehouse_map()
    mcl = MCLocalizer(grid, _cfg(), np.random.default_rng(0))
    with pytest.raises(RuntimeError):
        mcl.step(0.0, 0.0, _scan_at(grid, Pose(6.0, 10.0, 0.0)))


def test_step_returns_estimate_and_normalized_weights():
    grid = build_warehouse_map()
    mcl = MCLocalizer(grid, _cfg(), np.random.default_rng(0))
    mcl.initialize("tracking", Pose(6.0, 10.0, 0.0))
    est = mcl.step(0.0, 0.0, _scan_at(grid, Pose(6.0, 10.0, 0.0)))
    assert abs(est.pose.x - 6.0) < 0.5
    assert abs(est.pose.y - 10.0) < 0.5
    assert _angle_diff(est.pose.theta, 0.0) < 0.3
    assert est.cov_xy >= 0.0
    assert 0.0 < est.ess <= 200.0
    assert est.update_time_ms >= 0.0
    assert abs(mcl.weights.sum() - 1.0) < 1e-12


def test_circular_mean_at_pi_not_zero():
    # 粒子在 π 与 -π 两侧：圆均值必须 ≈ π，算术平均会错成 ≈ 0（每日清单 D6 第 2 步）
    grid = build_warehouse_map()
    mcl = MCLocalizer(grid, _cfg(init_sigma_theta=0.05),
                      np.random.default_rng(0))
    mcl.initialize("tracking", Pose(6.0, 10.0, math.pi))
    est = mcl.step(0.0, 0.0, _scan_at(grid, Pose(6.0, 10.0, math.pi)))
    assert abs(abs(est.pose.theta) - math.pi) < 0.3, est.pose.theta


def test_tracking_stays_near_truth_over_short_run():
    # 真值沿中通道向东走 10 步（每步 0.1 m），每步给精确增量 + 真值位姿扫描
    grid = build_warehouse_map()
    mcl = MCLocalizer(grid, _cfg(), np.random.default_rng(0))
    truth = Pose(6.0, 10.0, 0.0)
    mcl.initialize("tracking", truth)
    est = None
    for _ in range(10):
        truth = Pose(truth.x + 0.1, 10.0, 0.0)
        est = mcl.step(0.1, 0.0, _scan_at(grid, truth))
    assert math.hypot(est.pose.x - truth.x, est.pose.y - truth.y) < 0.5
    assert _angle_diff(est.pose.theta, 0.0) < 0.2


def test_ess_ratio_one_forces_resample_uniform_weights():
    grid = build_warehouse_map()
    mcl = MCLocalizer(grid, _cfg(ess_ratio=1.0), np.random.default_rng(0))
    mcl.initialize("tracking", Pose(6.0, 10.0, 0.0))
    mcl.step(0.0, 0.0, _scan_at(grid, Pose(6.0, 10.0, 0.0)))
    assert np.allclose(mcl.weights, 1.0 / 200)  # 触发重采样后权重重置为均匀


def test_ess_ratio_zero_never_resamples():
    grid = build_warehouse_map()
    mcl = MCLocalizer(grid, _cfg(ess_ratio=0.0), np.random.default_rng(0))
    mcl.initialize("tracking", Pose(6.0, 10.0, 0.0))
    mcl.step(0.0, 0.0, _scan_at(grid, Pose(6.0, 10.0, 0.0)))
    assert mcl.weights.max() - mcl.weights.min() > 1e-9  # 未重采样，权重保持加权结果


def test_step_same_seed_same_estimate():
    grid = build_warehouse_map()
    scan = _scan_at(grid, Pose(6.0, 10.0, 0.0))
    ests = []
    for _ in range(2):
        mcl = MCLocalizer(grid, _cfg(), np.random.default_rng(123))
        mcl.initialize("tracking", Pose(6.0, 10.0, 0.0))
        ests.append(mcl.step(0.1, 0.05, scan))
    assert ests[0].pose.x == ests[1].pose.x
    assert ests[0].pose.y == ests[1].pose.y
    assert ests[0].pose.theta == ests[1].pose.theta
    assert ests[0].ess == ests[1].ess
