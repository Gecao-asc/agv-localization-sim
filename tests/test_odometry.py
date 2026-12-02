"""D3 验收测试：带噪里程计 odometry.py（规划书 §3.3 / 每日清单 D3）。

口径锁死：
- 增量积分 = 先转再走：theta' = normalize(theta + d_rot)，再沿新朝向前进 d_trans。
- 零噪声（所有 sigma=0 且 scale_drift=0）时 noisy_delta 必须精确反算真值增量。
"""
import math

import numpy as np

from src.common.config import OdometryConfig
from src.common.types import Pose
from src.sensors.odometry import integrate_delta, noisy_delta

ZERO = OdometryConfig(sigma_trans_const=0.0, sigma_trans_prop=0.0,
                      sigma_rot_const=0.0, sigma_rot_prop=0.0, scale_drift=0.0)


def test_integrate_straight():
    p = integrate_delta(Pose(0.0, 0.0, 0.0), 1.0, 0.0)
    assert abs(p.x - 1.0) < 1e-9 and abs(p.y) < 1e-9 and abs(p.theta) < 1e-9


def test_integrate_rotate_then_translate():
    # 先转再走: 转 90° 后前进 1m 应到达 (0, 1); 若先走再转会到 (1, 0)
    p = integrate_delta(Pose(0.0, 0.0, 0.0), 1.0, math.pi / 2)
    assert abs(p.x) < 1e-9 and abs(p.y - 1.0) < 1e-9
    assert abs(p.theta - math.pi / 2) < 1e-9


def test_integrate_angle_wraps():
    p = integrate_delta(Pose(0.0, 0.0, 3.0), 0.0, 0.5)
    assert abs(p.theta - (3.5 - 2 * math.pi)) < 1e-9


def test_noisy_delta_zero_noise_translation():
    dt, dr = noisy_delta(Pose(1.0, 1.0, 0.0), Pose(1.1, 1.0, 0.0), ZERO, None)
    assert abs(dt - 0.1) < 1e-9 and abs(dr) < 1e-9


def test_noisy_delta_zero_noise_in_rotated_frame():
    # 朝北 (theta=pi/2) 向北走 0.1m, 在车体系里仍是前进 0.1m
    dt, dr = noisy_delta(Pose(0.0, 0.0, math.pi / 2), Pose(0.0, 0.1, math.pi / 2), ZERO, None)
    assert abs(dt - 0.1) < 1e-9 and abs(dr) < 1e-9


def test_noisy_delta_zero_noise_pure_rotation():
    dt, dr = noisy_delta(Pose(0.0, 0.0, 0.0), Pose(0.0, 0.0, 0.2), ZERO, None)
    assert abs(dt) < 1e-9 and abs(dr - 0.2) < 1e-9


def test_round_trip_pure_cases():
    for prev, cur in [
        (Pose(2.0, 3.0, 0.0), Pose(2.3, 3.0, 0.0)),
        (Pose(2.0, 3.0, 0.7), Pose(2.0, 3.0, 1.1)),
        (Pose(0.0, 0.0, math.pi / 2), Pose(0.0, 0.4, math.pi / 2)),
    ]:
        back = integrate_delta(prev, *noisy_delta(prev, cur, ZERO, None))
        assert abs(back.x - cur.x) < 1e-9 and abs(back.y - cur.y) < 1e-9
        assert abs(back.theta - cur.theta) < 1e-9


def test_scale_drift_exact():
    cfg = OdometryConfig(sigma_trans_const=0.0, sigma_trans_prop=0.0,
                         sigma_rot_const=0.0, sigma_rot_prop=0.0, scale_drift=0.02)
    dt, dr = noisy_delta(Pose(0.0, 0.0, 0.0), Pose(1.0, 0.0, 0.0), cfg, None)
    assert abs(dt - 1.02) < 1e-9 and abs(dr) < 1e-9


def test_noise_statistics():
    cfg = OdometryConfig()  # 默认: sigma_t = 0.02 + 0.05*0.1 = 0.025
    rng = np.random.default_rng(7)
    samples = [noisy_delta(Pose(0.0, 0.0, 0.0), Pose(0.1, 0.0, 0.0), cfg, rng)[0]
               for _ in range(4000)]
    samples = np.array(samples)
    assert abs(samples.mean() - 0.1) < 0.003
    assert abs(samples.std() - 0.025) < 0.005


def test_noise_reproducible():
    cfg = OdometryConfig()
    a = noisy_delta(Pose(0.0, 0.0, 0.0), Pose(0.1, 0.0, 0.05), cfg, np.random.default_rng(3))
    b = noisy_delta(Pose(0.0, 0.0, 0.0), Pose(0.1, 0.0, 0.05), cfg, np.random.default_rng(3))
    assert a == b
