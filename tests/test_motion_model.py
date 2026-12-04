"""D5 验收测试：运动模型 motion_model.py（规划书 §6.4 / 每日清单 D5）。

口径锁死：
- 噪声：s_t = (sigma_trans_const + sigma_trans_prop*|d_trans|) * model_scale，
  s_r 同理；一次采 N 份，不要逐粒子循环。
- 积分 = 先转再走，与 D3 的 integrate_delta 同口径；零噪声时两者逐元素相等。
- 不修改入参 particles；输出 (N,3) 新数组；角度归一化到 (-pi, pi]。
"""
import math

import numpy as np

from src.common.config import OdometryConfig
from src.common.types import Pose
from src.localization.motion_model import sample_motion
from src.sensors.odometry import integrate_delta

ZERO = OdometryConfig(sigma_trans_const=0.0, sigma_trans_prop=0.0,
                      sigma_rot_const=0.0, sigma_rot_prop=0.0, scale_drift=0.0)
DEFAULT = OdometryConfig()  # 默认：sigma_t = 0.02 + 0.05*|d_trans|


def test_zero_noise_matches_integrate_delta():
    # 核心对拍：噪声置 0 时，sample_motion 必须等于逐个 integrate_delta
    particles = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 2.0, 0.7],
        [2.0, -1.0, -2.5],
        [0.5, 0.5, 3.0],   # 近 ±pi 边界
        [-3.0, 4.0, math.pi / 2],
    ])
    out = sample_motion(particles, 0.3, -0.4, ZERO, 1.2, np.random.default_rng(0))
    assert out.shape == (5, 3)
    for i, p in enumerate(particles):
        expect = integrate_delta(Pose(*p), 0.3, -0.4)
        assert abs(out[i, 0] - expect.x) < 1e-9
        assert abs(out[i, 1] - expect.y) < 1e-9
        assert abs(out[i, 2] - expect.theta) < 1e-9


def test_zero_noise_hand_values():
    # 手算：先转 90° 再走 1 m 应到 (0, 1)；不转走 0.5 m 应到 (1.5, 2)
    particles = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 0.0]])
    out = sample_motion(particles, 1.0, math.pi / 2, ZERO, 1.0, np.random.default_rng(0))
    assert abs(out[0, 0]) < 1e-9 and abs(out[0, 1] - 1.0) < 1e-9
    assert abs(out[0, 2] - math.pi / 2) < 1e-9
    out2 = sample_motion(np.array([[1.0, 2.0, 0.0]]), 0.5, 0.0,
                         ZERO, 1.0, np.random.default_rng(0))
    assert abs(out2[0, 0] - 1.5) < 1e-9 and abs(out2[0, 1] - 2.0) < 1e-9
    assert abs(out2[0, 2]) < 1e-9


def test_angle_wraps():
    particles = np.array([[0.0, 0.0, 3.0], [0.0, 0.0, -3.0], [0.0, 0.0, 3.1]])
    out = sample_motion(particles, 0.0, 0.5, ZERO, 1.0, np.random.default_rng(0))
    assert abs(out[0, 2] - (3.5 - 2 * math.pi)) < 1e-9
    out2 = sample_motion(np.array([[0.0, 0.0, -3.0]]), 0.0, -0.5,
                         ZERO, 1.0, np.random.default_rng(0))
    assert abs(out2[0, 2] - (-3.5 + 2 * math.pi)) < 1e-9
    out3 = sample_motion(np.array([[0.0, 0.0, 3.1]]), 0.0, 0.2,
                         ZERO, 1.0, np.random.default_rng(0))
    assert abs(out3[0, 2] - (3.3 - 2 * math.pi)) < 1e-9


def test_does_not_modify_input():
    particles = np.array([[1.0, 2.0, 0.5], [0.0, 0.0, -1.0]])
    before = particles.copy()
    sample_motion(particles, 0.4, 0.2, DEFAULT, 1.2, np.random.default_rng(5))
    assert np.array_equal(particles, before)


def test_output_shape_and_single_particle():
    out = sample_motion(np.zeros((7, 3)), 0.2, 0.1, DEFAULT, 1.0,
                        np.random.default_rng(1))
    assert out.shape == (7, 3)
    assert np.issubdtype(out.dtype, np.floating)
    out1 = sample_motion(np.array([[1.0, 1.0, 0.0]]), 0.2, 0.1, DEFAULT, 1.0,
                         np.random.default_rng(1))
    assert out1.shape == (1, 3)


def test_noise_statistics():
    # d_trans=1.0, d_rot=0, model_scale=1.0：s_t=0.02+0.05*1=0.07，s_r=0.01
    n = 5000
    particles = np.zeros((n, 3))
    out = sample_motion(particles, 1.0, 0.0, DEFAULT, 1.0,
                        np.random.default_rng(11))
    dx = out[:, 0] - particles[:, 0]
    assert abs(dx.mean() - 1.0) < 0.006
    assert abs(dx.std() - 0.07) < 0.005
    assert abs(out[:, 1].mean()) < 0.005
    assert abs(out[:, 2].mean()) < 0.002
    assert abs(out[:, 2].std() - 0.01) < 0.001


def test_model_scale_scales_noise():
    # 同一种子：model_scale=2 时角度噪声的偏离应恰好是 scale=1 时的 2 倍
    particles = np.zeros((200, 3))
    out1 = sample_motion(particles, 0.4, 0.3, DEFAULT, 1.0,
                         np.random.default_rng(3))
    out2 = sample_motion(particles, 0.4, 0.3, DEFAULT, 2.0,
                         np.random.default_rng(3))
    assert np.allclose(out2[:, 2] - 0.3, 2.0 * (out1[:, 2] - 0.3), atol=1e-12)


def test_reproducible_same_seed():
    particles = np.array([[1.0, 2.0, 0.5]] * 10)
    a = sample_motion(particles, 0.3, 0.2, DEFAULT, 1.2, np.random.default_rng(3))
    b = sample_motion(particles, 0.3, 0.2, DEFAULT, 1.2, np.random.default_rng(3))
    c = sample_motion(particles, 0.3, 0.2, DEFAULT, 1.2, np.random.default_rng(4))
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_zero_motion_zero_noise_is_identity():
    particles = np.array([[1.0, 2.0, 0.5], [-1.0, 0.0, -2.9]])
    out = sample_motion(particles, 0.0, 0.0, ZERO, 1.0, np.random.default_rng(0))
    assert np.allclose(out, particles, atol=1e-12)
