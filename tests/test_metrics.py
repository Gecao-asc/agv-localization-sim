"""D8 验收测试：src/metrics.py 的 pose_errors 与 convergence_time（规划书 §7）。

把本文件存到 tests/test_metrics.py 后运行：
    python -m pytest tests/test_metrics.py -v
全部通过再去跑实验一脚本。
"""
import math

import numpy as np

from src.metrics import convergence_time, pose_errors


# ---------- pose_errors ----------

def test_pose_errors_basic():
    est = np.array([[0.0, 0.0, 0.0], [3.0, 4.0, 0.5]])
    true = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    pos, ang = pose_errors(est, true)
    assert np.allclose(pos, [0.0, 5.0])
    assert np.allclose(ang, [0.0, 0.5])


def test_pose_errors_angle_wraps():
    # 3.13 与 -3.13 只差约 0.023 rad（绕过 ±π），不是 6.26 rad
    est = np.array([[0.0, 0.0, 3.13]])
    true = np.array([[0.0, 0.0, -3.13]])
    _, ang = pose_errors(est, true)
    assert ang[0] < 0.03


def test_pose_errors_shapes():
    est = np.zeros((7, 3))
    true = np.zeros((7, 3))
    pos, ang = pose_errors(est, true)
    assert pos.shape == (7,) and ang.shape == (7,)


# ---------- convergence_time ----------
# 口径：pos_err 是 MCL 更新时刻的序列，相邻样本间隔 dt=0.2 s（5 Hz）。
# "首次 < 0.20 且连续保持 2 s" = 找到第一个 i，使 pos_err[i:i+10] 全部 < 0.20，
# 返回 i*dt。找不到返回 nan。

def test_convergence_simple():
    err = np.array([1.0, 0.5, 0.3] + [0.1] * 12)
    assert convergence_time(err, dt=0.2) == 3 * 0.2


def test_convergence_dip_then_exceed_not_counted():
    # 先短暂低于阈值 5 个样本又冲回去，不算收敛；后面持续低于才算
    err = np.array([0.5] + [0.1] * 5 + [0.4] + [0.1] * 12)
    assert convergence_time(err, dt=0.2) == 7 * 0.2


def test_convergence_never():
    err = np.full(30, 0.5)
    assert math.isnan(convergence_time(err, dt=0.2))


def test_convergence_window_incomplete_at_end():
    # 末尾只低于阈值 5 个样本，凑不满 2 s 窗口，不算收敛
    err = np.array([0.5] * 20 + [0.1] * 5)
    assert math.isnan(convergence_time(err, dt=0.2))


def test_convergence_threshold_is_strict():
    # 恰好等于 0.20 不算 "< 0.20"
    err = np.array([0.20] * 15)
    assert math.isnan(convergence_time(err, dt=0.2))


def test_convergence_hold_scales_with_dt():
    # dt=0.1 时保持 2 s 需要 20 个样本
    err = np.array([0.5] + [0.1] * 19)
    assert math.isnan(convergence_time(err, dt=0.1))
    err2 = np.array([0.5] + [0.1] * 20)
    assert convergence_time(err2, dt=0.1) == 0.1
