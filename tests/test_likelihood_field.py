"""D4 验收测试：似然场 LikelihoodField（规划书 §6.3 / 每日清单 D4）。

口径：sigma_hit=0.20、p_rand=0.05、max_range=8.0（config mcl 段默认值）。
扫描用 D2 的 cast_scan 在真值位姿上生成（rng=None，确定性）。
beam_angles 按 Scan 的约定反推：angle_min + arange(72) * angle_increment。
"""
import math

import numpy as np

from src.common.types import Pose
from src.localization.likelihood_field import LikelihoodField
from src.maps.grid_map import GridMap
from src.maps.warehouse import build_warehouse_map
from src.sensors.lidar import cast_scan

SIGMA_HIT = 0.20
P_RAND = 0.05
MAX_RANGE = 8.0


def _single_obstacle_field():
    """20x20 空房间 + 中心一个障碍格 (10, 10)，分辨率 0.25 m。"""
    g = np.zeros((20, 20), dtype=np.int8)
    g[0, :] = 1
    g[-1, :] = 1
    g[:, 0] = 1
    g[:, -1] = 1
    g[10, 10] = 1
    return LikelihoodField(GridMap(g, resolution=0.25))


def _warehouse_scan():
    grid = build_warehouse_map()
    scan = cast_scan(grid, Pose(6.0, 10.0, 0.0), rng=None)
    angles = scan.angle_min + np.arange(72) * scan.angle_increment
    return LikelihoodField(grid), scan, angles


def test_dist_field_obstacle_zero_and_known_distance():
    f = _single_obstacle_field()
    assert f.dist_field_m[10, 10] == 0.0  # 障碍格本身
    # (10, 13) 离障碍格 3 格 -> 3 * 0.25 = 0.75 m
    assert abs(f.dist_field_m[10, 13] - 0.75) < 1e-9
    # 角落自由格 (1, 1) 离最近的墙 1 格 -> 0.25 m
    assert abs(f.dist_field_m[1, 1] - 0.25) < 1e-9


def test_dist_field_warehouse_hand_check():
    grid = build_warehouse_map()
    f = LikelihoodField(grid)
    row, col = grid.world_to_grid(6.0, 10.0)
    # 位姿所在格到最近货架格中心 3 格 = 0.75 m（货架面在 0.5 m 处，
    # 距离场量的是到障碍格中心的距离，比到面的距离多约半格）
    assert abs(f.dist_field_m[row, col] - 0.75) < 1e-9
    assert f.dist_field_m[50, 30] == 0.0  # 货架内部格


def test_log_weights_shape_and_determinism():
    f, scan, angles = _warehouse_scan()
    particles = np.array([[6.0, 10.0, 0.0]] * 5)
    w1 = f.log_weights(particles, scan.ranges, angles, MAX_RANGE, SIGMA_HIT, P_RAND)
    w2 = f.log_weights(particles, scan.ranges, angles, MAX_RANGE, SIGMA_HIT, P_RAND)
    assert w1.shape == (5,)
    assert np.all(np.isfinite(w1))
    assert np.allclose(w1, w2)
    assert np.allclose(w1, w1[0])  # 相同粒子 -> 相同权重


def test_true_particle_beats_offset_1m():
    f, scan, angles = _warehouse_scan()
    true = f.log_weights(np.array([[6.0, 10.0, 0.0]]),
                         scan.ranges, angles, MAX_RANGE, SIGMA_HIT, P_RAND)[0]
    off_x = f.log_weights(np.array([[7.0, 10.0, 0.0]]),
                          scan.ranges, angles, MAX_RANGE, SIGMA_HIT, P_RAND)[0]
    off_y = f.log_weights(np.array([[6.0, 11.0, 0.0]]),
                          scan.ranges, angles, MAX_RANGE, SIGMA_HIT, P_RAND)[0]
    assert true - off_x > 5, (true, off_x)
    assert true - off_y > 5, (true, off_y)


def test_true_particle_beats_rotated():
    f, scan, angles = _warehouse_scan()
    true = f.log_weights(np.array([[6.0, 10.0, 0.0]]),
                         scan.ranges, angles, MAX_RANGE, SIGMA_HIT, P_RAND)[0]
    rot180 = f.log_weights(np.array([[6.0, 10.0, math.pi]]),
                           scan.ranges, angles, MAX_RANGE, SIGMA_HIT, P_RAND)[0]
    rot30 = f.log_weights(np.array([[6.0, 10.0, math.radians(30)]]),
                          scan.ranges, angles, MAX_RANGE, SIGMA_HIT, P_RAND)[0]
    assert true - rot180 > 5, (true, rot180)
    assert true - rot30 > 5, (true, rot30)


def test_no_valid_beams_returns_zero():
    f, scan, angles = _warehouse_scan()
    w = f.log_weights(np.array([[6.0, 10.0, 0.0], [7.0, 10.0, 0.0]]),
                      np.full(72, MAX_RANGE), angles,
                      MAX_RANGE, SIGMA_HIT, P_RAND)
    assert np.allclose(w, 0.0)  # 无回波的束不提供信息


def test_subsampled_36_beams_still_discriminate():
    # D6 只用 36 束打分，打分能力不能丢
    f, scan, angles = _warehouse_scan()
    idx = np.linspace(0, 71, 36).astype(int)
    true = f.log_weights(np.array([[6.0, 10.0, 0.0]]),
                         scan.ranges[idx], angles[idx],
                         MAX_RANGE, SIGMA_HIT, P_RAND)[0]
    off = f.log_weights(np.array([[7.0, 10.0, 0.0]]),
                        scan.ranges[idx], angles[idx],
                        MAX_RANGE, SIGMA_HIT, P_RAND)[0]
    assert true - off > 5, (true, off)


def test_resolution_limit_one_cell_shift_matters():
    # 0.1 m 的偏移小于一格，几乎分不出来；0.25 m（一格）就显著了
    f, scan, angles = _warehouse_scan()
    true = f.log_weights(np.array([[6.0, 10.0, 0.0]]),
                         scan.ranges, angles, MAX_RANGE, SIGMA_HIT, P_RAND)[0]
    off_small = f.log_weights(np.array([[6.1, 10.0, 0.0]]),
                              scan.ranges, angles, MAX_RANGE, SIGMA_HIT, P_RAND)[0]
    off_cell = f.log_weights(np.array([[6.25, 10.0, 0.0]]),
                             scan.ranges, angles, MAX_RANGE, SIGMA_HIT, P_RAND)[0]
    assert true - off_small < 5, (true, off_small)
    assert true - off_cell > 5, (true, off_cell)


def test_single_particle_matches_batch():
    f, scan, angles = _warehouse_scan()
    batch = np.array([[6.0, 10.0, 0.0], [7.0, 10.0, 0.0], [6.0, 10.0, math.pi]])
    wb = f.log_weights(batch, scan.ranges, angles, MAX_RANGE, SIGMA_HIT, P_RAND)
    for i in range(3):
        wi = f.log_weights(batch[i:i + 1], scan.ranges, angles,
                           MAX_RANGE, SIGMA_HIT, P_RAND)[0]
        assert abs(wi - wb[i]) < 1e-9
