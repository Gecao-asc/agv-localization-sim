"""D2 验收测试：模拟激光雷达 cast_scan（规划书 §6.2 / 每日清单 D2）。

口径：无噪声（rng=None）时为确定性结果；步进半格 => 距离误差容差 0.2 m。
束序：angle_min=-pi，72 束；b=0 朝后(-x 当 theta=0)，b=18 朝右，b=36 朝前，b=54 朝左。
"""
import math
import numpy as np

from src.common.types import Pose
from src.maps.grid_map import GridMap
from src.maps.warehouse import build_warehouse_map
from src.sensors.lidar import cast_scan

TOL = 0.2

def _empty_room():
    g = np.zeros((20, 20), dtype=np.int8)
    g[0, :] = 1; g[-1, :] = 1; g[:, 0] = 1; g[:, -1] = 1
    return GridMap(g, resolution=0.25)

def test_scan_shape_and_metadata():
    s = cast_scan(_empty_room(), Pose(2.5, 2.5, 0.0), rng=None)
    assert s.ranges.shape == (72,)
    assert abs(s.angle_increment - 2 * math.pi / 72) < 1e-9
    assert s.max_range == 8.0

def test_empty_room_four_directions():
    s = cast_scan(_empty_room(), Pose(2.5, 2.5, 0.0), rng=None)
    for b in (0, 18, 36, 54):
        assert abs(s.ranges[b] - 2.25) <= TOL, (b, s.ranges[b])

def test_obstacle_in_front():
    g = np.zeros((20, 20), dtype=np.int8)
    g[0, :] = 1; g[-1, :] = 1; g[:, 0] = 1; g[:, -1] = 1
    g[10, 14] = 1
    s = cast_scan(GridMap(g, resolution=0.25), Pose(2.5, 2.5, 0.0), rng=None)
    assert abs(s.ranges[36] - 1.0) <= TOL, s.ranges[36]
    assert abs(s.ranges[54] - 2.25) <= TOL

def test_max_range_when_no_hit():
    g = GridMap(np.zeros((80, 100), dtype=np.int8), resolution=0.25)
    s = cast_scan(g, Pose(12.5, 10.0, 0.0), rng=None)
    assert s.ranges[36] == 8.0

def test_rotated_pose_forward_is_north():
    s = cast_scan(_empty_room(), Pose(2.5, 2.5, math.pi / 2), rng=None)
    assert abs(s.ranges[36] - 2.25) <= TOL

def test_warehouse_reference_pose():
    grid = build_warehouse_map()
    s = cast_scan(grid, Pose(6.0, 10.0, 0.0), rng=None)
    assert abs(s.ranges[0] - 5.75) <= TOL, s.ranges[0]    # 向西到墙
    assert abs(s.ranges[54] - 0.5) <= TOL, s.ranges[54]   # 向北贴货架
    assert abs(s.ranges[18] - 1.5) <= TOL, s.ranges[18]   # 向南到货架
    assert s.ranges[36] == 8.0                            # 向东走廊超量程

def test_noise_bounds_and_reproducible():
    grid = build_warehouse_map()
    r1 = cast_scan(grid, Pose(6.0, 10.0, 0.0), rng=np.random.default_rng(42))
    r2 = cast_scan(grid, Pose(6.0, 10.0, 0.0), rng=np.random.default_rng(42))
    assert np.allclose(r1.ranges, r2.ranges)
    assert r1.ranges.min() >= 0.1 and r1.ranges.max() <= 8.0
    clean = cast_scan(grid, Pose(6.0, 10.0, 0.0), rng=None)
    hit = clean.ranges < 8.0
    assert np.all(np.abs(r1.ranges[hit] - clean.ranges[hit]) < 0.15)
