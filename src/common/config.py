"""配置加载（规划书 §9）：把 config/default.yaml 读成 dataclass。

用法：
    from src.common.config import load_config
    cfg = load_config()
    cfg.mcl.n_particles   # 500
    cfg.lidar.n_beams     # 72
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class MapConfig:
    width_m: float = 25.0
    height_m: float = 20.0
    resolution: float = 0.25
    inflation_radius_m: float = 0.40


@dataclass
class RobotConfig:
    radius_m: float = 0.30
    v_max: float = 1.0
    omega_max: float = 1.5
    a_max: float = 0.8
    alpha_max: float = 2.0
    dt: float = 0.1


@dataclass
class PlannerConfig:
    name: str = "astar"  # 项目二只用参考路径生成；把你在项目一写好的 jps.py 拷来后可改 jps


@dataclass
class SmootherConfig:
    resample_interval_m: float = 0.1
    enable: bool = True


@dataclass
class PurePursuitConfig:
    k: float = 0.8
    ld_min: float = 0.4
    ld_max: float = 1.2


@dataclass
class LidarConfig:
    n_beams: int = 72
    max_range_m: float = 8.0
    sigma_true_m: float = 0.03  # 仿真真值噪声（生成扫描时加）
    update_every_steps: int = 2  # 每 2 个控制周期更新一次 = 5 Hz
    score_beams: int = 18  # 打分抽样束数


@dataclass
class OdometryConfig:
    sigma_trans_const: float = 0.02
    sigma_trans_prop: float = 0.05
    sigma_rot_const: float = 0.01
    sigma_rot_prop: float = 0.05
    scale_drift: float = 0.0  # 尺度漂移，如 0.02 = 里程计系统性多报 2%


@dataclass
class MCLConfig:
    n_particles: int = 500
    sigma_hit_m: float = 0.20  # 似然场核宽（观测模型参数，与真值噪声是两回事）
    p_rand: float = 0.05
    ess_ratio: float = 0.5  # ESS < ess_ratio * N 时重采样
    init_sigma_xy_m: float = 0.30
    init_sigma_theta_rad: float = 0.20
    model_scale: float = 1.2  # 运动模型噪声 = 真值噪声 * model_scale
    kidnap_inject_ratio: float = 0.05


@dataclass
class SimConfig:
    max_time_s: float = 120.0
    seed: int = 42


@dataclass
class AppConfig:
    map: MapConfig = field(default_factory=MapConfig)
    robot: RobotConfig = field(default_factory=RobotConfig)
    planner: PlannerConfig = field(default_factory=PlannerConfig)
    smoother: SmootherConfig = field(default_factory=SmootherConfig)
    pure_pursuit: PurePursuitConfig = field(default_factory=PurePursuitConfig)
    lidar: LidarConfig = field(default_factory=LidarConfig)
    odometry: OdometryConfig = field(default_factory=OdometryConfig)
    mcl: MCLConfig = field(default_factory=MCLConfig)
    sim: SimConfig = field(default_factory=SimConfig)


def load_config(path: str | Path | None = None) -> AppConfig:
    """读 YAML 配置。path 为空时按"项目根目录/config/default.yaml"查找。"""
    if path is None:
        path = Path(__file__).resolve().parents[2] / "config" / "default.yaml"
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return AppConfig(
        map=MapConfig(**data.get("map", {})),
        robot=RobotConfig(**data.get("robot", {})),
        planner=PlannerConfig(**data.get("planner", {})),
        smoother=SmootherConfig(**data.get("smoother", {})),
        pure_pursuit=PurePursuitConfig(**data.get("pure_pursuit", {})),
        lidar=LidarConfig(**data.get("lidar", {})),
        odometry=OdometryConfig(**data.get("odometry", {})),
        mcl=MCLConfig(**data.get("mcl", {})),
        sim=SimConfig(**data.get("sim", {})),
    )
