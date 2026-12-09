from __future__ import annotations

import math

import numpy as np

from src.common.types import Pose
from src.control.kinematics import update_pose
from src.control.pure_pursuit import pure_pursuit_control
from src.localization.mcl import MCLocalizer
from src.sensors.lidar import cast_scan
from src.sensors.odometry import integrate_delta, noisy_delta

def run_episode(grid, path, cfg, seed = None, mode = "tracking", control_source = "truth", 
                kidnap_at_s=None, kidnap_offset=(3.0, 0.0, math.pi/2), inject=False) -> dict:
    rng = np.random.default_rng(cfg.sim.seed if seed is None else seed)
    dt = cfg.robot.dt
    max_steps = int(cfg.sim.max_time_s / dt)
    goal = path[-1]
    theta0 = math.atan2(path[1][1] - path[0][1], path[1][0] - path[0][0])
    truth = Pose(path[0][0], path[0][1], theta0)
    odom_pose = Pose(truth.x, truth.y, truth.theta)
    mcl = MCLocalizer(grid, cfg, rng)
    mcl.initialize(mode, truth, inject=True if (inject or mode == "global") else None)
    est_pose = Pose(truth.x, truth.y, truth.theta)
    true_traj, odom_traj = [], []
    est_traj, est_true, esss, times = [], [], [], []
    acc_t = acc_r = 0.0
    arrived = False
    v_cur = 0.0
    kidnapped = False
    kidnap_t = None
    snapshots = {}

    for k in range(max_steps):
        if kidnap_at_s is not None and not kidnapped and (k + 1) * dt >= kidnap_at_s:
            dx, dy, dth = kidnap_offset
            for ox, oy in [(dx, dy), (-dx, dy), (dx, -dy), (-dx, -dy), (0.0, 3.0), (0.0, -3.0)]:
                nx, ny = truth.x + ox, truth.y + oy
                if grid.is_free_world(nx, ny, inflated=False):
                    truth = Pose(nx, ny, (truth.theta + dth + math.pi) % (2 * math.pi) - math.pi)
                    break
            kidnapped = True
            kidnap_t = (k + 1) * dt
        ctrl_pose = truth if control_source == "truth" else (odom_pose if control_source == "odom" else est_pose) 
        v, omega = pure_pursuit_control(
            ctrl_pose, path, v_cur,
            v_max=cfg.robot.v_max, omega_max=cfg.robot.omega_max,
            k=cfg.pure_pursuit.k,
            ld_min=cfg.pure_pursuit.ld_min, ld_max=cfg.pure_pursuit.ld_max)
        v_cur = v 
        prev = truth
        truth = update_pose(truth, v, omega, dt) 
        d_trans, d_rot = noisy_delta(prev, truth, cfg.odometry, rng)
        odom_pose = integrate_delta(odom_pose, d_trans, d_rot) 
        acc_t += d_trans; acc_r += d_rot 
        true_traj.append((truth.x, truth.y, truth.theta))
        odom_traj.append((odom_pose.x, odom_pose.y, odom_pose.theta))
        if (k + 1) % cfg.lidar.update_every_steps == 0: 
            scan = cast_scan(grid, truth,
                                n_beams=cfg.lidar.n_beams,
                                max_range=cfg.lidar.max_range_m,
                                sigma_true=cfg.lidar.sigma_true_m,
                                rng=rng) 
            est = mcl.step(acc_t, acc_r, scan)
            acc_t = acc_r = 0.0 
            est_pose = est.pose
            est_traj.append((est.pose.x, est.pose.y, est.pose.theta))  # 估计位姿
            if len(est_traj) in (1, 26, 130):
                snapshots[f"step{len(est_traj)}"] = mcl.particles.copy()
            est_true.append((truth.x, truth.y, truth.theta))          # 同一时刻的真值
            esss.append(est.ess)                                      # 这步的 ESS
            times.append(est.update_time_ms) 
        if math.hypot(truth.x - goal[0], truth.y - goal[1]) < 0.30:
            arrived = True
            break 
        
    est_arr = np.array(est_traj)
    true_arr = np.array(est_true)
    pos_err = np.hypot(est_arr[:, 0] - true_arr[:, 0],
                    est_arr[:, 1] - true_arr[:, 1])
    ang_err = np.abs((est_arr[:, 2] - true_arr[:, 2] + np.pi) % (2 * np.pi) - np.pi)
    return {
        "true": np.array(true_traj),
        "odom": np.array(odom_traj),
        "est": est_arr,
        "est_true": true_arr,
        "pos_err": pos_err,
        "ang_err": ang_err,
        "ess": np.array(esss),
        "update_ms": np.array(times),
        "arrived": arrived,
        "steps": len(true_traj),
        "kidnap_t": kidnap_t, 
        "inject_count": mcl.inject_count,
        "snapshots": snapshots 
    }
