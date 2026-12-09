"""实验二：噪声鲁棒性 vs 航位推算（规划书 §7 实验二，D9）。

变量：里程计噪声倍率 {0.5, 1, 2, 4} × seeds 20，N=500 固定，其余用 D7 定版参数；
另加一组：倍率 1 + scale_drift=0.02（+2% 尺度漂移）× seeds 20。
每跑同时记录 MCL 与航位推算（odom）两条误差序列的稳态 RMSE 与末端误差。
产出：results/exp2_noise_robustness.csv（每完成一组就重写一次，中途停了不丢数据）
     + results/exp2_typical_seed0.npz（典型种子 seed=0、倍率 1 与 4 的误差–时间序列，出图用）。

运行（项目根目录）：
    python experiments/exp2_noise_robustness.py --quick   # 冒烟：倍率 {1,4}+漂移组 × 3 种子
    python experiments/exp2_noise_robustness.py           # 正式：5 组 × 20 种子 = 100 跑

噪声联动（规划书 §9，写死成函数、禁止两处手改）：
motion_model 的噪声 = OdometryConfig 四个 sigma × model_scale（D5 已验）。
所以倍率只改 cfg.odometry 的四个 sigma 一处：生成端（noisy_delta）与模型端
（sample_motion）同时按倍率放大，两者之比恒为 model_scale=1.2，联动自动成立。
激光真值噪声 sigma_true_m 不动——本实验扫的是里程计噪声。

口径说明：MCL 误差用 simulator 返回的 pos_err / ang_err（与 exp1 同口径）；
odom 误差用 pose_errors(out["odom"], out["true"]) 现算。odom/true/est 三个键
已在 D7 的 test_simulator 里真机验过（test_odom_baseline_drifts_more_than_mcl），
pose_errors 已在 D8 的 test_metrics 里验过。单跑抛异常时记一行空指标继续。
稳态 RMSE 取后半程（与 exp1 一致）；末端误差取序列最后一个样本。
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from src.common.config import AppConfig, OdometryConfig
from src.common.types import Pose
from src.maps.warehouse import build_warehouse_map, START, GOAL
from src.metrics import pose_errors
from src.planner.astar import AStarPlanner
from src.sim.simulator import run_episode

LOCKED = {"sigma_hit_m": 0.1, "model_scale": 1.2, "score_beams": 18}
FIELDS = ["group", "noise_mult", "scale_drift", "seed",
          "mcl_rmse_m", "mcl_final_m", "mcl_ang_rmse_rad",
          "odom_rmse_m", "odom_final_m", "odom_ang_rmse_rad",
          "arrived", "steps"]


def check_locked(base: AppConfig, allow_unlocked: bool) -> None:
    got = {"sigma_hit_m": base.mcl.sigma_hit_m,
           "model_scale": base.mcl.model_scale,
           "score_beams": base.lidar.score_beams}
    print("config defaults:", got)
    if got != LOCKED and not allow_unlocked:
        sys.exit(f"默认值不是 D7 定版 {LOCKED}，先改 src/config.py 再跑；"
                 "确要继续加 --allow-unlocked。")
    if base.odometry.scale_drift != 0.0:
        sys.exit(f"基准 scale_drift 应为 0.0，现为 {base.odometry.scale_drift}；"
                 "漂移只由本脚本的漂移组显式开启，先把 config 改回 0。")


def scaled_odometry(base_odom: OdometryConfig, mult: float,
                    drift: float = 0.0) -> OdometryConfig:
    """联动函数：四个 sigma 同乘 mult，模型端经 model_scale 自动跟随。"""
    return dataclasses.replace(
        base_odom,
        sigma_trans_const=base_odom.sigma_trans_const * mult,
        sigma_trans_prop=base_odom.sigma_trans_prop * mult,
        sigma_rot_const=base_odom.sigma_rot_const * mult,
        sigma_rot_prop=base_odom.sigma_rot_prop * mult,
        scale_drift=drift,
    )


def write_csv(rows: list[dict], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def steady_rmse(err: np.ndarray) -> float:
    half = len(err) // 2
    return float(np.sqrt((err[half:] ** 2).mean()))


def run_one(grid, path, base: AppConfig, group: str, mult: float,
            drift: float, seed: int) -> tuple[dict, dict | None]:
    """单跑一 (group, seed)：返回 (指标行, 典型种子序列或 None)，失败记空行不抛。"""
    row = {k: "" for k in FIELDS}
    row.update({"group": group, "noise_mult": mult,
                "scale_drift": drift, "seed": seed})
    series = None
    try:
        # N=500 写死（与 exp1 的 N=500 行同配置，跨实验逐行对照才成立；
        # 不依赖 config 默认值恰好是 500）
        cfg = dataclasses.replace(
            base,
            mcl=dataclasses.replace(base.mcl, n_particles=500),
            odometry=scaled_odometry(base.odometry, mult, drift))
        out = run_episode(grid, path, cfg, seed=seed)
        mcl_pos = np.asarray(out["pos_err"], dtype=float)
        mcl_ang = np.asarray(out["ang_err"], dtype=float)
        if len(mcl_pos) == 0:
            raise RuntimeError("run_episode 返回的 pos_err 为空")
        odom_pos, odom_ang = pose_errors(
            np.asarray(out["odom"], dtype=float),
            np.asarray(out["true"], dtype=float))
        if len(odom_pos) != len(mcl_pos):
            # 记录率不同也不崩：指标照算，出图时 plot_exp2 按长度比缩放 odom 时间轴
            print(f"  note: odom series len {len(odom_pos)} != MCL len "
                  f"{len(mcl_pos)}（出图自动缩放时间轴）")
        row.update({
            "mcl_rmse_m": round(steady_rmse(mcl_pos), 4),
            "mcl_final_m": round(float(mcl_pos[-1]), 4),
            "mcl_ang_rmse_rad": round(steady_rmse(mcl_ang), 4),
            "odom_rmse_m": round(steady_rmse(odom_pos), 4),
            "odom_final_m": round(float(odom_pos[-1]), 4),
            "odom_ang_rmse_rad": round(steady_rmse(odom_ang), 4),
            "arrived": bool(out["arrived"]),
            "steps": int(out.get("steps", len(mcl_pos))),
        })
        if seed == 0 and group in ("mult1", "mult4"):
            series = {"mcl_pos": mcl_pos, "odom_pos": odom_pos}
    except Exception:
        print(f"{group} seed={seed:>2}: FAILED（记空行继续）")
        traceback.print_exc(limit=3)
    return row, series


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="冒烟模式：倍率 {1,4} + 漂移组 × 3 种子")
    ap.add_argument("--seeds", type=int, default=20, help="种子数（seeds = range(n)）")
    ap.add_argument("--out", default="results/exp2_noise_robustness.csv")
    ap.add_argument("--allow-unlocked", action="store_true")
    args = ap.parse_args()

    groups = [("mult0.5", 0.5, 0.0), ("mult1", 1.0, 0.0),
              ("mult2", 2.0, 0.0), ("mult4", 4.0, 0.0),
              ("drift", 1.0, 0.02)]
    if args.quick:
        groups = [g for g in groups if g[0] in ("mult1", "mult4", "drift")]
    seeds = list(range(3 if args.quick else args.seeds))

    base = AppConfig()
    check_locked(base, args.allow_unlocked)
    print("联动核对（生成端 sigma → 模型端 sigma = 生成端 × model_scale）：")
    for name, mult, drift in groups:
        o = scaled_odometry(base.odometry, mult, drift)
        print(f"  {name:>7}: trans_const={o.sigma_trans_const:.3f} "
              f"trans_prop={o.sigma_trans_prop:.3f} "
              f"rot_const={o.sigma_rot_const:.3f} rot_prop={o.sigma_rot_prop:.3f} "
              f"drift={o.scale_drift}")

    grid = build_warehouse_map()
    plan = AStarPlanner().plan(grid, Pose(*START, 0.0), Pose(*GOAL, 0.0))
    assert plan.success, plan.failure_reason

    rows: list[dict] = []
    typical: dict[str, np.ndarray] = {}
    t0 = time.perf_counter()
    for name, mult, drift in groups:
        for seed in seeds:
            row, series = run_one(grid, plan.path, base, name, mult, drift, seed)
            rows.append(row)
            if series is not None:
                typical[f"{name}_mcl"] = series["mcl_pos"]
                typical[f"{name}_odom"] = series["odom_pos"]
            if row["mcl_rmse_m"] != "":
                print(f"{name:>7} seed={seed:>2}: MCL RMSE={row['mcl_rmse_m']:.3f} m "
                      f"(final {row['mcl_final_m']:.3f}), "
                      f"odom RMSE={row['odom_rmse_m']:.3f} m "
                      f"(final {row['odom_final_m']:.3f}) "
                      f"[{len(rows)}/{len(groups) * len(seeds)}, "
                      f"{time.perf_counter() - t0:.0f} s]")
        write_csv(rows, args.out)  # 每完成一组落盘一次

    if typical:
        npz_path = os.path.join(os.path.dirname(args.out) or ".",
                                "exp2_typical_seed0.npz")
        np.savez(npz_path, **typical)
        print(f"典型种子序列 -> {npz_path}")

    n_fail = sum(1 for r in rows if r["mcl_rmse_m"] == "")
    print(f"\nCSV -> {args.out} ({len(rows)} rows, {n_fail} failed)")
    for name, mult, drift in groups:
        sub = [r for r in rows if r["group"] == name and r["mcl_rmse_m"] != ""]
        if not sub:
            print(f"{name:>7}: 全部失败，先查上面的 traceback")
            continue
        mcl = [r["mcl_rmse_m"] for r in sub]
        odom_f = [r["odom_final_m"] for r in sub]
        print(f"{name:>7}: MCL RMSE {np.mean(mcl):.3f}±{np.std(mcl):.3f} m "
              f"(max {np.max(mcl):.3f}), odom final "
              f"{np.mean(odom_f):.3f}±{np.std(odom_f):.3f} m")
    print("验收线：mult4 组 MCL 稳态 RMSE 仍 < 0.3 m 量级（不丢定位）；"
          "drift 组 odom 末端误差显著大于 mult1 组。")
    print("下一步：python experiments/plot_exp2.py 出图。")


if __name__ == "__main__":
    main()
