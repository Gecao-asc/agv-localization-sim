"""实验一：粒子数扫描（规划书 §7 实验一，D8）。

变量：N ∈ {50, 100, 300, 500, 1000, 2000} × seeds，其余全部用 D7 定版参数。
指标（每跑）：稳态位置 RMSE（后半程）、航向 RMSE、收敛时间、单步更新耗时中位数。
产出：results/exp1_particle_count.csv（每完成一个 N 就重写一次，中途停了不丢数据）。

运行（项目根目录）：
    python experiments/exp1_particle_count.py --quick   # 冒烟：3 个 N × 3 种子
    python experiments/exp1_particle_count.py           # 正式：6 个 N × 20 种子 = 120 跑

前置：src/metrics.py 的 convergence_time 已实现且 test_metrics 全绿；
config 默认值已是 D7 定版（sigma_hit=0.1, model_scale=1.2, score_beams=18）。
脚本启动时会打印并核对这三个值，对不上直接停（确要带旧参数跑加 --allow-unlocked）。

口径说明（2026-12-08 修订）：误差直接用 simulator 返回的 pos_err / ang_err
（与 D7 tune_d7.py 同一口径、真机已验证的键），不再经 pose_errors 重算，
也不依赖 est_true / ess / steps 三个未被真机脚本碰过的键——ess/steps 缺失时
自动降级（ess_mean 留空、steps 用更新次数），不崩。单跑抛异常时记一行空指标
继续跑完其余组，汇总与出图会跳过失败行并报数。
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

from src.common.config import AppConfig
from src.common.types import Pose
from src.maps.warehouse import build_warehouse_map, START, GOAL
from src.metrics import convergence_time
from src.planner.astar import AStarPlanner
from src.sim.simulator import run_episode

LOCKED = {"sigma_hit_m": 0.1, "model_scale": 1.2, "score_beams": 18}
FIELDS = ["n_particles", "seed", "rmse_m", "ang_rmse_rad", "conv_time_s",
          "update_ms_median", "update_ms_mean", "ess_mean", "arrived", "steps"]


def check_locked(base: AppConfig, allow_unlocked: bool) -> None:
    got = {"sigma_hit_m": base.mcl.sigma_hit_m,
           "model_scale": base.mcl.model_scale,
           "score_beams": base.lidar.score_beams}
    print("config defaults:", got)
    if got != LOCKED and not allow_unlocked:
        sys.exit(f"默认值不是 D7 定版 {LOCKED}，先改 src/config.py 再跑；"
                 "确要继续加 --allow-unlocked。")


def write_csv(rows: list[dict], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def run_one(grid, path, base: AppConfig, n: int, seed: int, dt_update: float) -> dict:
    """单跑一 (N, seed)：成功返回指标行，失败返回空指标行（不抛）。"""
    row = {k: "" for k in FIELDS}
    row["n_particles"], row["seed"] = n, seed
    try:
        cfg = dataclasses.replace(
            base, mcl=dataclasses.replace(base.mcl, n_particles=n))
        out = run_episode(grid, path, cfg, seed=seed)
        pos_err = np.asarray(out["pos_err"], dtype=float)
        ang_err = np.asarray(out["ang_err"], dtype=float)
        if len(pos_err) == 0:
            raise RuntimeError("run_episode 返回的 pos_err 为空")
        half = len(pos_err) // 2
        rmse = float(np.sqrt((pos_err[half:] ** 2).mean()))
        ang = float(np.sqrt((ang_err[half:] ** 2).mean()))
        conv = convergence_time(pos_err, dt=dt_update)
        ess = out.get("ess")
        row.update({
            "rmse_m": round(rmse, 4), "ang_rmse_rad": round(ang, 4),
            "conv_time_s": ("" if np.isnan(conv) else round(float(conv), 2)),
            "update_ms_median": round(float(np.median(out["update_ms"])), 3),
            "update_ms_mean": round(float(np.mean(out["update_ms"])), 3),
            "ess_mean": (round(float(np.mean(ess)), 1)
                         if ess is not None and len(ess) else ""),
            "arrived": bool(out["arrived"]),
            "steps": int(out.get("steps", len(pos_err))),
        })
    except Exception:
        print(f"N={n:>4} seed={seed:>2}: FAILED（记空行继续）")
        traceback.print_exc(limit=3)
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="冒烟模式：N={50,500,2000} × 3 种子")
    ap.add_argument("--seeds", type=int, default=20, help="种子数（seeds = range(n)）")
    ap.add_argument("--out", default="results/exp1_particle_count.csv")
    ap.add_argument("--allow-unlocked", action="store_true")
    args = ap.parse_args()

    ns = [50, 500, 2000] if args.quick else [50, 100, 300, 500, 1000, 2000]
    seeds = list(range(3 if args.quick else args.seeds))

    base = AppConfig()
    check_locked(base, args.allow_unlocked)
    dt_update = base.robot.dt * base.lidar.update_every_steps  # 0.1*2 = 0.2 s

    grid = build_warehouse_map()
    plan = AStarPlanner().plan(grid, Pose(*START, 0.0), Pose(*GOAL, 0.0))
    assert plan.success, plan.failure_reason

    rows: list[dict] = []
    t0 = time.perf_counter()
    for n in ns:
        for seed in seeds:
            row = run_one(grid, plan.path, base, n, seed, dt_update)
            rows.append(row)
            if row["rmse_m"] != "":
                conv_txt = "--" if row["conv_time_s"] == "" else f"{row['conv_time_s']:.1f}"
                print(f"N={n:>4} seed={seed:>2}: RMSE={row['rmse_m']:.3f} m, "
                      f"ang={row['ang_rmse_rad']:.3f} rad, conv={conv_txt} s, "
                      f"{row['update_ms_median']:.2f} ms "
                      f"[{len(rows)}/{len(ns) * len(seeds)}, {time.perf_counter() - t0:.0f} s]")
        write_csv(rows, args.out)  # 每完成一个 N 落盘一次

    n_fail = sum(1 for r in rows if r["rmse_m"] == "")
    print(f"\nCSV -> {args.out} ({len(rows)} rows, {n_fail} failed)")
    for n in ns:
        sub = [r for r in rows if r["n_particles"] == n and r["rmse_m"] != ""]
        if not sub:
            print(f"N={n:>4}: 全部失败，先查上面的 traceback")
            continue
        convs = [r["conv_time_s"] for r in sub if r["conv_time_s"] != ""]
        print(f"N={n:>4}: RMSE {np.mean([r['rmse_m'] for r in sub]):.3f}±"
              f"{np.std([r['rmse_m'] for r in sub]):.3f} m, "
              f"conv median {np.median(convs) if convs else float('nan'):.1f} s "
              f"({len(convs)}/{len(sub)} converged), "
              f"ms {np.mean([r['update_ms_median'] for r in sub]):.2f}")
    print("下一步：python experiments/plot_results.py 出双子图，看饱和点。")


if __name__ == "__main__":
    main()
