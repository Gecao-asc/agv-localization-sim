"""实验三：全局定位收敛 + 绑架恢复 + 4 倍噪声注入对照。

运行（项目根目录）：
    python experiments/exp3_global_kidnap.py --quick   # 冒烟：每组 3 种子
    python experiments/exp3_global_kidnap.py           # 正式：每组 20 种子
产出：results/exp3_global_kidnap.csv + 终端汇总。
"""
import argparse
import csv
import dataclasses
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from src.common.config import AppConfig
from src.common.types import Pose
from src.maps.warehouse import build_warehouse_map
from src.metrics import convergence_time
from src.planner.astar import AStarPlanner
from src.sim.simulator import run_episode

DT_MCL = 0.2  # MCL 更新间隔（5 Hz）


LOCKED = {"sigma_hit_m": 0.1, "model_scale": 1.2, "score_beams": 18}


def check_locked(cfg):
    got = {"sigma_hit_m": cfg.mcl.sigma_hit_m,
           "model_scale": cfg.mcl.model_scale,
           "score_beams": cfg.lidar.score_beams}
    assert got == LOCKED, f"锁定参数不符: {got} != {LOCKED}，先改 config 再跑实验"


def scaled_odometry(cfg, mult):
    """里程计四参数整体放大 mult 倍（生成侧与模型侧同步，口径同实验二）。"""
    o = cfg.odometry
    return dataclasses.replace(
        cfg, odometry=dataclasses.replace(
            o,
            sigma_trans_const=o.sigma_trans_const * mult,
            sigma_trans_prop=o.sigma_trans_prop * mult,
            sigma_rot_const=o.sigma_rot_const * mult,
            sigma_rot_prop=o.sigma_rot_prop * mult))


def recovery_time(pos_err, kidnap_t, threshold=0.25, hold_n=10):
    """绑架后首次持续 hold_n 个样本 < threshold 的时刻（相对绑架时刻，秒）。"""
    i0 = int(kidnap_t / DT_MCL)
    for i in range(i0, len(pos_err) - hold_n + 1):
        if np.all(pos_err[i:i + hold_n] < threshold):
            return (i + 1) * DT_MCL - kidnap_t
    return float("nan")


def run_global(grid, path, cfg, seed):
    out = run_episode(grid, path, cfg, seed=seed, mode="global")
    pe = out["pos_err"]
    ct = convergence_time(pe, dt=DT_MCL, threshold=0.25, hold_s=2.0)
    success = bool(np.isfinite(ct) and pe[-1] < 0.30)
    steady = float(np.sqrt(np.mean(pe[len(pe) // 2:] ** 2))) if success else float("nan")
    return {"group": "global", "seed": seed, "conv_s": ct, "rec_s": "",
            "final_err_m": float(pe[-1]), "steady_rmse_m": steady,
            "inject_count": out["inject_count"], "success": int(success)}


def run_kidnap(grid, path, cfg, seed, inject, group):
    out = run_episode(grid, path, cfg, seed=seed, kidnap_at_s=10.0, inject=inject)
    pe = out["pos_err"]
    rec = recovery_time(pe, out["kidnap_t"])
    success = bool(np.isfinite(rec) and pe[-1] < 0.30)
    return {"group": group, "seed": seed, "conv_s": "", "rec_s": rec,
            "final_err_m": float(pe[-1]), "steady_rmse_m": "",
            "inject_count": out["inject_count"], "success": int(success)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    seeds = list(range(3)) if args.quick else list(range(20))

    grid = build_warehouse_map()
    plan = AStarPlanner().plan(grid, Pose(2.0, 2.0), Pose(22.0, 17.0))
    assert plan.success
    cfg = AppConfig()
    check_locked(cfg)
    cfg4 = scaled_odometry(cfg, 4.0)
    print("config:", {"sigma_hit_m": cfg.mcl.sigma_hit_m,
                      "model_scale": cfg.mcl.model_scale,
                      "score_beams": cfg.lidar.score_beams})

    rows = []

    def add(row_fn, label, seed):
        try:
            r = row_fn()
        except Exception as e:  # 单跑失败记空行，不中断整批
            print(f"  [fail] {label} seed={seed}: {e}")
            r = {"group": label, "seed": seed, "conv_s": "", "rec_s": "",
                 "final_err_m": "", "steady_rmse_m": "", "inject_count": "",
                 "success": 0}
        rows.append(r)
        print(f"  {label} seed={seed} success={r['success']} "
              f"final={r['final_err_m']}")

    print("\n== A. global 收敛 ==")
    for s in seeds:
        add(lambda s=s: run_global(grid, plan.path, cfg, s), "global", s)
    print("\n== B. 绑架恢复（inject 开/关）==")
    for s in seeds:
        add(lambda s=s: run_kidnap(grid, plan.path, cfg, s, True, "kidnap_on"),
            "kidnap_on", s)
    for s in seeds:
        add(lambda s=s: run_kidnap(grid, plan.path, cfg, s, False, "kidnap_off"),
            "kidnap_off", s)
    print("\n== C. 4 倍噪声 + 注入（对照实验二 4x 组 75% 保持率）==")
    for s in seeds:
        add(lambda s=s: run_kidnap(grid, plan.path, cfg4, s, True, "noise4_inject"),
            "noise4_inject", s)

    os.makedirs("results", exist_ok=True)
    out_csv = "results/exp3_global_kidnap.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n-> {out_csv}（{len(rows)} 行）")

    print("\n== 汇总 ==")
    for g in ["global", "kidnap_on", "kidnap_off", "noise4_inject"]:
        gr = [r for r in rows if r["group"] == g]
        ok = [r for r in gr if r["success"] == 1]
        print(f"{g}: 成功 {len(ok)}/{len(gr)}")
        if g == "global" and ok:
            cts = [float(r["conv_s"]) for r in ok]
            print(f"  收敛时间 中位 {np.median(cts):.1f} s  范围 {min(cts):.1f}–{max(cts):.1f} s")
        if g != "global" and ok:
            rcs = [float(r["rec_s"]) for r in ok]
            print(f"  恢复时间 中位 {np.median(rcs):.1f} s  范围 {min(rcs):.1f}–{max(rcs):.1f} s")


if __name__ == "__main__":
    main()
