"""实验一出图：RMSE–N 与耗时–N 双子图（规划书 §7 实验一产出）。

运行（项目根目录）：python experiments/plot_results.py
读 results/exp1_particle_count.csv，写 results/exp1_particle_count.png。
图上文字全部英文（matplotlib 默认字体无中文字形，项目既定约定）。
"""
from __future__ import annotations

import csv
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CSV_PATH = "results/exp1_particle_count.csv"
PNG_PATH = "results/exp1_particle_count.png"
ACCEPT_RMSE = 0.15  # 规划书验收线：N=500 稳态 RMSE < 0.15 m


def load_groups(path: str) -> tuple[dict[int, list[dict]], int]:
    """按 N 分组；rmse_m 为空的失败行跳过并计数（exp1 单跑失败记空行）。"""
    groups: dict[int, list[dict]] = defaultdict(list)
    n_failed = 0
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["rmse_m"] == "":
                n_failed += 1
                continue
            groups[int(r["n_particles"])].append(r)
    return dict(sorted(groups.items())), n_failed


def main() -> None:
    if not os.path.exists(CSV_PATH):
        sys.exit(f"找不到 {CSV_PATH}，先跑 experiments/exp1_particle_count.py")
    groups, n_failed = load_groups(CSV_PATH)
    if n_failed:
        print(f"跳过 {n_failed} 行失败跑（rmse_m 为空），统计只用成功行；"
              "失败原因看 exp1 终端的 traceback。")
    if not groups:
        sys.exit("CSV 里没有成功行，先修 exp1 的失败再出图。")
    ns = list(groups)
    rmse_mean = [np.mean([float(r["rmse_m"]) for r in groups[n]]) for n in ns]
    rmse_std = [np.std([float(r["rmse_m"]) for r in groups[n]]) for n in ns]
    ms_mean = [np.mean([float(r["update_ms_median"]) for r in groups[n]]) for n in ns]
    ms_std = [np.std([float(r["update_ms_median"]) for r in groups[n]]) for n in ns]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ax = axes[0]
    ax.errorbar(ns, rmse_mean, yerr=rmse_std, marker="o", capsize=3)
    ax.axhline(ACCEPT_RMSE, linestyle="--", color="gray", label="acceptance 0.15 m")
    ax.set_xscale("log")
    ax.set_xticks(ns, [str(n) for n in ns])
    ax.set_xlabel("particles N")
    ax.set_ylabel("steady-state RMSE (m)")
    ax.set_title("Accuracy vs particle count")
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[1]
    ax.errorbar(ns, ms_mean, yerr=ms_std, marker="s", color="darkorange", capsize=3)
    ax.set_xscale("log")
    ax.set_xticks(ns, [str(n) for n in ns])
    ax.set_xlabel("particles N")
    ax.set_ylabel("update time median (ms)")
    ax.set_title("Cost vs particle count")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(PNG_PATH, dpi=200)
    print(f"figure -> {PNG_PATH}")

    # 汇总表 + 饱和判读素材（只给数字，饱和点由你看曲线定）
    print("\n N | RMSE mean±std (m) | ang (rad) | conv med (s) | converged | ms")
    prev = None
    for n, rm, rs, ms in zip(ns, rmse_mean, rmse_std, ms_mean):
        rows = groups[n]
        ang = np.mean([float(r["ang_rmse_rad"]) for r in rows])
        convs = [float(r["conv_time_s"]) for r in rows if r["conv_time_s"] != ""]
        conv_med = np.median(convs) if convs else float("nan")
        gain = "" if prev is None else f"  (RMSE change vs prev N: {rm - prev:+.3f} m)"
        print(f"{n:>4} | {rm:.3f}±{rs:.3f} | {ang:.3f} | {conv_med:.1f} | "
              f"{len(convs)}/{len(rows)} | {ms:.2f}{gain}")
        prev = rm
    if 500 in groups:
        r500 = np.mean([float(r["rmse_m"]) for r in groups[500]])
        a500 = np.mean([float(r["ang_rmse_rad"]) for r in groups[500]])
        ok = r500 < 0.15 and a500 < 0.10
        print(f"\nN=500 acceptance: RMSE {r500:.3f} m (<0.15), ang {a500:.3f} rad "
              f"(<0.10) -> {'PASS' if ok else 'FAIL'}")
    print("看图判读：RMSE 曲线从哪个 N 起基本走平、耗时从哪个 N 起线性涨，"
          "那个拐点就是简历里“选 500 的依据”，记进 README 草稿。")


if __name__ == "__main__":
    main()
