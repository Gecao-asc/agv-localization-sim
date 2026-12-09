"""实验二出图：噪声鲁棒性（规划书 §7 实验二产出，D9）。

运行（项目根目录）：python experiments/plot_exp2.py
读 results/exp2_noise_robustness.csv 与 results/exp2_typical_seed0.npz，
写两张图：
  results/exp2_noise_robustness.png  —— 倍率组：MCL vs odom 稳态 RMSE 均值±std（对数横轴）
  results/exp2_error_time.png        —— 典型种子 seed=0：误差–时间双线（倍率 1 与 4 两面板）
图上文字全部英文（matplotlib 默认字体无中文字形，项目既定约定）。
失败行（mcl_rmse_m 为空）跳过并报数，与 exp1 口径一致。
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

CSV_PATH = "results/exp2_noise_robustness.csv"
NPZ_PATH = "results/exp2_typical_seed0.npz"
PNG_SUMMARY = "results/exp2_noise_robustness.png"
PNG_TIME = "results/exp2_error_time.png"
DT_UPDATE = 0.2  # 5 Hz 更新：robot.dt 0.1 × update_every_steps 2（与 exp1 一致）
ACCEPT_MCL_4X = 0.3  # 验收线：4× 噪声下 MCL 稳态 RMSE 仍 < 0.3 m 量级


def load_groups(path: str) -> tuple[dict[str, list[dict]], int]:
    groups: dict[str, list[dict]] = defaultdict(list)
    n_failed = 0
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["mcl_rmse_m"] == "":
                n_failed += 1
                continue
            groups[r["group"]].append(r)
    return dict(groups), n_failed


def mean_std(rows: list[dict], key: str) -> tuple[float, float]:
    vals = [float(r[key]) for r in rows]
    return float(np.mean(vals)), float(np.std(vals))


def plot_summary(groups: dict[str, list[dict]]) -> None:
    mult_groups = [(name, float(groups[name][0]["noise_mult"]))
                   for name in ("mult0.5", "mult1", "mult2", "mult4")
                   if name in groups]
    if not mult_groups:
        sys.exit("CSV 里没有倍率组数据，先跑 exp2_noise_robustness.py")
    mults = [m for _, m in mult_groups]
    mcl_m, mcl_s, odom_m, odom_s = [], [], [], []
    for name, _ in mult_groups:
        m, s = mean_std(groups[name], "mcl_rmse_m")
        mcl_m.append(m); mcl_s.append(s)
        m, s = mean_std(groups[name], "odom_rmse_m")
        odom_m.append(m); odom_s.append(s)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.errorbar(mults, mcl_m, yerr=mcl_s, marker="o", capsize=3,
                label="MCL (N=500)")
    ax.errorbar(mults, odom_m, yerr=odom_s, marker="s", capsize=3,
                label="Dead reckoning (odometry)")
    ax.axhline(ACCEPT_MCL_4X, color="gray", linestyle="--", linewidth=1,
               label="MCL acceptance at 4x (0.3 m)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(mults)
    ax.set_xticklabels([f"{m:g}x" for m in mults])
    ax.set_xlabel("Odometry noise multiplier")
    ax.set_ylabel("Steady-state RMSE (m)")
    ax.set_title("Experiment 2: Noise robustness, MCL vs dead reckoning")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PNG_SUMMARY, dpi=200)
    print(f"saved {PNG_SUMMARY}")

    if "drift" in groups and "mult1" in groups:
        d_final, _ = mean_std(groups["drift"], "odom_final_m")
        b_final, _ = mean_std(groups["mult1"], "odom_final_m")
        d_mcl, _ = mean_std(groups["drift"], "mcl_rmse_m")
        print(f"drift group: odom final error {d_final:.3f} m vs "
              f"{b_final:.3f} m without drift; MCL RMSE {d_mcl:.3f} m")


def plot_error_time() -> None:
    if not os.path.exists(NPZ_PATH):
        print(f"找不到 {NPZ_PATH}，跳过误差–时间图（exp2 正式跑会生成）")
        return
    data = np.load(NPZ_PATH)
    panels = [("mult1", "Noise 1x, seed 0"), ("mult4", "Noise 4x, seed 0")]
    panels = [(k, t) for k, t in panels if f"{k}_mcl" in data]
    if not panels:
        print("npz 里没有典型种子序列，跳过误差–时间图")
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4),
                             squeeze=False)
    for ax, (key, title) in zip(axes[0], panels):
        mcl = data[f"{key}_mcl"]
        odom = data[f"{key}_odom"]
        t_mcl = np.arange(len(mcl)) * DT_UPDATE
        # odom 与 MCL 同在 5 Hz 更新块记录时长度相等、dt 同为 0.2；
        # 若记录率不同，按长度比缩放，保证两条曲线时间跨度一致
        dt_odom = DT_UPDATE * len(mcl) / len(odom) if len(odom) else DT_UPDATE
        t_odom = np.arange(len(odom)) * dt_odom
        ax.plot(t_odom, odom, label="Dead reckoning")
        ax.plot(t_mcl, mcl, label="MCL")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Position error (m)")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(PNG_TIME, dpi=200)
    print(f"saved {PNG_TIME}")


def main() -> None:
    if not os.path.exists(CSV_PATH):
        sys.exit(f"找不到 {CSV_PATH}，先跑 experiments/exp2_noise_robustness.py")
    groups, n_failed = load_groups(CSV_PATH)
    if n_failed:
        print(f"跳过 {n_failed} 行失败跑（mcl_rmse_m 为空），统计只用成功行。")
    if not groups:
        sys.exit("CSV 里没有成功行，先修 exp2 的失败再出图。")
    plot_summary(groups)
    plot_error_time()


if __name__ == "__main__":
    main()
