"""实验四绘图：三模式汇总图 + 典型轨迹叠加图。

运行（项目根目录，先跑完 exp4 正式批）：
    python experiments/plot_exp4.py
产出：results/exp4_summary.png（成功率 / 到达时间 / 长度比）、
      assets/closed_loop_overlay.png（同一对起终点三模式真值轨迹叠加）。
图内文字全英文（matplotlib 默认字体无中文字形）。

叠加图会用与 CSV 相同的对子与种子重跑 3 个 episode 取轨迹（确定性，
与正式批同一批轨迹）；选参考路径长最接近中位数的那对作"典型"，
不挑最好看的那对。
"""
import csv
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "experiments"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from exp4_closed_loop import MODES, sample_pairs
from src.common.config import AppConfig
from src.maps.warehouse import build_warehouse_map
from src.planner.astar import AStarPlanner
from src.sim.simulator import run_episode

COLORS = {"truth": "#2c7fb8", "odom": "#d7301f", "mcl": "#1a9850"}
LABELS = {"truth": "Ground truth", "odom": "Odometry only", "mcl": "MCL estimate"}


def load_rows():
    with open("results/exp4_closed_loop.csv") as f:
        return list(csv.DictReader(f))


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def summary_fig(rows):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    rates, med_t, med_r = [], [], []
    for mode in MODES:
        sub = [r for r in rows if r["mode"] == mode]
        ok = [r for r in sub if r["success"] == "1"]
        rates.append(len(ok) / len(sub) if sub else 0.0)
        med_t.append(np.median([fnum(r["time_s"]) for r in ok]) if ok else np.nan)
        med_r.append(np.median([fnum(r["length_ratio"]) for r in ok]) if ok else np.nan)
    x = np.arange(len(MODES))
    colors = [COLORS[m] for m in MODES]
    axes[0].bar(x, [r * 100 for r in rates], color=colors)
    axes[0].set_ylabel("Arrival success (%)")
    axes[0].set_ylim(0, 100)
    axes[0].set_title("Success rate (20 pairs)")
    axes[1].bar(x, med_t, color=colors)
    axes[1].set_ylabel("Median arrival time (s)")
    axes[1].set_title("Arrival time (success only)")
    axes[2].bar(x, med_r, color=colors)
    axes[2].set_ylabel("Median length ratio")
    axes[2].set_title("Trajectory / reference length")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([LABELS[m] for m in MODES], fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Exp. 4: closed-loop navigation by control-input source")
    fig.tight_layout()
    fig.savefig("results/exp4_summary.png", dpi=150)
    print("-> results/exp4_summary.png")


def overlay_fig(rows):
    grid = build_warehouse_map()
    cfg = AppConfig()
    pairs = sample_pairs(grid, AStarPlanner(), 20)
    ref_lens = {int(r["pair_id"]): fnum(r["ref_len_m"])
                for r in rows if r["mode"] == "truth" and r["ref_len_m"] != ""}
    med = float(np.median(list(ref_lens.values())))
    pair_id = min(ref_lens, key=lambda k: abs(ref_lens[k] - med))
    start, goal, path = pairs[pair_id]
    print(f"overlay pair: {pair_id} (ref {ref_lens[pair_id]:.1f} m, median {med:.1f} m)")

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(grid.grid, extent=[0, grid.width_m, 0, grid.height_m],
              origin="upper", cmap="Greys", alpha=0.35, zorder=0)
    p = np.asarray(path, dtype=float)
    ax.plot(p[:, 0], p[:, 1], color="0.45", lw=1.2, ls="--", zorder=1,
            label="Reference path")
    for mode in MODES:
        try:
            out = run_episode(grid, path, cfg, seed=pair_id, control_source=mode)
        except Exception as e:
            print(f"  [skip] overlay {mode}: {e}")
            ax.plot([], [], color=COLORS[mode], lw=1.8,
                    label=f"{LABELS[mode]} (rerun failed)")
            continue
        t = np.asarray(out["true"], dtype=float)
        ax.plot(t[:, 0], t[:, 1], color=COLORS[mode], lw=1.8, zorder=2,
                label=f"{LABELS[mode]} ({'arrived' if out['arrived'] else 'failed'})")
    ax.scatter([start[0]], [start[1]], s=90, marker="o", facecolor="white",
               edgecolor="black", zorder=3, label="Start")
    ax.scatter([goal[0]], [goal[1]], s=130, marker="*", color="gold",
               edgecolor="black", zorder=3, label="Goal")
    ax.set_xlim(0, grid.width_m)
    ax.set_ylim(0, grid.height_m)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(f"Closed-loop trajectories, pair {pair_id} (same seed, three control sources)")
    ax.legend(loc="best", fontsize=8)
    os.makedirs("assets", exist_ok=True)
    fig.savefig("assets/closed_loop_overlay.png", dpi=150, bbox_inches="tight")
    print("-> assets/closed_loop_overlay.png")


def main():
    rows = load_rows()
    summary_fig(rows)
    overlay_fig(rows)


if __name__ == "__main__":
    main()
