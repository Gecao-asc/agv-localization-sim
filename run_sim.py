import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

MAX_FRAMES = 80          # GIF 帧数上限（多了文件大、播放慢）
MAX_POINTS = 800         # 每帧粒子绘制上限（同 plot_exp3）
UPDATE_DT = 0.2          # MCL 更新周期 5 Hz（step26 = 5.2 s，已验）


def collect_frames(snapshots):
    """snapshots dict -> [(step_no, particles), ...]，按步号升序。"""
    frames = []
    for key, pts in snapshots.items():
        if not key.startswith("step"):
            continue
        frames.append((int(key[4:]), np.asarray(pts, dtype=float)))
    frames.sort(key=lambda kv: kv[0])
    return frames


def subsample_frames(frames, max_frames=MAX_FRAMES):
    """帧数超上限时等距抽稀，首尾帧必留。"""
    if len(frames) <= max_frames:
        return frames
    idx = np.linspace(0, len(frames) - 1, max_frames).round().astype(int)
    return [frames[i] for i in sorted(set(idx.tolist()))]


def build_animation(grid, path_xy, frames, est, est_true, pos_err):
    fig, ax = plt.subplots(figsize=(8, 6.4))
    ax.imshow(grid.grid, cmap="gray_r", origin="upper",
              extent=[0, grid.width_m, 0, grid.height_m])
    path_xy = np.asarray(path_xy, dtype=float)
    ax.plot(path_xy[:, 0], path_xy[:, 1], color="#f03b20", lw=1.2,
            alpha=0.7, label="reference path")
    (true_line,) = ax.plot([], [], color="#d7301f", lw=1.6, label="truth")
    (est_line,) = ax.plot([], [], color="#1a9850", lw=1.2, ls="--",
                          label="estimate")
    cloud = ax.scatter([], [], s=3, color="#2c7fb8", alpha=0.5,
                       label="particles")
    (star,) = ax.plot([], [], marker="*", ms=16, color="#d7301f", ls="none")
    (ring,) = ax.plot([], [], marker="o", ms=10, mfc="none",
                      mec="#1a9850", mew=1.8, ls="none")
    hud = ax.text(0.02, 0.97, "", transform=ax.transAxes, va="top",
                  fontsize=10, family="monospace",
                  bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8))
    ax.set_xlim(0, grid.width_m)
    ax.set_ylim(0, grid.height_m)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.legend(fontsize=8, loc="lower right")
    rng = np.random.default_rng(0)

    def update(fi):
        step_no, pts = frames[fi]
        ti = min(step_no - 1, len(est) - 1)
        if len(pts) > MAX_POINTS:
            pts = pts[rng.choice(len(pts), MAX_POINTS, replace=False)]
        cloud.set_offsets(pts[:, :2])
        true_line.set_data(est_true[:ti + 1, 0], est_true[:ti + 1, 1])
        ex = np.where(pos_err[:ti + 1] < 0.5, est[:ti + 1, 0], np.nan)
        ey = np.where(pos_err[:ti + 1] < 0.5, est[:ti + 1, 1], np.nan)
        est_line.set_data(ex, ey)
        star.set_data([est_true[ti, 0]], [est_true[ti, 1]])
        ring.set_data([est[ti, 0]], [est[ti, 1]])
        hud.set_text(f"t = {step_no * UPDATE_DT:5.1f} s   "
                     f"err = {pos_err[ti]:5.2f} m   N = {len(frames[fi][1])}")
        return cloud, true_line, est_line, star, ring, hud

    return FuncAnimation(fig, update, frames=len(frames), interval=100,
                         blit=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kidnap", action="store_true",
                    help="绑架恢复故事（默认全局定位故事）")
    ap.add_argument("--show", action="store_true", help="弹窗口播放不存文件")
    args = ap.parse_args()

    from src.common.config import AppConfig
    from src.common.types import Pose
    from src.maps.warehouse import build_warehouse_map
    from src.planner.astar import AStarPlanner
    from src.sim.simulator import run_episode

    grid = build_warehouse_map()
    plan = AStarPlanner().plan(grid, Pose(2.0, 2.0), Pose(22.0, 17.0))
    assert plan.success
    cfg = AppConfig()
    if args.kidnap:
        out = run_episode(grid, plan.path, cfg, seed=3,
                          kidnap_at_s=10.0, inject=True)
        out_path = "assets/demo_kidnap.gif"
    else:
        out = run_episode(grid, plan.path, cfg, seed=0, mode="global")
        out_path = "assets/demo.gif"

    frames = collect_frames(out["snapshots"])
    if len(frames) < 20:
        print(f"[stop] 只记录到 {len(frames)} 帧粒子云，快照间隔没改密。")
        print("先把 simulator.py 里 `if len(est_traj) in (1, 26, 130):`")
        print("临时改成 `if len(est_traj) % 2 == 1:` 再重跑；GIF 生成后改回。")
        return
    frames = subsample_frames(frames)
    print(f"frames: {len(frames)} (step {frames[0][0]}..{frames[-1][0]}), "
          f"final err {float(out['pos_err'][-1]):.3f} m")

    ani = build_animation(grid, [(float(x), float(y)) for x, y in plan.path], frames,
                          np.asarray(out["est"]), np.asarray(out["est_true"]),
                          np.asarray(out["pos_err"]))
    if args.show:
        plt.show()
        return
    os.makedirs("assets", exist_ok=True)
    ani.save(out_path, writer=PillowWriter(fps=10), dpi=100)
    size_mb = os.path.getsize(out_path) / 1e6
    print(f"-> {out_path} ({size_mb:.1f} MB)")
    if size_mb > 10:
        print("文件偏大：把 dpi 改 80，或快照间隔改 % 3 == 1 后重跑。")


if __name__ == "__main__":
    main()
