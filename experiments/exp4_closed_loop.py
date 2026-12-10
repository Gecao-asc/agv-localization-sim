"""实验四：闭环联动三模式对比（truth / odom / mcl 控制输入来源）。

运行（项目根目录）：
    python experiments/exp4_closed_loop.py --quick   # 冒烟：3 对起终点 x 3 模式
    python experiments/exp4_closed_loop.py           # 正式：20 对 x 3 模式 = 60 跑
产出：results/exp4_closed_loop.csv + 终端三模式汇总与验收线自查。

口径（规划书实验四 + 每日清单 D12）：
- 20 对起终点：膨胀栅格空格随机抽、直线距离 >= 5 m、A* 可达，PAIR_SEED=42
  固定（同项目一实验四口径，D14 复现必须抽出同一批对子）。
- 每对只规划一次（真值起点），三模式共用同一条参考路径；episode 种子 = pair_id，
  三模式同种子配对（噪声流配对，差异只来自控制输入来源）。
- 指标：到达成功率（arrived）、到达时间、轨迹长度比（真值轨迹长 / 参考路径长）、
  终点误差（真值末端到目标距离）；另记 collide_frac（真值采样点落在原始障碍格的
  比例）——纯里程计模式可能穿货架"到达"，这个数用来如实标注，不进成功判据。
- 只用真机已验过的返回键：arrived / true / pos_err。单跑抛异常记失败行继续。
"""
import argparse
import csv
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from src.common.config import AppConfig
from src.common.types import Pose
from src.maps.warehouse import build_warehouse_map
from src.planner.astar import AStarPlanner
from src.sim.simulator import run_episode

PAIR_SEED = 42
MIN_PAIR_DIST_M = 5.0
MODES = ["truth", "odom", "mcl"]

LOCKED = {"sigma_hit_m": 0.1, "model_scale": 1.2, "score_beams": 18}

FIELDS = ["pair_id", "mode", "seed", "start_x", "start_y", "goal_x", "goal_y",
          "success", "time_s", "traj_len_m", "ref_len_m", "length_ratio",
          "final_err_m", "collide_frac", "loc_rmse_m", "loc_final_m"]


def check_locked(cfg):
    got = {"sigma_hit_m": cfg.mcl.sigma_hit_m,
           "model_scale": cfg.mcl.model_scale,
           "score_beams": cfg.lidar.score_beams}
    assert got == LOCKED, f"锁定参数不符: {got} != {LOCKED}，先改 config 再跑实验"


def sample_pairs(grid, planner, n_pairs, seed=PAIR_SEED):
    """抽 n_pairs 对合法起终点并逐对规划；返回 [(start, goal, path), ...]。

    合法 = 膨胀栅格空格（机器人站得下）；直线距离 >= MIN_PAIR_DIST_M；
    A* 规划失败就重抽。种子固定 -> 每次抽出同一批对子。
    """
    rng = np.random.default_rng(seed)
    free_rc = [(r, c) for r in range(grid.rows) for c in range(grid.cols)
               if grid.is_free(r, c, inflated=True)]
    pairs = []
    seen = set()
    tries = 0
    while len(pairs) < n_pairs:
        tries += 1
        assert tries < 10000, "抽对子失败次数过多，先查地图膨胀是否把通道堵死"
        i, j = rng.integers(0, len(free_rc), size=2)
        if i == j:
            continue
        start = grid.grid_to_world(*free_rc[int(i)])
        goal = grid.grid_to_world(*free_rc[int(j)])
        if math.hypot(start[0] - goal[0], start[1] - goal[1]) < MIN_PAIR_DIST_M:
            continue
        key = (start, goal)
        if key in seen:
            continue
        seen.add(key)
        plan = planner.plan(grid, Pose(*start), Pose(*goal))
        if not plan.success:
            continue
        pairs.append((start, goal, plan.path))
    return pairs


def polyline_length(points):
    pts = np.asarray(points, dtype=float)[:, :2]
    if len(pts) < 2:
        return 0.0
    return float(np.sum(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))))


def collide_frac(grid, true_traj):
    """真值轨迹采样点落在原始障碍格（未膨胀）的比例；0 = 全程没碰货架。"""
    pts = np.asarray(true_traj, dtype=float)
    if len(pts) == 0:
        return float("nan")
    bad = sum(0 if grid.is_free_world(float(x), float(y), inflated=False) else 1
              for x, y in pts[:, :2])
    return bad / len(pts)


def run_one(grid, pair_id, start, goal, path, cfg, mode):
    out = run_episode(grid, path, cfg, seed=pair_id, control_source=mode)
    true_traj = np.asarray(out["true"], dtype=float)
    pos_err = np.asarray(out["pos_err"], dtype=float)
    if len(true_traj) == 0 or len(pos_err) == 0:
        raise RuntimeError("run_episode 返回的 true/pos_err 为空")
    ref_len = polyline_length(path)
    traj_len = polyline_length(true_traj)
    return {
        "pair_id": pair_id, "mode": mode, "seed": pair_id,
        "start_x": round(start[0], 3), "start_y": round(start[1], 3),
        "goal_x": round(goal[0], 3), "goal_y": round(goal[1], 3),
        "success": int(bool(out["arrived"])),
        "time_s": round(len(true_traj) * cfg.robot.dt, 2),
        "traj_len_m": round(traj_len, 3), "ref_len_m": round(ref_len, 3),
        "length_ratio": round(traj_len / ref_len, 3) if ref_len > 0 else "",
        "final_err_m": round(float(math.hypot(true_traj[-1, 0] - goal[0],
                                              true_traj[-1, 1] - goal[1])), 3),
        "collide_frac": round(collide_frac(grid, true_traj), 4),
        "loc_rmse_m": round(float(np.sqrt(np.mean(pos_err ** 2))), 4),
        "loc_final_m": round(float(pos_err[-1]), 4),
    }


def fail_row(pair_id, start, goal, mode):
    return {"pair_id": pair_id, "mode": mode, "seed": pair_id,
            "start_x": round(start[0], 3), "start_y": round(start[1], 3),
            "goal_x": round(goal[0], 3), "goal_y": round(goal[1], 3),
            "success": 0, "time_s": "", "traj_len_m": "", "ref_len_m": "",
            "length_ratio": "", "final_err_m": "", "collide_frac": "",
            "loc_rmse_m": "", "loc_final_m": ""}


def summarize(rows):
    print("\n== 三模式汇总 ==")
    rates = {}
    for mode in MODES:
        sub = [r for r in rows if r["mode"] == mode]
        ok = [r for r in sub if r["success"] == 1]
        rates[mode] = len(ok) / len(sub) if sub else 0.0
        line = f"{mode}: 成功 {len(ok)}/{len(sub)}（{rates[mode]:.0%}）"
        if ok:
            times = [float(r["time_s"]) for r in ok]
            ratios = [float(r["length_ratio"]) for r in ok]
            line += (f"  到达时间 中位 {np.median(times):.1f} s"
                     f"  长度比 中位 {np.median(ratios):.3f}")
        coll = [float(r["collide_frac"]) for r in sub if r["collide_frac"] != ""]
        if coll:
            line += f"  碰撞采样占比 中位 {np.median(coll):.1%}（最大 {max(coll):.1%}）"
        print(line)
    print("\n== 验收线自查（规划书：mcl 不低于 truth 10 个百分点、且明显高于 odom）==")
    gap = rates["truth"] - rates["mcl"]
    print(f"truth - mcl = {gap:+.0%}（{'达标' if gap <= 0.10 else '未达标'}）；"
          f"mcl - odom = {rates['mcl'] - rates['odom']:+.0%}")
    if gap > 0.10:
        print("未达标先查：估计更新频率（5 Hz）与 Pure Pursuit 前视距离的配合、"
              "mcl 模式轨迹抖动；不要先怀疑滤波器（清单 D12 原话）。")
    return rates


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="冒烟：3 对起终点")
    args = ap.parse_args()
    n_pairs = 3 if args.quick else 20

    grid = build_warehouse_map()
    planner = AStarPlanner()
    cfg = AppConfig()
    check_locked(cfg)
    print("config:", {"sigma_hit_m": cfg.mcl.sigma_hit_m,
                      "model_scale": cfg.mcl.model_scale,
                      "score_beams": cfg.lidar.score_beams})
    pairs = sample_pairs(grid, planner, n_pairs)
    print(f"起终点对：{len(pairs)} 对（PAIR_SEED={PAIR_SEED}，"
          f"参考路径长 {min(polyline_length(p[2]) for p in pairs):.1f}–"
          f"{max(polyline_length(p[2]) for p in pairs):.1f} m）")

    rows = []
    t0 = time.perf_counter()
    for pair_id, (start, goal, path) in enumerate(pairs):
        for mode in MODES:
            try:
                r = run_one(grid, pair_id, start, goal, path, cfg, mode)
            except Exception as e:  # 单跑失败记失败行，不中断整批
                print(f"  [fail] pair={pair_id} mode={mode}: {e}")
                r = fail_row(pair_id, start, goal, mode)
            rows.append(r)
            print(f"  pair={pair_id} {mode}: success={r['success']} "
                  f"time={r['time_s']} final={r['final_err_m']} "
                  f"[{len(rows)}/{len(pairs) * len(MODES)}, "
                  f"{time.perf_counter() - t0:.0f} s]")

    os.makedirs("results", exist_ok=True)
    out_csv = "results/exp4_closed_loop.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"\n-> {out_csv}（{len(rows)} 行）")
    summarize(rows)


if __name__ == "__main__":
    main()
