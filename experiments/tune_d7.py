"""D7 调参：固定种子，单变量扫 sigma_hit / model_scale / score_beams。

运行（项目根目录）: python experiments/tune_d7.py
输出: results/tuning_d7.csv + 终端表。选定原则: 先满足稳态 RMSE < 0.15 m，再挑耗时低的。
"""
from __future__ import annotations
import csv, dataclasses, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from src.common.config import AppConfig
from src.common.types import Pose
from src.maps.warehouse import build_warehouse_map, START, GOAL
from src.planner.astar import AStarPlanner
from src.sim.simulator import run_episode

def main():
    grid = build_warehouse_map()
    plan = AStarPlanner().plan(grid, Pose(*START, 0.0), Pose(*GOAL, 0.0))
    assert plan.success, plan.failure_reason
    base = AppConfig()
    rows = []
    for sigma_hit in (0.1, 0.2, 0.3):
        for model_scale in (1.0, 1.2, 1.5):
            for beams in (18, 36):
                cfg = dataclasses.replace(base,
                    mcl=dataclasses.replace(base.mcl, sigma_hit_m=sigma_hit, model_scale=model_scale),
                    lidar=dataclasses.replace(base.lidar, score_beams=beams))
                out = run_episode(grid, plan.path, cfg, seed=42)
                h = len(out["pos_err"]) // 2
                rmse = float(np.sqrt((out["pos_err"][h:] ** 2).mean()))
                ang = float(np.sqrt((out["ang_err"][h:] ** 2).mean()))
                ms = float(out["update_ms"].mean())
                rows.append({"sigma_hit": sigma_hit, "model_scale": model_scale,
                             "score_beams": beams, "rmse_m": round(rmse, 4),
                             "ang_rmse_rad": round(ang, 4), "update_ms": round(ms, 2),
                             "arrived": out["arrived"]})
                print(f"sigma_hit={sigma_hit} model_scale={model_scale} beams={beams}: "
                      f"RMSE={rmse:.3f} m, ang={ang:.3f} rad, {ms:.2f} ms")
    os.makedirs("results", exist_ok=True)
    with open("results/tuning_d7.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    ok = [r for r in rows if r["rmse_m"] < 0.15]
    best = min(ok, key=lambda r: r["update_ms"]) if ok else min(rows, key=lambda r: r["rmse_m"])
    print("BEST:", best)

if __name__ == "__main__":
    main()
