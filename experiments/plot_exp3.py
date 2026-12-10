
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.maps.warehouse import build_warehouse_map


def load_rows():
    with open("results/exp3_global_kidnap.csv") as f:
        return list(csv.DictReader(f))


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def strip_panel(ax, values, failures, title, ylabel):
    x = np.arange(len(values))
    ok = np.isfinite(values)
    ax.scatter(x[ok], values[ok], s=36, color="#2c7fb8", zorder=3)
    if np.any(ok):
        ax.axhline(np.median(values[ok]), color="#2c7fb8", ls="--", lw=1,
                   label=f"median {np.median(values[ok]):.1f} s")
    if failures:
        ax.scatter(x[~ok], np.full((~ok).sum(), np.nanmax(values[ok]) * 1.12 if np.any(ok) else 1),
                   marker="x", s=70, color="#d7301f", label=f"{failures} failed")
    ax.set_xlabel("seed")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)


def main():
    rows = load_rows()
    groups = {}
    for r in rows:
        groups.setdefault(r["group"], []).append(r)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    g = groups.get("global", [])
    conv = np.array([fnum(r["conv_s"]) if r["success"] == "1" else np.nan for r in g])
    strip_panel(axes[0, 0], conv, int(sum(r["success"] != "1" for r in g)),
                "Global localization: convergence time", "time (s)")

    k = groups.get("kidnap_on", [])
    rec = np.array([fnum(r["rec_s"]) if r["success"] == "1" else np.nan for r in k])
    strip_panel(axes[0, 1], rec, int(sum(r["success"] != "1" for r in k)),
                "Kidnap recovery (injection on)", "recovery time (s)")

    labels = ["global", "kidnap\ninject on", "kidnap\ninject off",
              "4x noise\n+ inject", "4x noise\n(exp2, no inject)"]
    rates = []
    for name in ["global", "kidnap_on", "kidnap_off", "noise4_inject"]:
        gr = groups.get(name, [])
        rates.append(100.0 * sum(r["success"] == "1" for r in gr) / max(1, len(gr)))
    rates.append(75.0)  # 实验二 4x 组实测保持率 15/20
    colors = ["#2c7fb8", "#2c7fb8", "#d7301f", "#2c7fb8", "#999999"]
    axes[1, 0].bar(labels, rates, color=colors)
    for i, v in enumerate(rates):
        axes[1, 0].text(i, v + 1.5, f"{v:.0f}%", ha="center", fontsize=9)
    axes[1, 0].set_ylim(0, 112)
    axes[1, 0].set_ylabel("success rate (%)")
    n_seeds = max((len(v) for v in groups.values()), default=0)
    axes[1, 0].set_title(f"Success rates ({n_seeds} seeds each)")
    axes[1, 0].grid(axis="y", alpha=0.3)

    off = groups.get("kidnap_off", [])
    finals = np.array([fnum(r["final_err_m"]) for r in off])
    axes[1, 1].scatter(np.arange(len(finals)), finals, s=36, color="#d7301f")
    axes[1, 1].axhline(0.30, color="#2c7fb8", ls="--", lw=1, label="success < 0.30 m")
    axes[1, 1].set_xlabel("seed")
    axes[1, 1].set_ylabel("final position error (m)")
    axes[1, 1].set_title("Kidnap without injection: final error")
    axes[1, 1].grid(alpha=0.3)
    axes[1, 1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig("results/exp3_global_kidnap.png", dpi=150)
    print("-> results/exp3_global_kidnap.png")

    # 粒子云三时刻截图（D10 探针快照）
    snap_path = "results/d10_snapshots.npz"
    if not os.path.exists(snap_path):
        print(f"[skip] {snap_path} not found")
        return
    data = np.load(snap_path)
    grid = build_warehouse_map()
    est_true = data["est_true"]
    est = data["est"]
    titles = [("step1", "step 1 (0.2 s): uniform cloud", 0),
          ("step26", "step 26 (5.2 s): alias mode wins", 25),
          ("step130", "step 130 (26 s): recovered, converged", 129)]
    fig2, axes2 = plt.subplots(1, 3, figsize=(15, 4.2))
    rng = np.random.default_rng(0)
    for ax, (key, title, ti) in zip(axes2, titles):
        ax.imshow(grid.grid, cmap="gray_r", origin="upper",
                  extent=[0, grid.width_m, 0, grid.height_m])
        pts = data[key]
        if len(pts) > 800:
            pts = pts[rng.choice(len(pts), 800, replace=False)]
        ax.scatter(pts[:, 0], pts[:, 1], s=3, color="#2c7fb8", alpha=0.5)
        ax.scatter([est_true[ti, 0]], [est_true[ti, 1]], marker="*", s=180,
                   color="#d7301f", label="truth")
        ax.scatter([est[ti, 0]], [est[ti, 1]], marker="o", s=50,
                   facecolors="none", edgecolors="#1a9850", linewidths=1.6,
                   label="estimate")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.legend(fontsize=8, loc="upper right")
    fig2.tight_layout()
    os.makedirs("assets", exist_ok=True)
    fig2.savefig("assets/global_snapshots.png", dpi=150)
    print("-> assets/global_snapshots.png")


if __name__ == "__main__":
    main()
