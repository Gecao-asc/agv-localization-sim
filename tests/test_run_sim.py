"""D13 run_sim 帧逻辑测试（不跑 simulator，验帧收集与抽稀）。

运行：python -m pytest tests/test_run_sim.py -v   预期 3 passed
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from run_sim import collect_frames, subsample_frames


def fake_snapshots(steps):
    return {f"step{s}": np.zeros((5, 3)) + s for s in steps}


def test_collect_frames_sorted_and_filtered():
    snap = fake_snapshots([26, 1, 130, 3])
    snap["note"] = np.zeros((2, 3))  # 非 step 键应被忽略
    frames = collect_frames(snap)
    assert [s for s, _ in frames] == [1, 3, 26, 130]


def test_subsample_keeps_first_last_and_caps():
    frames = collect_frames(fake_snapshots(range(1, 200, 2)))  # 100 帧
    out = subsample_frames(frames, max_frames=80)
    assert len(out) <= 80
    assert out[0][0] == 1 and out[-1][0] == 199


def test_subsample_noop_when_short():
    frames = collect_frames(fake_snapshots([1, 3, 5]))
    assert subsample_frames(frames) == frames
