
from __future__ import annotations

import numpy as np


def effective_sample_size(weights: np.ndarray) -> float:
    return 1.0 / np.sum(weights ** 2)


def low_variance_resample(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    N = len(weights)
    idx = np.empty(N, dtype=int)
    r = rng.uniform(0, 1 / N) # 唯一的随机数
    c = weights[0]; i = 0 # c 是累积权重，i 是当前粒子下标
    for m in range(N):
        u = r + m / N
        while u > c: # 指针越过当前粒子的权重区间就前进
            i += 1
            c += weights[i]
        idx[m] = i
    return idx
