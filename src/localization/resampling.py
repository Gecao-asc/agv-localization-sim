"""重采样（规划书 §6.6，D6 实现）。

ESS = 1 / sum(w^2)，均匀权重时 = N，单粒子独大时约 = 1。
低方差重采样（low-variance resampler）伪代码：
    r = rng.uniform(0, 1/N)
    c = w[0]; i = 0
    for m in 0..N-1:
        u = r + m / N
        while u > c: i += 1; c += w[i]
        idx[m] = i
    返回 idx；调用方取 particles[idx] 并把权重重置为 1/N。
"""

from __future__ import annotations

import numpy as np


def effective_sample_size(weights: np.ndarray) -> float:
    raise NotImplementedError("TODO (D6): ESS = 1/sum(w^2)。")


def low_variance_resample(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """返回长度 N 的索引数组。"""
    raise NotImplementedError("TODO (D6): 按文件头伪代码实现低方差重采样。")
