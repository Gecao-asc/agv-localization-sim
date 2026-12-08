
from __future__ import annotations

import numpy as np


def pose_errors(est: np.ndarray, true: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pos = np.hypot(est[:, 0] - true[:, 0], est[:, 1] - true[:, 1])
    ang = abs((est[:, 2] - true[:, 2] + np.pi) % (2 * np.pi) - np.pi)
    return pos, ang

def convergence_time(pos_err, dt, threshold = 0.20, hold_s = 2.0):
    hold_n = round(hold_s / dt)

    for i in range(len(pos_err) - hold_n + 1):
        if np.all(pos_err[i:i + hold_n] < threshold):
            return i * dt
    return np.nan

