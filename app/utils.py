from __future__ import annotations

from collections import deque
from typing import Deque, Iterable, Tuple

import numpy as np


class RollingStats:
    def __init__(self, maxlen: int = 30) -> None:
        self.values: Deque[float] = deque(maxlen=maxlen)

    def add(self, value: float) -> None:
        self.values.append(float(value))

    def features(self, closed_frames: int, total_frames: int) -> Tuple[float, float, float, float]:
        if not self.values:
            return 0.0, 0.0, 0.0, 0.0
        arr = np.array(self.values, dtype=np.float32)
        current = float(arr[-1])
        mean = float(arr.mean())
        min_v = float(arr.min())
        closed_ratio = float(closed_frames / max(1, total_frames))
        return current, mean, min_v, closed_ratio


def to_feature_array(features: Iterable[float]) -> np.ndarray:
    return np.array(list(features), dtype=np.float32).reshape(1, -1)
