from __future__ import annotations

import math
from typing import Sequence, Tuple

Point = Tuple[float, float]


def _euclidean(p1: Point, p2: Point) -> float:
    return math.dist(p1, p2)


def eye_aspect_ratio(eye_points: Sequence[Point]) -> float:
    """
    EAR formula:
        (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
    Expects 6 points in this order.
    """
    if len(eye_points) != 6:
        raise ValueError(f"eye_points must contain 6 points, got {len(eye_points)}")

    p1, p2, p3, p4, p5, p6 = eye_points
    vertical_1 = _euclidean(p2, p6)
    vertical_2 = _euclidean(p3, p5)
    horizontal = _euclidean(p1, p4)
    if horizontal == 0:
        return 0.0
    return (vertical_1 + vertical_2) / (2.0 * horizontal)
