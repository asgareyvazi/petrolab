"""Classify a GR log segment into a motif/facies.

Motifs follow the classic clastic shapes:
  * cylindrical   - blocky, little trend
  * bell          - fining upward (GR increases with depth-to-top distance)
  * funnel        - coarsening upward
  * serrated      - noisy, no clear trend
  * symmetrical   - coarsening then fining

Inputs are a GR trace and matching depths (ft or m - only the order matters).
Depth is assumed to increase with array index.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class MotifResult:
    name: str
    slope_api_per_ft: float
    trend_r2: float
    roughness: float
    mean_api: float


def _linear_fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Least-squares slope/intercept with the Pearson R squared."""
    if len(x) < 2:
        return 0.0, 0.0
    slope, intercept = np.polyfit(x, y, 1)
    y_hat = slope * x + intercept
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    return float(slope), float(max(0.0, r2))


def classify_motif(
    depths: list[float] | np.ndarray,
    gr: list[float] | np.ndarray,
    *,
    slope_threshold_api_per_ft: float = 0.3,
    roughness_threshold_api: float = 15.0,
    symmetry_r2_threshold: float = 0.4,
) -> MotifResult:
    """Return the best-fitting motif for a GR segment.

    Heuristic:
      1. Fit a line; if R2 is high and |slope| is above the threshold, use the
         sign of the slope (bell for +, funnel for -).
         (Depth increases downward, so fining upward -> GR higher at bottom
         -> positive slope on depth.)
      2. Else if the segment is better explained by a two-piece fit, it is
         symmetrical.
      3. Else if roughness (local std) is high, it is serrated; otherwise it
         is cylindrical.
    """
    depths_arr = np.asarray(depths, dtype=float)
    gr_arr = np.asarray(gr, dtype=float)
    if depths_arr.shape != gr_arr.shape or depths_arr.size < 3:
        raise ValueError("depths and gr must have equal length (>=3)")
    if np.any(np.diff(depths_arr) <= 0):
        raise ValueError("depths must be strictly increasing")
    if np.any(gr_arr < 0):
        raise ValueError("gr values must be non-negative")

    slope, r2 = _linear_fit(depths_arr, gr_arr)
    residuals = gr_arr - (slope * depths_arr + (gr_arr.mean() - slope * depths_arr.mean()))
    roughness = float(np.std(residuals))
    mean_api = float(gr_arr.mean())

    # Try to see whether a two-piece fit substantially beats the single line.
    mid = len(depths_arr) // 2
    slope_a, r2_a = _linear_fit(depths_arr[:mid], gr_arr[:mid])
    slope_b, r2_b = _linear_fit(depths_arr[mid:], gr_arr[mid:])
    symmetrical = (
        r2 < symmetry_r2_threshold
        and r2_a + r2_b > 2 * r2
        and slope_a * slope_b < 0
        and max(abs(slope_a), abs(slope_b)) > slope_threshold_api_per_ft
    )

    if symmetrical:
        name = "symmetrical"
    elif r2 >= symmetry_r2_threshold and abs(slope) >= slope_threshold_api_per_ft:
        name = "bell" if slope > 0 else "funnel"
    elif roughness >= roughness_threshold_api:
        name = "serrated"
    else:
        name = "cylindrical"

    return MotifResult(
        name=name,
        slope_api_per_ft=slope,
        trend_r2=r2,
        roughness=roughness,
        mean_api=mean_api,
    )
