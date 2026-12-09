"""Minimum-curvature directional-survey calculations."""

from __future__ import annotations

import math
from dataclasses import dataclass

from petrolab.core.validation import require_finite


@dataclass(frozen=True)
class SurveyStation:
    """One directional-survey station."""

    md: float
    inclination_deg: float
    azimuth_deg: float


@dataclass(frozen=True)
class TrajectoryPoint:
    """Calculated wellbore position at a survey station."""

    md: float
    tvd: float
    north: float
    east: float


def min_curvature_step(
    md1: float,
    inc1_deg: float,
    az1_deg: float,
    md2: float,
    inc2_deg: float,
    az2_deg: float,
) -> tuple[float, float, float, float]:
    """Return `(d_tvd, d_north, d_east, dogleg_deg)` for one survey interval."""
    for value, name in (
        (md1, "md1"),
        (inc1_deg, "inc1_deg"),
        (az1_deg, "az1_deg"),
        (md2, "md2"),
        (inc2_deg, "inc2_deg"),
        (az2_deg, "az2_deg"),
    ):
        require_finite(value, name)
    if md2 < md1:
        raise ValueError("md2 must be greater than or equal to md1")

    inc1 = math.radians(inc1_deg)
    inc2 = math.radians(inc2_deg)
    az1 = math.radians(az1_deg)
    az2 = math.radians(az2_deg)
    delta_md = md2 - md1

    cos_dogleg = math.cos(inc2 - inc1) - math.sin(inc1) * math.sin(inc2) * (1.0 - math.cos(az2 - az1))
    dogleg = math.acos(max(-1.0, min(1.0, cos_dogleg)))
    ratio_factor = 1.0 if dogleg < 1e-12 else (2.0 / dogleg) * math.tan(dogleg / 2.0)

    d_tvd = 0.5 * delta_md * (math.cos(inc1) + math.cos(inc2)) * ratio_factor
    d_north = 0.5 * delta_md * (
        math.sin(inc1) * math.cos(az1) + math.sin(inc2) * math.cos(az2)
    ) * ratio_factor
    d_east = 0.5 * delta_md * (
        math.sin(inc1) * math.sin(az1) + math.sin(inc2) * math.sin(az2)
    ) * ratio_factor
    return d_tvd, d_north, d_east, math.degrees(dogleg)


def build_trajectory(stations: list[SurveyStation]) -> list[TrajectoryPoint]:
    """Build cumulative TVD/N/E positions for a list of survey stations."""
    if not stations:
        raise ValueError("stations must not be empty")
    trajectory = [TrajectoryPoint(md=stations[0].md, tvd=0.0, north=0.0, east=0.0)]
    tvd = north = east = 0.0
    for previous, current in zip(stations, stations[1:]):
        d_tvd, d_north, d_east, _dogleg = min_curvature_step(
            previous.md,
            previous.inclination_deg,
            previous.azimuth_deg,
            current.md,
            current.inclination_deg,
            current.azimuth_deg,
        )
        tvd += d_tvd
        north += d_north
        east += d_east
        trajectory.append(TrajectoryPoint(md=current.md, tvd=tvd, north=north, east=east))
    return trajectory
