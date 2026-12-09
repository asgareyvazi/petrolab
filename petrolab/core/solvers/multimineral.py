"""Constrained multimineral least-squares solver."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class MultimineralResult:
    """Solver result for constrained mineral fractions."""

    fractions: dict[str, float]
    predicted_logs: np.ndarray
    residuals: np.ndarray
    rmse: float
    success: bool
    message: str


def solve_multimineral(
    response_matrix: list[list[float]] | np.ndarray,
    observed_logs: list[float] | np.ndarray,
    mineral_names: list[str] | None = None,
    weights: list[float] | np.ndarray | None = None,
) -> MultimineralResult:
    """Solve mineral fractions with bounds 0..1 and sum(fractions)=1.

    `response_matrix` shape is `(n_logs, n_minerals)`. Each column is one
    mineral/fluid response vector. `observed_logs` length is `n_logs`.
    """
    matrix = np.asarray(response_matrix, dtype=float)
    observed = np.asarray(observed_logs, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("response_matrix must be two-dimensional")
    n_logs, n_minerals = matrix.shape
    if observed.shape != (n_logs,):
        raise ValueError("observed_logs length must equal number of response rows")
    if n_minerals < 2:
        raise ValueError("at least two minerals are required")
    if mineral_names is None:
        names = [f"mineral_{idx + 1}" for idx in range(n_minerals)]
    else:
        if len(mineral_names) != n_minerals:
            raise ValueError("mineral_names length must equal number of response columns")
        names = mineral_names
    if weights is None:
        w = np.ones(n_logs)
    else:
        w = np.asarray(weights, dtype=float)
        if w.shape != (n_logs,):
            raise ValueError("weights length must equal number of response rows")
        if np.any(w <= 0):
            raise ValueError("weights must be positive")

    def objective(fractions: np.ndarray) -> float:
        residual = (matrix @ fractions - observed) * w
        return float(residual @ residual)

    x0 = np.full(n_minerals, 1.0 / n_minerals)
    constraints = ({"type": "eq", "fun": lambda x: np.sum(x) - 1.0},)
    bounds = [(0.0, 1.0)] * n_minerals
    result = minimize(objective, x0, method="SLSQP", bounds=bounds, constraints=constraints)
    fractions = np.clip(result.x, 0.0, 1.0)
    total = fractions.sum()
    if total > 0:
        fractions = fractions / total
    predicted = matrix @ fractions
    residuals = predicted - observed
    rmse = float(np.sqrt(np.mean((residuals * w) ** 2)))
    return MultimineralResult(
        fractions={name: float(value) for name, value in zip(names, fractions)},
        predicted_logs=predicted,
        residuals=residuals,
        rmse=rmse,
        success=bool(result.success),
        message=str(result.message),
    )
