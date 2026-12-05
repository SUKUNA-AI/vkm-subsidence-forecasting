"""FP64 sensitivity checks for an admitted fixed-support Maxwell subproblem."""

import numpy as np


def relative_column_residual(operator, solution, rhs):
    """Residual with each original right-hand side kept in its own scale."""
    defects = operator @ solution - rhs
    defect_norm = np.linalg.norm(defects, axis=0)
    rhs_norm = np.linalg.norm(rhs, axis=0)
    return defect_norm / np.where(rhs_norm > 0.0, rhs_norm, 1.0)


def solve_adjoint(transpose, solve, goal_rhs, *, tolerance, corrections=3):
    """Use the verified SPD factor and check the original transpose action."""
    answer = solve(goal_rhs)
    initial = relative_column_residual(transpose, answer, goal_rhs)
    current = initial.copy()

    for _ in range(corrections):
        active = np.flatnonzero(current > tolerance)
        if not active.size:
            break
        residual = goal_rhs[:, active] - transpose @ answer[:, active]
        change = solve(residual)
        projected = transpose @ change
        square = np.sum(projected * projected, axis=0)
        alpha = np.divide(
            np.sum(projected * residual, axis=0), square,
            out=np.zeros_like(square), where=square > 0.0,
        )
        for weights in (np.ones_like(alpha), alpha, alpha * 0.5):
            trial = answer[:, active] + change * weights
            defect = relative_column_residual(transpose, trial, goal_rhs[:, active])
            improved = defect < current[active]
            answer[:, active[improved]] = trial[:, improved]
            current[active[improved]] = defect[improved]

    return answer, initial, current


def maxwell_alpha_change(rate, base_dt, delta_dt):
    """Evaluate the change in 1/(1+rate*dt) without subtraction."""
    base = 1.0 + rate * base_dt
    shifted = 1.0 + rate * (base_dt + delta_dt)
    if rate < 0 or base_dt < 0 or base_dt + delta_dt < 0:
        raise ValueError("Maxwell kernel requires a nonnegative rate and interval")
    return -rate * delta_dt / (base * shifted)


def shifted_correction(matrix, memory, inverse, rhs, weight, *, tolerance, updates=6):
    """Solve a small time-weight change using the admitted base factor."""
    answer = inverse(rhs)
    for _ in range(updates + 1):
        residual = rhs - matrix @ answer - weight * (memory @ answer)
        defect = float(np.linalg.norm(residual) / np.linalg.norm(rhs))
        if defect <= tolerance:
            return answer, defect
        answer += inverse(residual)
    raise ArithmeticError(f"Shifted Maxwell correction residual {defect:.3e} exceeds bound")
