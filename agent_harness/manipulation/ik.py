"""Bounded, damped differential IK for a measured pose Jacobian."""

import numpy as np
from scipy.optimize import lsq_linear


def joint_target(jacobian, delta, measured, previous, max_change, lower, upper, *, damping=0.04):
    """Solve for absolute joint targets with per-update slew and position limits.

    The Jacobian and desired Cartesian delta use metres and radians. The
    linearization is at the measured joints, while the slew window is around
    the preceding command. These two may differ under lag or contact.
    """
    jac, task, q, prev, rate, lo, hi = [
        np.asarray(a, dtype=float)
        for a in (jacobian, delta, measured, previous, max_change, lower, upper)
    ]
    if (
        q.ndim != 1
        or not q.size
        or task.ndim != 1
        or not task.size
        or jac.shape != (task.size, q.size)
        or any(x.shape != q.shape for x in (prev, rate, lo, hi))
        or any(not np.isfinite(x).all() for x in (jac, task, q, prev, rate, lo, hi))
        or not np.isfinite(damping)
        or damping <= 0
        or np.any(rate <= 0)
        or np.any(lo >= hi)
    ):
        raise ValueError("invalid joint limits or task dimensions")
    low = np.maximum(lo, prev - rate)
    high = np.minimum(hi, prev + rate)
    if np.any(low >= high):
        raise ValueError("empty joint command window")
    # Preserve the nominal DLS direction and uniform cap before applying
    # constraints. Clipping one component can reverse the desired TCP motion.
    free = jac.T @ np.linalg.solve(jac @ jac.T + damping**2 * np.eye(task.size), task)
    scale = max(1.0, np.max(np.abs(free)) / 0.20)
    target = q + free / scale
    if np.all((target >= low) & (target <= high)):
        return target
    result = lsq_linear(
        np.vstack((jac, damping * np.eye(q.size))),
        np.r_[task / scale, np.zeros(q.size)],
        bounds=(low - q, high - q),
        method="bvls",
        max_iter=3 * q.size,
    )
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError("bounded joint allocation failed")
    return np.clip(q + result.x, low, high)
