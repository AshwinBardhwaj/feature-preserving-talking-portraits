"""Directional texture-distortion measures relative to source stroke tangents.

Given a local deformation Jacobian ``J`` (rest/source -> deformed frame) and a
unit source stroke tangent ``t`` with normal ``n = perp(t)``:

* tangential stretch   ``||J t|| - 1``
  Stroke lengthening (+) or shortening (-). Invariant to rigid motion.
* cross-axis shear     ``asin(|cos angle(J t, J n)|)`` in degrees
  How far the stroke axis and its normal are from staying perpendicular.
  This is local shear of the stroke frame. It is invariant to rigid motion
  without any rotation removal, because a rotation preserves angles.
* stroke angle change  ``|angle(R^T J t, t)|`` in degrees
  Rotation of the stroke relative to the intended rigid motion ``R`` (for
  example the head roll, estimated per region with :func:`best_fit_rotation`).
  It is a rigid-invariant form of the ``|n^T J t|`` cross-axis component,
  since ``n^T R^T J t = ||J t|| sin(angle)``.

All three are zero for any rotation plus translation (once ``R`` is removed
for the angle). They are geometric proxies, not perceptual scores.
"""
from __future__ import annotations

import numpy as np


def perpendicular(t: np.ndarray) -> np.ndarray:
    return np.stack([-t[..., 1], t[..., 0]], axis=-1)


def _unit(t: np.ndarray) -> np.ndarray:
    t = np.asarray(t, dtype=float)
    return t / np.maximum(np.linalg.norm(t, axis=-1, keepdims=True), 1e-12)


def best_fit_rotation(rest: np.ndarray, deformed: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Weighted 2-D Procrustes rotation ``R`` (no reflection, no scale) with deformed ~ R rest + c."""
    rest = np.asarray(rest, dtype=float).reshape(-1, 2)
    deformed = np.asarray(deformed, dtype=float).reshape(-1, 2)
    w = np.ones(len(rest)) if weights is None else np.asarray(weights, dtype=float).reshape(-1)
    if rest.shape != deformed.shape or len(w) != len(rest) or w.sum() <= 0:
        raise ValueError("Matching points and positive total weight required")
    w = w / w.sum()
    rc = rest - w @ rest
    dc = deformed - w @ deformed
    cov = (dc * w[:, None]).T @ rc
    u, _, vt = np.linalg.svd(cov)
    return u @ np.diag([1.0, np.sign(np.linalg.det(u @ vt)) or 1.0]) @ vt


def rotation_degrees(r: np.ndarray) -> float:
    return float(np.degrees(np.arctan2(r[1, 0], r[0, 0])))


def stroke_measures(j: np.ndarray, t: np.ndarray, rotation: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Per-sample tangential stretch, cross-axis shear (deg), and stroke angle change (deg)."""
    j = np.asarray(j, dtype=float)
    t = np.broadcast_to(_unit(t), j.shape[:-1])
    n = perpendicular(t)
    jt = np.einsum("...ij,...j->...i", j, t)
    jn = np.einsum("...ij,...j->...i", j, n)
    lt = np.linalg.norm(jt, axis=-1)
    ln = np.linalg.norm(jn, axis=-1)
    cos = np.einsum("...i,...i->...", jt, jn) / np.maximum(lt * ln, 1e-12)
    shear = np.degrees(np.arcsin(np.clip(np.abs(cos), 0, 1)))
    r = np.eye(2) if rotation is None else np.asarray(rotation, dtype=float)
    u = np.einsum("ji,...j->...i", r, jt)  # R^T J t
    angle = np.degrees(np.arctan2(t[..., 0] * u[..., 1] - t[..., 1] * u[..., 0],
                                  np.einsum("...i,...i->...", t, u)))
    return dict(tangential_stretch=lt - 1, shear_deg=shear, angle_change_deg=np.abs(angle))


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    values = np.asarray(values, dtype=float).ravel()
    weights = np.asarray(weights, dtype=float).ravel()
    keep = weights > 0
    values, weights = values[keep], weights[keep]
    if not len(values):
        raise ValueError("No positively weighted samples")
    order = np.argsort(values)
    values, weights = values[order], weights[order]
    cdf = (np.cumsum(weights) - weights / 2) / weights.sum()
    return float(np.interp(q, cdf, values))


def summarize(values: np.ndarray, weights: np.ndarray) -> dict[str, float]:
    """Weighted median and 95th percentile of |value|, plus weighted RMS."""
    a = np.abs(np.asarray(values, dtype=float))
    w = np.asarray(weights, dtype=float)
    return dict(median=weighted_quantile(a, w, .5), p95=weighted_quantile(a, w, .95),
                rms=float(np.sqrt(np.average(a ** 2, weights=w))))


def flow_jacobian(flow: np.ndarray) -> np.ndarray:
    """Jacobian of x -> x + flow(x) for an (H, W, 2) dense flow in pixel units."""
    dx_dy, dx_dx = np.gradient(flow[..., 0])
    dy_dy, dy_dx = np.gradient(flow[..., 1])
    j = np.empty((*flow.shape[:2], 2, 2), dtype=np.float64)
    j[..., 0, 0] = 1 + dx_dx
    j[..., 0, 1] = dx_dy
    j[..., 1, 0] = dy_dx
    j[..., 1, 1] = 1 + dy_dy
    return j
