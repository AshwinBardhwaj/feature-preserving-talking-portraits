import numpy as np
import pytest

from portraits.stroke_metrics import (best_fit_rotation, flow_jacobian, perpendicular, rotation_degrees,
                                      stroke_measures, summarize, weighted_quantile)

RNG = np.random.default_rng(3)
T = np.array([np.cos(.7), np.sin(.7)])
N = perpendicular(T)


def rot(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def test_rigid_motion_scores_zero_once_rotation_removed():
    for deg in (-6, 2.5, 30, 170):
        m = stroke_measures(rot(deg), T, rotation=rot(deg))
        for value in m.values():
            assert abs(float(value)) < 1e-9
        # Without removing the intended rotation only the angle term sees it.
        raw = stroke_measures(rot(deg), T)
        assert abs(raw["tangential_stretch"]) < 1e-12 and raw["shear_deg"] < 1e-9
        assert np.isclose(raw["angle_change_deg"], abs(deg))


def test_stretch_along_stroke_is_isolated():
    j = np.eye(2) + .2 * np.outer(T, T)
    m = stroke_measures(rot(15) @ j, T, rotation=rot(15))
    assert np.isclose(m["tangential_stretch"], .2)
    assert m["shear_deg"] < 1e-9 and m["angle_change_deg"] < 1e-9
    # Stretch across the stroke leaves every stroke measure at zero.
    m = stroke_measures(np.eye(2) + .3 * np.outer(N, N), T)
    assert all(abs(float(v)) < 1e-9 for v in m.values())


def test_known_shears():
    k = .25
    # Stroke tilts toward its normal: shear and angle change both atan(k).
    m = stroke_measures(np.eye(2) + k * np.outer(N, T), T)
    assert np.isclose(m["shear_deg"], np.degrees(np.arctan(k)))
    assert np.isclose(m["angle_change_deg"], np.degrees(np.arctan(k)))
    assert np.isclose(m["tangential_stretch"], np.hypot(1, k) - 1)
    # Normal tilts toward the stroke: shear only; stroke keeps length and angle.
    m = stroke_measures(np.eye(2) + k * np.outer(T, N), T)
    assert np.isclose(m["shear_deg"], np.degrees(np.arctan(k)))
    assert m["angle_change_deg"] < 1e-9 and abs(m["tangential_stretch"]) < 1e-12


def test_procrustes_recovers_head_roll_and_flow_jacobian():
    yy, xx = np.mgrid[:40, :50].astype(float)
    pts = np.stack([xx, yy], -1)
    r = rot(4.0)
    moved = (pts - 20) @ r.T + 20 + np.array([3., -2.])
    est = best_fit_rotation(pts, moved + RNG.normal(0, .01, moved.shape), RNG.random(pts.shape[:2]) + .1)
    assert abs(rotation_degrees(est) - 4.0) < .01
    j = flow_jacobian(moved - pts)
    np.testing.assert_allclose(j[5:-5, 5:-5], np.broadcast_to(r, j[5:-5, 5:-5].shape), atol=1e-9)
    m = stroke_measures(j, T, rotation=est)
    assert np.abs(m["angle_change_deg"]).max() < .02 and m["shear_deg"].max() < 1e-6


def test_weighted_summaries_and_validation():
    assert np.isclose(weighted_quantile([1, 2, 3], [1, 1, 1], .5), 2)
    assert weighted_quantile([0, 10], [1, 0], .95) == 0
    s = summarize(np.array([-3., 4.]), np.array([1., 1.]))
    assert np.isclose(s["rms"], np.sqrt(12.5)) and 3 <= s["median"] <= 4
    with pytest.raises(ValueError):
        best_fit_rotation(np.zeros((3, 2)), np.zeros((3, 2)), np.zeros(3))
