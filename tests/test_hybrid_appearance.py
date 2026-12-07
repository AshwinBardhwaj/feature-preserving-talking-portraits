import numpy as np
import pytest

from portraits.hybrid_appearance import (
    apply_residual,
    autoregressive_residual,
    diffuse_residual,
    mesh_strain_field,
)


P = np.array([[0., 0.], [8., 0.], [8., 8.], [0., 8.], [4., 4.]])
T = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])


def test_neutral_mesh_produces_zero_appearance_residual():
    residual = mesh_strain_field(P, P, T, (9, 9))
    np.testing.assert_array_equal(residual, 0)
    np.testing.assert_array_equal(diffuse_residual(residual), 0)


def test_strain_residual_rejects_foldover_and_is_bounded():
    stretched = P.copy()
    stretched[4, 1] += 2
    residual = mesh_strain_field(P, stretched, T, (9, 9), limit=0.08)
    assert np.max(np.abs(residual)) <= 0.08 + 1e-6
    folded = P.copy()
    folded[4] = [-1, -1]
    with pytest.raises(ValueError, match="positive"):
        mesh_strain_field(P, folded, T, (9, 9))


def test_autoregressive_residual_is_bounded_and_stateless_from_pixels():
    first = np.ones((3, 3), dtype=np.float32)
    second = np.zeros_like(first)
    np.testing.assert_array_equal(autoregressive_residual(first, None), first)
    np.testing.assert_allclose(autoregressive_residual(second, first, .75), .75)
    with pytest.raises(ValueError):
        autoregressive_residual(second, np.ones((2, 2)))


def test_feature_protection_keeps_masked_pixels_exact():
    image = np.full((5, 5, 3), 100, dtype=np.uint8)
    residual = np.ones((5, 5), dtype=np.float32)
    protected = np.zeros((5, 5), dtype=np.float32)
    protected[2, 2] = 1
    result = apply_residual(image, residual, strength=.5, protected=protected)
    np.testing.assert_array_equal(result[2, 2], image[2, 2])
    assert np.all(result[0, 0] > image[0, 0])
