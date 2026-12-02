import numpy as np
from portraits.video_motion import normalize_tracks, control_points


def test_video_normalization_removes_similarity_motion():
    rng = np.random.default_rng(97)
    reference = rng.normal(size=(68, 2))*20+200
    reference[60] = [170, 220]
    reference[64] = [230, 220]
    theta = .1
    rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    sequence = np.array([reference]*4+[reference@rotation*1.1+20]*4)
    displacement, _, _ = normalize_tracks(sequence, np.arange(8) < 4)
    assert np.max(abs(displacement)) < 1e-12


def test_video_interpolation_preserves_observed_corners():
    points = np.arange(136).reshape(1, 68, 2)
    controls = control_points(points)
    assert controls.shape == (1, 32, 2)
    np.testing.assert_array_equal(controls[0, 0], points[0, 60])
    np.testing.assert_array_equal(controls[0, 6], points[0, 64])
    np.testing.assert_array_equal(controls[0, 18], points[0, 48])
    np.testing.assert_array_equal(controls[0, 24], points[0, 54])
