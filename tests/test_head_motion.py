import numpy as np

from portraits.head_motion_pilot import EYES, eye_pose_targets


def fixture():
    landmarks = np.vstack([np.vstack(list(eye.values())) for eye in EYES.values()])
    points = np.unique(landmarks, axis=0)
    controls = np.arange(len(points))
    indices = {}
    for name, eye in EYES.items():
        indices[name] = {key: np.array([np.argmin(np.linalg.norm(points-q, axis=1)) for q in value])
                         for key, value in eye.items()}
    return points, controls, indices


def test_eye_controls_are_independent_and_neutral_is_identity():
    points, controls, indices = fixture()
    neutral = eye_pose_targets(points, controls, indices, points[controls])
    np.testing.assert_array_equal(neutral, points)
    gaze = eye_pose_targets(points, controls, indices, points[controls], gaze=(-1., 0.))
    blink = eye_pose_targets(points, controls, indices, points[controls], blink=.2)
    assert not np.array_equal(gaze, points)
    assert not np.array_equal(blink, points)
    for name in EYES:
        corners = indices[name]["corners"]
        np.testing.assert_array_equal(gaze[corners], points[corners])
        assert np.linalg.norm(gaze[indices[name]["iris"]]-points[indices[name]["iris"]]) > 0


def test_eye_controls_reject_unbounded_gaze_and_blink():
    points, controls, indices = fixture()
    with np.testing.assert_raises(ValueError):
        eye_pose_targets(points, controls, indices, points[controls], gaze=(2.6, 0.))
    with np.testing.assert_raises(ValueError):
        eye_pose_targets(points, controls, indices, points[controls], blink=.31)
