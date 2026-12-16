import numpy as np
import pytest

from portraits.speech_motion import (blink_times, envelope_pauses, follow_mouth, loudness_envelope, motion_controls,
                                     pitch_track, prominent_syllables, speech_pauses)

RATE, FPS = 16000, 25


def voiced(seconds, hz, level=.5):
    t = np.arange(int(seconds * RATE)) / RATE
    return level * (np.sin(2 * np.pi * hz * t) + .5 * np.sin(4 * np.pi * hz * t) + .3 * np.sin(6 * np.pi * hz * t))


def clip():
    """Two spoken phrases with a pause between them and silence at both ends; the second phrase is higher and louder."""
    rng = np.random.default_rng(0)
    parts = [np.zeros(int(.5 * RATE)), voiced(1.5, 180., .3), np.zeros(int(.7 * RATE)), voiced(.6, 180., .3), voiced(.4, 240., .8),
             voiced(.5, 180., .3), np.zeros(int(.8 * RATE))]
    audio = np.concatenate(parts) + rng.normal(0, 1e-3, sum(map(len, parts)))
    phones = [dict(start=0., end=.5, label="sil"), dict(start=.5, end=1.2, label="AH0"), dict(start=1.2, end=2., label="AH0"),
              dict(start=2., end=2.7, label="sil"), dict(start=2.7, end=3.3, label="IH0"), dict(start=3.3, end=3.7, label="AY1"),
              dict(start=3.7, end=4.2, label="AH0"), dict(start=4.2, end=5., label="sil")]
    words = [dict(start=.5, end=2., label="one"), dict(start=2.7, end=4.2, label="two")]
    return audio, phones, words


def test_loudness_and_pitch_follow_the_audio():
    audio, _, _ = clip()
    times = (np.arange(125) + .5) / FPS
    loudness = loudness_envelope(audio, RATE, times)
    assert loudness[times < .4].max() < .05 and loudness[(times > 2.15) & (times < 2.55)].max() < .05
    assert loudness[(times > 3.35) & (times < 3.65)].min() > loudness[(times > .7) & (times < 1.8)].max()
    pitch, is_voiced = pitch_track(audio, RATE, times)
    assert is_voiced[(times > .7) & (times < 1.8)].all() and not is_voiced[times < .35].any()
    step = np.median(pitch[(times > 3.4) & (times < 3.6)]) - np.median(pitch[(times > .8) & (times < 1.8)])
    assert step == pytest.approx(12 * np.log2(240 / 180), abs=.6)


def test_pauses_from_alignment_and_from_envelope_agree():
    audio, phones, _ = clip()
    assert speech_pauses(phones, 5.) == [(0., .5), (2., 2.7), (4.2, 5.)]
    times = (np.arange(125) + .5) / FPS
    found = envelope_pauses(loudness_envelope(audio, RATE, times), times)
    assert len(found) == 3
    assert found[1][0] == pytest.approx(2., abs=.12) and found[1][1] == pytest.approx(2.7, abs=.12)


def test_controls_are_deterministic_bounded_and_rest_in_silence():
    audio, phones, words = clip()
    a = motion_controls(audio, RATE, FPS, phones, words, seed=3)
    b = motion_controls(audio, RATE, FPS, phones, words, seed=3)
    c = motion_controls(audio, RATE, FPS, phones, words, seed=4)
    for name in ("head_roll", "head_dx", "head_dy", "brow", "blink", "gaze_x", "gaze_y"):
        np.testing.assert_array_equal(a[name], b[name])
        assert np.isfinite(a[name]).all() and np.abs(a[name]).max() <= 1
    assert any(not np.array_equal(a[name], c[name]) for name in ("head_roll", "blink", "gaze_x"))
    assert a["events"] == b["events"] and a["events"]["source"] == "alignment"
    for name in ("head_roll", "head_dx", "head_dy", "brow", "gaze_x", "gaze_y"):     # exact rest at both ends
        assert abs(a[name][0]) < 1e-3 and abs(a[name][-1]) < 1e-3
    t = a["time_seconds"]
    assert np.abs(a["head_roll"]).max() > .2                                        # the head does move while speaking
    assert np.abs(a["head_roll"][t > 4.9]).max() < .05 * np.abs(a["head_roll"]).max() + 1e-3
    assert a["brow"][(t > 2.2) & (t < 2.5)].max() < .05 and a["emphasis"][(t > 2.2) & (t < 2.5)].max() < .05


def test_motion_is_smooth_between_frames():
    audio, phones, words = clip()
    curves = motion_controls(audio, RATE, FPS, phones, words, seed=1)
    for name, limit in (("head_roll", .12), ("head_dx", .12), ("head_dy", .25), ("brow", .3)):
        assert np.abs(np.diff(curves[name])).max() < limit, name      # no popping: small change per 40 ms frame
    blink = curves["blink"]
    assert blink.max() > .8 and np.abs(np.diff(blink)).max() < .75    # a blink closes over at least two frames


def test_nod_and_brow_follow_the_stressed_syllable():
    audio, phones, words = clip()
    curves = motion_controls(audio, RATE, FPS, phones, words, seed=2)
    t = curves["time_seconds"]
    assert curves["events"]["head_accents"] == [[pytest.approx(3.5), 1.0]]
    assert abs(t[np.argmax(curves["emphasis"])] - 3.5) < .1
    assert abs(t[np.argmax(curves["brow"])] - 3.5) < .25
    near, far = (t > 3.3) & (t < 3.8), (t > .8) & (t < 1.8)
    assert curves["head_dy"][near].max() - np.median(curves["head_dy"][near | far]) > .3


def test_blinks_prefer_pauses_and_are_not_periodic():
    rng = np.random.default_rng(5)
    pauses = [(0., .5), (4., 4.6), (9., 9.4), (15.2, 15.8), (30., 31.)]
    onsets = blink_times(pauses, 30., 31., rng)
    gaps = np.diff(onsets)
    assert gaps.min() >= .9 and gaps.max() <= 6.2
    assert np.std(gaps) > .3                                           # varied spacing, unlike a fixed period
    hits = sum(any(start <= o <= start + .2 for o in onsets) for start, _ in pauses[1:4])
    assert hits >= 2
    audio, phones, words = clip()
    curves = motion_controls(audio, RATE, FPS, phones, words, seed=3)
    for glance in curves["events"]["glances"]:                         # glances start in a pause and end
        assert any(start <= glance["leave"] <= end for start, end in curves["events"]["pauses"])
        assert glance["back"] > glance["leave"]
    assert np.abs(curves["gaze_x"][-3:]).max() < 1e-6                  # the eyes settle back


def test_unaligned_audio_uses_the_envelope_and_helpers_behave():
    audio, _, _ = clip()
    curves = motion_controls(audio, RATE, FPS, phones=None, seed=1)
    assert curves["events"]["source"] == "loudness envelope" and len(curves["events"]["pauses"]) == 3
    assert curves["events"]["stressed_syllables"]
    kept = prominent_syllables([(1., .9), (1.2, 1.), (1.5, .6), (2.4, .7), (3., .2)])
    assert kept == [(1.2, 1.), (2.4, .7)]
    opening = np.r_[np.zeros(10), np.ones(10), np.zeros(10)]
    jaw, cheek = follow_mouth(opening, np.zeros(30), FPS)
    assert jaw.max() <= 1 and np.argmax(jaw > .5) >= 10 and cheek.min() < 0 and abs(jaw[0]) < 1e-6


def test_face_fields_leave_eye_corners_fixed_and_move_the_iris_as_one_piece():
    from portraits.expressive_render import FaceFields
    from portraits.head_motion_pilot import EYES
    landmarks = np.vstack([np.vstack(list(eye.values())) for eye in EYES.values()])
    grid = np.array([(x, y) for y in np.arange(150., 240., 3.) for x in np.arange(120., 230., 3.)])
    points = np.vstack([landmarks, grid])
    fields = FaceFields(points, EYES)
    np.testing.assert_array_equal(fields.displacement(), 0)
    moved = fields.displacement(brow=1., blink=1., gaze=(1., .5), cheek=1.)
    corners = np.vstack([eye["corners"] for eye in EYES.values()])
    ids = [int(np.argmin(np.linalg.norm(points - c, axis=1))) for c in corners]
    assert np.abs(moved[ids]).max() < 1e-6
    gaze = fields.displacement(gaze=(1., 0.))
    for eye in EYES.values():
        iris = [int(np.argmin(np.linalg.norm(points - q, axis=1))) for q in eye["iris"]]
        assert np.ptp(gaze[iris], axis=0).max() < .12 * np.linalg.norm(gaze[iris].mean(0))   # rigid shift: no stretched iris
        assert .5 < np.linalg.norm(gaze[iris].mean(0)) < 1.6                                 # about one pixel
    blink = fields.displacement(blink=1.)
    for eye in EYES.values():
        upper = [int(np.argmin(np.linalg.norm(points - q, axis=1))) for q in eye["upper"][1:3]]
        lower = [int(np.argmin(np.linalg.norm(points - q, axis=1))) for q in eye["lower"][1:3]]
        assert blink[upper, 1].mean() > 1. and blink[upper, 1].mean() > 2 * abs(blink[lower, 1].mean())  # the upper lid does the travel
    assert np.abs(fields.displacement(brow=1.)).max() < 2.5 and fields.displacement(brow=1.)[:, 1].min() < -1.
    with pytest.raises(ValueError):
        fields.displacement(blink=1.2)
