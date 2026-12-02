import json
import numpy as np
import pytest

from portraits.io import digest
from portraits.learned_motion import (features, fit_ridge, predict, normalize_motion,
                                       load_corpus, retarget, train)


def test_context_changes_same_phone_and_rejects_unknown():
    phones = [dict(start=0., end=.1, label='B'), dict(start=.1, end=.3, label='AA1'),
              dict(start=.3, end=.4, label='M')]
    times = np.array([.12, .25])
    x = features(phones, times)
    assert not np.allclose(x[0], x[1])
    assert np.array_equal(features(phones, times, False)[0],
                          features(phones, times, False)[1])
    with pytest.raises(ValueError, match='Unknown'):
        features([dict(start=0, end=1, label='spn')], times)


def test_ridge_learns_without_pretrained_parameters():
    rng = np.random.default_rng(182)
    x, w = rng.normal(size=(150, 8)), rng.normal(size=(8, 4))
    model = fit_ridge(x[:100], x[:100]@w+2, 1e-7)
    assert np.max(abs(predict(model, x[100:])-(x[100:]@w+2))) < 1e-5


def test_rigid_motion_removed_and_lip_motion_retained():
    rng = np.random.default_rng(22)
    neutral = rng.normal(size=(40, 3))
    neutral[[0, 7]] = [-1, 0, 0]
    neutral[[6, 13]] = [1, 0, 0]
    angle = .6
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0],
                         [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    moved = neutral.copy()
    moved[3, 1] -= .2
    frames = np.array([neutral@rotation+[3, 4, 5], moved@rotation+[3, 4, 5]])
    result = normalize_motion(frames, neutral, np.arange(32), np.arange(32, 40), [0, 1, 0])
    assert np.max(abs(result[0])) < 1e-12
    assert result[1, 3, 1] == pytest.approx(.1)
    assert np.max(abs(np.delete(result[1], 3, axis=0))) < 1e-12


def test_retarget_zero_preserves_portrait():
    rng = np.random.default_rng(17)
    controls = rng.normal(size=(32, 2))
    result = retarget(np.zeros((2, 32, 2)), controls)
    np.testing.assert_allclose(result, np.broadcast_to(controls, (2, 32, 2)))


def test_corpus_rejects_synthetic_and_speaker_leakage(tmp_path):
    manifest = tmp_path/'manifest.json'
    manifest.write_text(json.dumps(dict(target_source='synthetic', clips=[])))
    with pytest.raises(ValueError, match='measured'):
        load_corpus(manifest)
    path = tmp_path/'a.npz'
    np.savez(path, timestamps=np.arange(4)/60, displacements=np.zeros((4, 32, 2)))
    row = dict(id='a', path='a.npz', sha256=digest(path), speaker='s1', split='train',
               phones=[dict(start=0, end=1, label='AA')])
    manifest.write_text(json.dumps(dict(target_source='measured_geometry',
        clips=[row, dict(row, id='b', split='test')])))
    with pytest.raises(ValueError, match='Speaker leakage'):
        load_corpus(manifest)


def test_test_targets_cannot_change_fitted_model(tmp_path):
    # Artificial arrays exercise plumbing only, never benchmark model accuracy.
    clips = []
    for i, split in enumerate(('train', 'validation', 'test')):
        times = (np.arange(20)+.5)/60
        values = np.zeros((20, 32, 2))
        values[:, :, 1] = np.sin(times[:, None]*5+i*.1)*.01
        path = tmp_path/f'{split}.npz'
        np.savez(path, timestamps=times, displacements=values)
        clips.append(dict(id=split, speaker=split, split=split, path=path.name,
                          sha256=digest(path), phones=[dict(start=0, end=1, label='AA')]))
    manifest = tmp_path/'manifest.json'
    manifest.write_text(json.dumps(dict(target_source='measured_geometry', clips=clips)))
    train(manifest, tmp_path/'run1')
    np.savez(tmp_path/'test.npz', timestamps=times, displacements=values+1)
    clips[-1]['sha256'] = digest(tmp_path/'test.npz')
    manifest.write_text(json.dumps(dict(target_source='measured_geometry', clips=clips)))
    train(manifest, tmp_path/'run2')
    for name in ('phone_only', 'contextual'):
        with np.load(tmp_path/'run1'/f'{name}.npz') as a, np.load(tmp_path/'run2'/f'{name}.npz') as b:
            np.testing.assert_array_equal(a['coef'], b['coef'])
