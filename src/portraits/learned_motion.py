"""From-scratch contextual ridge regression; no pretrained motion weights.

Prepared clips contain frame timestamps, measured normalized mouth controls, and
aligned phones. Whole speakers are held out. Synthetic fixtures are tests only.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve

from .align import PHONE_GROUPS, validate_intervals
from .io import digest, save_json

PHONES = ['SIL'] + sorted(set.union(*PHONE_GROUPS.values()) - {'', 'sil', 'sp', '<eps>'})


def phone_name(label):
    label = label.rstrip('012')
    if label in ('', 'sil', 'sp', '<eps>'):
        return 'SIL'
    if label not in PHONES:
        raise ValueError(f'Unknown phone {label!r}')
    return label


def features(phones, times, contextual=True):
    times = np.asarray(times, dtype=float)
    if not phones or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError('Require ordered finite timestamps and phone intervals')
    duration = phones[-1]['end']
    phones = validate_intervals(phones, duration, fill_gaps=True)
    if np.any(times < 0) or np.any(times > duration + 1e-6):
        raise ValueError('Frame outside aligned duration')
    starts = np.array([p['start'] for p in phones])
    ends = np.array([p['end'] for p in phones])
    ids = np.minimum(np.searchsorted(ends, times, side='right'), len(phones)-1)
    labels = np.array([PHONES.index(phone_name(p['label'])) for p in phones])
    hot = np.eye(len(PHONES))
    current = hot[labels[ids]]
    if not contextual:
        return current
    phase = np.clip((times-starts[ids])/(ends[ids]-starts[ids]), 0, 1)
    # Phone-specific phase curves and neighboring-phone interactions let the
    # same phoneme have different mouth trajectories in different contexts.
    previous = hot[labels[np.maximum(ids-1, 0)]]
    following = hot[labels[np.minimum(ids+1, len(phones)-1)]]
    previous[ids == 0] = hot[0]
    following[ids == len(phones)-1] = hot[0]
    duration_feature = np.log(np.maximum(ends[ids]-starts[ids], .001))
    return np.column_stack([current, current*phase[:, None],
                            current*(phase**2)[:, None],
                            current*duration_feature[:, None],
                            previous*(1-phase)[:, None], following*phase[:, None]])


def fit_ridge(x, y, alpha):
    if alpha <= 0 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Finite data and positive regularization required')
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale = np.maximum(scale, 1e-8)
    z = (x-mean)/scale
    center = y.mean(axis=0)
    # Normalize by sample count so alpha is independent of corpus duration.
    coef = solve(z.T@z/len(z) + alpha*np.eye(z.shape[1]),
                 z.T@(y-center)/len(z), assume_a='pos')
    return dict(mean=mean, scale=scale, center=center, coef=coef)


def predict(model, x):
    return (x-model['mean'])/model['scale']@model['coef']+model['center']


def normalize_motion(vertices, neutral, indices, stable_ids, up_hint):
    """Rigid-align to neutral, project in mouth basis, normalize by rest width.

    indices: the same 32 semantic controls as our portrait, including jaw and
    outer rims. They must be inspected on the dataset topology, never guessed.
    up_hint: vector pointing from chin toward forehead in the neutral mesh.
    """
    vertices, neutral = np.asarray(vertices), np.asarray(neutral)
    indices, stable_ids = np.asarray(indices), np.asarray(stable_ids)
    if (vertices.ndim != 3 or vertices.shape[1:] != neutral.shape or
            neutral.shape[1] != 3 or indices.shape != (32,) or len(stable_ids) < 4 or
            len(np.unique(indices)) != 32 or len(np.unique(stable_ids)) != len(stable_ids) or
            indices.dtype.kind not in 'iu' or stable_ids.dtype.kind not in 'iu' or
            min(indices.min(), stable_ids.min()) < 0 or
            max(indices.max(), stable_ids.max()) >= len(neutral) or
            not np.isfinite(vertices).all() or not np.isfinite(neutral).all()):
        raise ValueError('Invalid measured geometry or landmark mapping')
    reference = neutral[stable_ids]
    reference_center = reference.mean(axis=0)
    reference = reference-reference_center
    if np.linalg.matrix_rank(reference) < 2:
        raise ValueError('Stable alignment points must not be collinear')
    controls = neutral[indices]
    left, right = controls[[0, 7]].mean(axis=0), controls[[6, 13]].mean(axis=0)
    width = np.linalg.norm(right-left)
    if width < 1e-8:
        raise ValueError('Degenerate mouth width')
    tangent = (right-left)/width
    down = -np.asarray(up_hint, dtype=float)
    down -= tangent*np.dot(down, tangent)
    if np.linalg.norm(down) < 1e-8:
        raise ValueError('Up hint parallel to mouth')
    down /= np.linalg.norm(down)
    basis = np.stack([tangent, down], axis=1)
    local_neutral = (controls-(left+right)/2)@basis/width
    result = []
    for frame in vertices:
        observed = frame[stable_ids]
        center = observed.mean(axis=0)
        u, _, vt = np.linalg.svd((observed-center).T@reference)
        correction = np.eye(3)
        correction[-1, -1] = np.linalg.det(u@vt)
        rotation = u@correction@vt
        aligned = (frame[indices]-center)@rotation+reference_center
        result.append((aligned-(left+right)/2)@basis/width-local_neutral)
    return np.asarray(result)


def retarget(displacements, controls):
    left, right = controls[[0, 7]].mean(axis=0), controls[[6, 13]].mean(axis=0)
    width = np.linalg.norm(right-left)
    tangent = (right-left)/width
    basis = np.stack([tangent, [-tangent[1], tangent[0]]], axis=1)
    return controls + np.asarray(displacements).reshape(-1, 32, 2)@basis.T*width


def load_corpus(manifest_path):
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('target_source') not in ('measured_geometry', 'video_tracked_landmarks'):
        raise ValueError('Training requires measured geometry, not generated poses')
    if manifest['target_source'] == 'video_tracked_landmarks' and not manifest.get('annotation_provenance'):
        raise ValueError('Video-derived targets must disclose tracker provenance')
    records = manifest['clips']
    seen, speakers, loaded = set(), {}, []
    hashes = {}
    for row in records:
        if row['id'] in seen or row['split'] not in ('train', 'validation', 'test'):
            raise ValueError('Duplicate clip or invalid split')
        seen.add(row['id'])
        speaker, split = row['speaker'], row['split']
        if speaker in speakers and speakers[speaker] != split:
            raise ValueError('Speaker leakage across splits')
        speakers[speaker] = split
        path = manifest_path.parent/row['path']
        actual = digest(path)
        if actual != row['sha256'] or actual in hashes:
            raise ValueError('Hash mismatch or duplicated motion file')
        hashes[actual] = row['id']
        with np.load(path, allow_pickle=False) as data:
            times, y = data['timestamps'], data['displacements']
        if y.shape != (len(times), 32, 2) or len(times) < 4 or not np.isfinite(y).all():
            raise ValueError('Expected finite [frames,32,2] measured targets')
        loaded.append(dict(row, times=times, y=y.reshape(len(times), -1),
                           x=features(row['phones'], times),
                           baseline_x=features(row['phones'], times, False)))
    if set(speakers.values()) != {'train', 'validation', 'test'}:
        raise ValueError('Require nonempty speaker-disjoint train/validation/test')
    return manifest, loaded


def score(clips, model, key='x'):
    rows = []
    for clip in clips:
        prediction = predict(model, clip[key])
        error = prediction-clip['y']
        dt = np.diff(clip['times'])[:, None]
        velocity_error = np.diff(error, axis=0)/dt
        rows.append(dict(id=clip['id'], rmse=float(np.sqrt(np.mean(error**2))),
                         velocity_rmse=float(np.sqrt(np.mean(velocity_error**2)))))
    return dict(macro_clip_rmse=float(np.mean([r['rmse'] for r in rows])),
                macro_clip_velocity_rmse=float(np.mean([r['velocity_rmse'] for r in rows])), clips=rows)


def train(manifest_path, output):
    manifest, clips = load_corpus(manifest_path)
    groups = {split: [c for c in clips if c['split'] == split]
              for split in ('train', 'validation', 'test')}
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    reports, selected = {}, {}
    for name, key in [('phone_only', 'baseline_x'), ('contextual', 'x')]:
        x = np.concatenate([c[key] for c in groups['train']])
        y = np.concatenate([c['y'] for c in groups['train']])
        candidates = []
        for alpha in (.0001, .001, .01, .1, 1.):
            model = fit_ridge(x, y, alpha)
            metric = score(groups['validation'], model, key)['macro_clip_rmse']
            candidates.append((metric, alpha, model))
        _, alpha, model = min(candidates, key=lambda c: c[0])
        selected[name] = model
        reports[name] = dict(alpha=alpha,
            validation_candidates=[dict(alpha=a, rmse=m) for m, a, _ in candidates],
            test=score(groups['test'], model, key))
    report = dict(status='data_evaluation', target_source=manifest['target_source'],
        annotation_provenance=manifest.get('annotation_provenance'), manifest_sha256=digest(manifest_path),
        model='ridge regression fitted from scratch; no pretrained weights',
        units='neutral-mouth-width units; velocity per second',
        split_policy='whole speakers; regularization chosen on validation only',
        counts={s: len(c) for s, c in groups.items()}, models=reports,
        visual_acceptance='pending; numeric error does not establish natural speech',
        timing_accuracy='unmeasured without independent timing reference',
        generalization='held-out speakers; sentences may overlap unless manifest separates them')
    output.mkdir(parents=True)
    for name, model in selected.items():
        np.savez(output/f'{name}.npz', **model, phones=np.array(PHONES))
    save_json(output/'evaluation.json', report)
    save_json(output/'corpus_manifest.json', manifest)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(train(args.manifest, args.output), indent=2))


if __name__ == '__main__':
    main()
