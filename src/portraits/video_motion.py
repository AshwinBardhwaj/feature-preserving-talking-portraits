"""RAVDESS video-derived landmark pilot; tracker estimates are not ground truth."""
import argparse
import io
import json
from pathlib import Path
import zipfile
from contextlib import nullcontext

import numpy as np
import soundfile as sf

from .align import read_textgrid, validate_intervals
from .io import digest, save_json

STATEMENTS = {'01': 'KIDS ARE TALKING BY THE DOOR', '02': 'DOGS ARE SITTING BY THE DOOR'}
STABLE = [27, 28, 29, 30, 36, 39, 42, 45]


def read_tracks(raw):
    # Strip header spaces but preserve case: x/y are image pixels, X/Y/Z are
    # model-estimated 3D and deliberately not used in this 2D pilot.
    text = raw.decode('utf-8-sig')
    lines = text.splitlines()
    names = [x.strip() for x in lines[0].split(',')]
    values = np.loadtxt(io.StringIO('\n'.join(lines[1:])), delimiter=',')
    def col(name):
        return values[:, names.index(name)]
    points = np.stack([np.column_stack([col(f'{axis}_{i}') for i in range(68)])
                       for axis in ('x', 'y')], axis=-1)
    return col('timestamp'), col('confidence'), points


def control_points(points):
    """Interpolate eight inner-rim observations to our 14 inner controls.

    Extra points are interpolation, not additional observed landmarks. Jaw
    correspondences are approximate for the portrait's three-quarter view.
    """
    def sample(ids):
        p = points[:, ids]
        return np.stack([np.stack([np.interp(np.linspace(0, 1, 7),
            np.linspace(0, 1, len(ids)), frame[:, axis]) for axis in range(2)], axis=-1)
                         for frame in p])
    return np.concatenate([sample([60, 61, 62, 63, 64]),
                           sample([60, 67, 66, 65, 64]), points[:, [6, 8, 10, 12]],
                           sample([48, 49, 50, 51, 52, 53, 54]),
                           sample([48, 59, 58, 57, 56, 55, 54])], axis=1)


def normalize_tracks(points, neutral_frames):
    reference = np.median(points[neutral_frames], axis=0)
    center = reference[STABLE].mean(axis=0)
    ref = reference[STABLE]-center
    aligned = []
    for frame in points:
        origin = frame[STABLE].mean(axis=0)
        observed = frame[STABLE]-origin
        u, singular, vt = np.linalg.svd(observed.T@ref)
        sign = np.linalg.det(u@vt)
        correction = np.diag([1., sign])
        rotation = u@correction@vt
        scale = (singular*np.array([1., sign])).sum()/np.sum(observed**2)
        aligned.append((frame-origin)@rotation*scale+center)
    aligned = np.asarray(aligned)
    controls = control_points(aligned)
    neutral = np.median(controls[neutral_frames], axis=0)
    left, right = neutral[0], neutral[6]
    width = np.linalg.norm(right-left)
    if width < 5:
        raise ValueError('Mouth too small or degenerate')
    tangent = (right-left)/width
    basis = np.stack([tangent, [-tangent[1], tangent[0]]], axis=1)
    return (controls-neutral)@basis/width, controls, neutral


def select_audio(root):
    root = Path(root)
    corpus = root/'corpus'
    corpus.mkdir(exist_ok=False)
    selected = []
    with zipfile.ZipFile(root/'Audio_Speech_Actors_01-24.zip') as archive:
        for name in sorted(archive.namelist()):
            if not name.endswith('.wav') or '__MACOSX' in name:
                continue
            parts = Path(name).stem.split('-')
            if len(parts) != 7 or parts[2] != '01':  # all neutral speech, all actors
                continue
            actor = parts[-1]
            folder = corpus/actor
            folder.mkdir(exist_ok=True)
            path = folder/Path(name).name
            path.write_bytes(archive.read(name))
            path.with_suffix('.lab').write_text(STATEMENTS[parts[4]])
            selected.append(str(path))
    save_json(root/'selected_audio.json', selected)
    print(f'Selected {len(selected)} neutral speech clips')


def prepare(root):
    root = Path(root)
    out = root/'prepared'
    out.mkdir(exist_ok=False)
    clips, rejected = [], []
    track_zip = root/'FacialTracking_Actors_01-24.zip'
    with (zipfile.ZipFile(track_zip) if track_zip.exists() else nullcontext()) as archive:
        lookup = ({Path(n).name: n for n in archive.namelist() if n.endswith('.csv') and '__MACOSX' not in n}
                  if archive else {})
        for audio in sorted((root/'corpus').glob('*/*.wav')):
            parts = audio.stem.split('-')
            actor = int(parts[-1])
            track_name = '01'+audio.stem[2:]+'.csv'
            grid = root/'aligned'/audio.parent.name/(audio.stem+'.TextGrid')
            if not grid.exists():
                rejected.append(dict(id=audio.stem, reason='missing_alignment')); continue
            raw = archive.read(lookup[track_name]) if archive else (root/'neutral_tracks'/track_name).read_bytes()
            times, confidence, points = read_tracks(raw)
            phones = validate_intervals(read_textgrid(grid)['phones'], sf.info(audio).duration, True)
            # Whole clips rejected; do not bridge detection gaps with invented data.
            if (not np.isfinite(points).all() or confidence.min() < .9 or
                    np.any(np.diff(times) <= 0)):
                rejected.append(dict(id=audio.stem, reason='tracking_quality')); continue
            speech_start = next(p['start'] for p in phones if p['label'] not in ('', 'sil', 'sp'))
            neutral_frames = times < min(.3, speech_start)
            if neutral_frames.sum() < 3:
                rejected.append(dict(id=audio.stem, reason='insufficient_prespeech_reference')); continue
            displacement, controls, neutral = normalize_tracks(points, neutral_frames)
            keep = times <= phones[-1]['end']
            path = out/(audio.stem+'.npz')
            np.savez_compressed(path, timestamps=times[keep], displacements=displacement[keep],
                                image_points=points[keep], aligned_controls=controls[keep], neutral=neutral)
            split = 'validation' if actor in (19, 20) else 'test' if actor in (2, 21, 23, 24) else 'train'
            clips.append(dict(id=audio.stem, speaker=str(actor), split=split, path=path.name,
                sha256=digest(path), phones=phones, transcript=STATEMENTS[parts[4]],
                audio_path=str(audio), audio_sha256=digest(audio), textgrid_sha256=digest(grid),
                min_confidence=float(confidence.min()), neutral_reference_frames=int(neutral_frames.sum())))
    save_json(out/'manifest.json', dict(target_source='video_tracked_landmarks',
        annotation_provenance='Published OpenFace 2.1.0 tracks; estimated 2D landmarks, not manual ground truth. No pretrained speech-to-motion model.',
        dataset_url='https://zenodo.org/records/1188976',
        tracking_url='https://zenodo.org/records/3255102', license='CC-BY-NC-SA-4.0',
        restriction='Two sentences only; cannot establish arbitrary-speech generalization',
        clips=clips, rejected=rejected))
    print(json.dumps(dict(accepted=len(clips), rejected=rejected), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['audio', 'prepare'])
    parser.add_argument('--root', type=Path, default=Path('data/motion/ravdess'))
    args = parser.parse_args()
    (select_audio if args.stage == 'audio' else prepare)(args.root)


if __name__ == '__main__':
    main()
