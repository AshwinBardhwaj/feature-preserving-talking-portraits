"""Prepare inspected measured mesh sequences for our motion regression.

Native dataset unpacking is deliberately separate: verify the downloaded archive
layout, time origin, and topology before producing this explicit source manifest.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from .align import read_textgrid, validate_intervals
from .io import digest, save_json
from .learned_motion import normalize_motion, features


def prepare(source_path, output):
    source_path, output = Path(source_path), Path(output)
    source = json.loads(source_path.read_text())
    if source.get('target_source') != 'measured_geometry':
        raise ValueError('Only measured geometry is accepted')
    if not source.get('landmarks_reviewed') or not source.get('timing_origin_verified'):
        raise ValueError('Inspect topology mapping and source synchronization first')
    if not source.get('dataset_url') or not source.get('license_record'):
        raise ValueError('Dataset provenance and local license record required')
    if output.exists():
        raise FileExistsError(output)
    base = source_path.parent
    clips, prepared = [], []
    for row in source['clips']:
        paths = {key: base/row[key] for key in
                 ('vertices', 'neutral', 'timestamps', 'textgrid', 'audio')}
        for key, path in paths.items():
            if digest(path) != row['sha256'][key]:
                raise ValueError(f'Source hash mismatch: {row["id"]}/{key}')
        vertices = np.load(paths['vertices'], allow_pickle=False)
        neutral = np.load(paths['neutral'], allow_pickle=False)
        times = np.load(paths['timestamps'], allow_pickle=False)
        if times.shape != (len(vertices),):
            raise ValueError('One explicit audio-relative timestamp per mesh required')
        info = sf.info(paths['audio'])
        phones = validate_intervals(read_textgrid(paths['textgrid'])['phones'],
                                    info.duration, fill_gaps=True)
        features(phones, times)  # Reject unknown phones and invalid timing early.
        displacement = normalize_motion(vertices, neutral, source['control_vertex_ids'],
                                         source['stable_vertex_ids'], source['up_hint'])
        clips.append(dict(id=row['id'], speaker=row['speaker'], split=row['split'],
                          phones=phones, source_sha256=row['sha256']))
        prepared.append((times, displacement))
    # Validate split separation before writing anything.
    speakers, identities = {}, set()
    for clip in clips:
        if clip['id'] in identities or clip['split'] not in ('train', 'validation', 'test'):
            raise ValueError('Duplicate identifier or invalid split')
        identities.add(clip['id'])
        if clip['speaker'] in speakers and speakers[clip['speaker']] != clip['split']:
            raise ValueError('Speaker leakage')
        speakers[clip['speaker']] = clip['split']
    if set(speakers.values()) != {'train', 'validation', 'test'}:
        raise ValueError('All three splits required')
    output.mkdir(parents=True)
    for i, (clip, (times, displacement)) in enumerate(zip(clips, prepared)):
        path = output/f'clip_{i:04d}.npz'
        np.savez_compressed(path, timestamps=times, displacements=displacement)
        clip.update(path=path.name, sha256=digest(path))
    save_json(output/'manifest.json', dict(target_source='measured_geometry', clips=clips,
        dataset_url=source['dataset_url'], license_record=source['license_record'],
        source_manifest_sha256=digest(source_path),
        normalization='rigid stable-face alignment; neutral-subtracted mouth plane / neutral width'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.output)


if __name__ == '__main__':
    main()
