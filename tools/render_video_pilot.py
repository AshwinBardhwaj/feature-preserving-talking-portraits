"""Three-way review of actual video, tracked transfer, and learned transfer."""
import json
import argparse
from pathlib import Path
import subprocess
import zipfile
import shutil

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
import soundfile as sf

from portraits.articulation import articulation_poses
from portraits.arap import Solver
from portraits.composite import make_interior_patch, textured_interior, compressed_lip_contact
from portraits.io import save_json, digest
from portraits.learned_motion import features, predict, retarget
from portraits.validation import geometry_metrics, passes_geometry
from portraits.warp import inverse_warp
from scipy.signal import correlate, correlation_lags, resample_poly
from portraits.local_motion import mouth_anchors, jaw_region_mesh, bounded_jaw, JAW_REGION, chin_region_mesh, chin_targets, CHIN_REGION


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--local-mouth', action='store_true')
    parser.add_argument('--motion-gain', type=float, default=1.)
    parser.add_argument('--local-jaw', action='store_true')
    parser.add_argument('--moving-chin', action='store_true')
    args = parser.parse_args()
    if not 0 < args.motion_gain <= 2:
        raise ValueError('Motion gain must be in (0,2]')
    root = Path('data/motion/ravdess')
    run = Path('runs/video-motion-pilot-001')
    out = run/('review-localized' if args.local_mouth else 'review-synced')
    if args.local_jaw:
        out = run/'review-local-jaw'
    if args.moving_chin:
        out = run/'review-moving-chin'
    if args.motion_gain != 1:
        out = out.with_name(out.name+f'-gain{args.motion_gain:g}')
    out.mkdir(exist_ok=False)
    manifest = json.loads((root/'prepared/manifest.json').read_text())
    clip = next(c for c in manifest['clips'] if c['id'] == '03-01-01-01-01-01-02')
    assert clip['split'] == 'test'
    stem = '01'+clip['id'][2:]
    video = root/(stem+'.mp4')
    if not video.is_file():
        with zipfile.ZipFile(root/'Video_Speech_Actor_02.zip') as archive:
            name = next(n for n in archive.namelist() if Path(n).name == stem+'.mp4' and '__MACOSX' not in n)
            video.write_bytes(archive.read(name))
    capture = cv2.VideoCapture(str(video))
    fps = 30
    duration = sf.info(clip['audio_path']).duration
    local_ffmpeg = Path('.tools/aligner/Library/bin/ffmpeg.exe').resolve()
    ffmpeg = str(local_ffmpeg if local_ffmpeg.is_file() else shutil.which('ffmpeg') or 'ffmpeg')
    decoded = subprocess.run([ffmpeg, '-v', 'error', '-i', str(video), '-vn', '-ar', '16000',
        '-ac', '1', '-f', 'f32le', 'pipe:1'], capture_output=True, check=True).stdout
    sound_video = np.frombuffer(decoded, dtype='<f4')
    sound_corpus, sr = sf.read(clip['audio_path'])
    sound_corpus = resample_poly(sound_corpus, 16000, sr)
    correlation = correlate(sound_video, sound_corpus, method='fft')
    lag = int(correlation_lags(len(sound_video), len(sound_corpus))[np.argmax(correlation)])
    offset = lag/16000
    times = (np.arange(int(np.ceil(duration*fps)))+.5)/fps
    data = np.load(root/'prepared'/clip['path'])
    observed = np.column_stack([np.interp(times, data['timestamps'], v) for v in
                              data['displacements'].reshape(len(data['timestamps']), -1).T])
    with np.load(run/'contextual.npz') as m:
        model = {k: m[k] for k in ('mean', 'scale', 'coef', 'center')}
    query_times, inverse = np.unique(np.clip(times-offset, 0, duration), return_inverse=True)
    estimated = predict(model, features(clip['phones'], query_times))[inverse]
    # Explicit artistic motion strength, not a claim of improved model accuracy.
    estimated *= args.motion_gain
    mesh = np.load('runs/articulation-review-001/mesh.npz')
    p, triangles, c, a = [mesh[k] for k in ('P', 'T', 'control_ids', 'anchor_ids')]
    poses, width, normal, _ = articulation_poses(p[c])
    neutral = poses['closed']
    sequences = [retarget(y, neutral) for y in (observed, estimated)]
    stationary = None
    if args.moving_chin:
        p,triangles,c,a,stationary=chin_region_mesh(p,c,a)
        sequences=[chin_targets(targets,p[c[:32]],p[c[32:]]) for targets in sequences]
        np.savez(out/'local_constraints.npz',P=p,T=triangles,control_ids=c,anchor_ids=a,
                 stationary_triangles=stationary,region=CHIN_REGION)
    elif args.local_jaw:
        sequences = [bounded_jaw(targets,p[c],limit=2.) for targets in sequences]
        p, triangles, a, stationary = jaw_region_mesh(p,c,a)
        np.savez(out/'local_constraints.npz', P=p,T=triangles,control_ids=c,anchor_ids=a,
                 stationary_triangles=stationary,region=JAW_REGION)
    elif args.local_mouth:
        a, stationary = mouth_anchors(p, triangles, c, a)
        for targets in sequences:
            targets[:, 14:18] = p[c[14:18]]
        np.savez(out/'local_constraints.npz', anchor_ids=a, stationary_triangles=stationary)
    # A source video has coincident closed rims; our triangle topology cannot.
    # Enforce only a small positive inner-rim gap and report every correction.
    floor = np.maximum((p[c][7:14]-p[c][:7])@normal*.06, .03)
    corrections = []
    for targets in sequences:
        gaps = (targets[:, 7:14]-targets[:, :7])@normal
        change = np.maximum(floor-gaps, 0)
        targets[:, :7] -= change[:, :, None]*normal/2
        targets[:, 7:14] += change[:, :, None]*normal/2
        corrections.append(dict(frames=int(np.any(change > 0, axis=1).sum()), max_px=float(change.max())))
    source = np.asarray(Image.open('runs/m1-vermeer-static-001/neutral.png'))
    patch = make_interior_patch(source, p[c])
    cfg = json.loads(Path('runs/m1-vermeer-static-001/config.json').read_text())
    solvers = [Solver(p, triangles, c, a, width, cfg['motion_weight']) for _ in sequences]
    previous = [p.copy(), p.copy()]
    writer = cv2.VideoWriter(str(out/'silent.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), fps, (1302, 568))
    if not writer.isOpened():
        raise RuntimeError('Cannot open video writer')
    rows, snapshots = [], []
    cv2.setNumThreads(1)
    for i, time in enumerate(times):
        capture.set(cv2.CAP_PROP_POS_MSEC, min(time, data['timestamps'][-1])*1000)
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError(f'Missing video frame at {time}')
        panel = Image.new('RGB', (1302, 568), (245, 245, 242))
        actor = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).crop((425, 130, 859, 642))
        panel.paste(actor, (0, 34))
        for j, targets in enumerate(sequences):
            target = targets[i]
            vertices, log = solvers[j].solve(target, initial=previous[j])
            checks = geometry_metrics(p, triangles, vertices, c, a, target, width, normal, log)
            checks['accepted'] = passes_geometry(checks, cfg['gates'])
            checks.update(frame=i, branch=['tracked', 'predicted'][j])
            checks['jaw_max_displacement_px'] = float(np.linalg.norm(vertices[c[14:18]]-p[c[14:18]],axis=1).max())
            if args.moving_chin:
                checks['chin_outline_max_displacement_px']=float(np.linalg.norm(vertices[c[32:]]-p[c[32:]],axis=1).max())
            rows.append(checks)
            previous[j] = vertices
            warped, owner, _ = inverse_warp(source, p, vertices, triangles)
            checks['uncovered_pixels'] = int((owner < 0).sum())
            rendered, alpha = textured_interior(warped, p[c], vertices[c], patch, False)
            gap = float(np.mean((target[9:12]-target[2:5])@normal)/width)
            closure = float(np.clip(1-gap/.06, 0, 1))
            rendered = np.round(warped.astype(float)+(rendered.astype(float)-warped)*(1-closure)).astype(np.uint8)
            rendered, _ = compressed_lip_contact(rendered, vertices[c], closure)
            if stationary is not None:
                protected = (owner >= 0) & stationary[np.maximum(owner, 0)]
                checks['protected_pixel_max_difference'] = int(np.abs(rendered.astype(int)-source.astype(int))[protected].max())
                checks['protected_vertex_max_displacement'] = float(np.linalg.norm(vertices[a]-p[a], axis=1).max())
                if checks['protected_pixel_max_difference'] != 0:
                    raise ValueError('Pixels outside mouth support changed')
            panel.paste(Image.fromarray(rendered), ((j+1)*434, 34))
        draw = ImageDraw.Draw(panel)
        titles = ['Held-out real video: actor 02', 'Tracked motion: local mouth' if args.local_mouth else 'Tracked motion transferred to portrait', 'Learned motion: local mouth' if args.local_mouth else 'Our trained contextual predictor']
        if args.local_jaw:
            titles = ['Held-out real video: actor 02','Tracked mouth and jaw; surroundings fixed','Stronger lips + jaw; surroundings fixed']
        if args.moving_chin:
            titles=['Held-out real video: actor 02','Tracked motion + moving chin outline','Stronger lips + visible chin movement']
        for j, title in enumerate(titles):
            draw.text((j*434+10, 12), title, fill='black')
        draw.text((10, 550), f'{time:.2f}s | Kids are talking by the door | Pilot: two-sentence corpus; video tracks are estimates', fill='black')
        writer.write(cv2.cvtColor(np.asarray(panel), cv2.COLOR_RGB2BGR))
        if i in (24, 36, 48, 60, 72, 84):
            snapshots.append(panel.copy())
    writer.release()
    capture.release()
    contact = Image.new('RGB', (1302, 568*len(snapshots)), 'white')
    for j, panel in enumerate(snapshots):
        contact.paste(panel, (0, j*568))
    contact.save(out/'contact_sheet.jpg', quality=92)
    subprocess.run([ffmpeg, '-nostdin', '-y', '-i', str(out/'silent.mp4'), '-i', str(video),
        '-map', '0:v:0', '-map', '1:a:0', '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p',
        '-c:a', 'aac', '-movflags', '+faststart', str(out/'video_training_comparison.mp4')],
        check=True, capture_output=True)
    probe = subprocess.run([str(Path(ffmpeg).with_name('ffprobe.exe')), '-v', 'error', '-count_frames',
        '-show_streams', '-of', 'json', str(out/'video_training_comparison.mp4')],
        check=True, capture_output=True, text=True)
    streams = json.loads(probe.stdout)
    vs = next(s for s in streams['streams'] if s['codec_type'] == 'video')
    sound = next(s for s in streams['streams'] if s['codec_type'] == 'audio')
    assert int(vs['nb_read_frames']) == len(times)
    assert abs(float(vs['duration'])-float(sound['duration'])) <= 1/fps
    save_json(out/'streams.json', streams)
    save_json(out/'geometry.json', rows)
    save_json(out/'review_status.json', dict(clip_id=clip['id'], held_out_actor=True,
        local_mouth_constraints=args.local_mouth or args.local_jaw or args.moving_chin,
        jaw_motion='moving_chin_outline_4.5px_bound' if args.moving_chin else 'bounded_2px_local_face' if args.local_jaw else 'fixed' if args.local_mouth else 'tracked',
        chin_outline_max_displacement_px=max(r.get('chin_outline_max_displacement_px',0) for r in rows),
        jaw_max_displacement_px=max(r['jaw_max_displacement_px'] for r in rows),
        predicted_motion_gain=args.motion_gain,
        protected_pixel_max_difference=max(r.get('protected_pixel_max_difference', 0) for r in rows) if stationary is not None else None,
        soundtrack='original source video', corpus_audio_to_video_offset_seconds=offset,
        timing_note='Prediction queried on corpus-audio clock; source images and tracks use video clock. Training-set AV offsets still unaudited.',
        frames=len(times), geometry_failed_frames=sum(not r['accepted'] for r in rows),
        holes=sum(r['uncovered_pixels'] for r in rows), rim_corrections=corrections,
        source_video_sha256=digest(video), visual_review='pending',
        warning='Pilot trained on two sentences. Tracking estimates and approximate jaw mapping are not ground truth.'))
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for label, y in [('Tracked', observed), ('Predicted', estimated)]:
        y = y.reshape(-1, 32, 2)
        axes[0].plot(times, np.mean(y[:, 9:12, 1]-y[:, 2:5, 1], axis=1), label=label)
        axes[1].plot(times, y[:, 6, 0]-y[:, 0, 0], label=label)
    axes[0].set_ylabel('Opening change / neutral width')
    axes[1].set_ylabel('Width change / neutral width')
    axes[1].set_xlabel('Audio time (seconds)')
    axes[0].legend()
    fig.suptitle('Held-out actor 02: tracked motion vs our fitted contextual model')
    fig.tight_layout()
    fig.savefig(out/'trajectories.png', dpi=160)
    plt.close(fig)
    print(json.dumps(json.loads((out/'review_status.json').read_text()), indent=2))


if __name__ == '__main__':
    main()
