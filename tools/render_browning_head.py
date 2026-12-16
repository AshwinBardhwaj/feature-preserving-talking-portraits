"""Browning cylinder, second render: the whole head speaks, not only the lips.

Changes against tools/render_browning_1889.py:
  - Head: the head nods and sways about the neck. Browning is painted near
    profile, so a nod is an in-plane rotation the mesh can carry. Nods follow
    the loudness of the voice; a slow sway continues underneath.
  - Jaw: the jaw and beard drop with the mouth opening, over the whole lower
    face rather than only the small region the lip solve is allowed to move.
  - Mouth: it opens on each loud syllable of the voice. The forced alignment of
    this cylinder is unreliable, so aligned visemes only shape the opening.
  - Interior: no procedural teeth. Under a moustache the open mouth is a dark
    recess, painted from the portrait's own shadow colour.
  - Picture: rendered at 896x1120 from the full-resolution scan (was 448x560).
  - Sound: the cleaned track from tools/clean_browning_audio.py; the clip ends
    after his last words instead of running through the applause.

Run from the project root:
  PYTHONPATH=src .venv-animation/Scripts/python tools/render_browning_head.py --output runs/browning_1889/head-001
Add --stills 87 300 600 to write a few frames as PNGs without rendering the video.
"""
import argparse
import csv
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, sosfiltfilt

from portraits.align import generate_targets, speech_poses
from portraits.arap import Solver
from portraits.brushstroke import triangle_stiffness
from portraits.composite import compressed_lip_contact
from portraits.gallery import build_rig, map_controls
from portraits.io import save_json
from portraits.mesh import edge_matrices, triangulate
from portraits.warp import inverse_warp

import render_browning_1889 as first_render

ROOT = Path("runs/browning_1889")
FPS = 30
UPSCALE = 2                  # render pixels per working pixel (the working image is 448x560)
SPEECH_END = 36.2            # after he signs off with his name (about 35 s); applause follows
CLIP_SECONDS = 37.0
POSE_GAIN = {"open": 1.1, "wide": 1.2, "rounded": 1.15, "consonant": 1., "labiodental": 1.1, "rest": 1., "closed": 1.}
SYLLABLE_OPENING = .7        # share of the open pose reached on the loudest syllables
NECK_PIVOT = np.array([235., 470.])   # working pixels: where the neck meets the collar
JAW_CENTRE = np.array([338., 392.])   # working pixels: chin, under the lower lip
JAW_DROP_PER_OPENING = 1.1            # jaw travel per pixel of lip opening
MARGIN = 60.                          # mesh extends this far past the top and sides so the head can move


def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def voice_envelope(audio, rate, times):
    """Loudness of the voiced band, 0 (noise bed) to 1 (loud speech), sampled at the frame times."""
    band = sosfiltfilt(butter(4, [200, 3000], btype="band", fs=rate, output="sos"), audio)
    hop = rate // 100
    rms = np.sqrt(np.mean(band[:len(band) // hop * hop].reshape(-1, hop) ** 2, axis=1))
    rms = gaussian_filter1d(rms, 2.5)
    speech_part = rms[:int(SPEECH_END * 100)]
    low, high = np.percentile(speech_part, 25), np.percentile(speech_part, 93)
    return np.interp(times, (np.arange(len(rms)) + .5) / 100, np.clip((rms - low) / (high - low), 0, 1) ** .8)


def mouth_targets(phones, neutral, duration, envelope):
    """Lip control targets per frame, as offsets from the painted mouth.

    The forced alignment of this cylinder is unreliable (two runs disagree by seconds), so the opening
    follows the voice itself: the mouth opens on each loud syllable. Aligned visemes only shape it.
    """
    generated, _ = generate_targets(phones, neutral, duration, fps=FPS, preserve_closures=False)
    names = generated["pose_names"].tolist()
    weights = gaussian_filter1d(generated["weights"], sigma=2.0, axis=0, mode="nearest")
    weights /= weights.sum(axis=1, keepdims=True)
    weights *= smoothstep(envelope / .15)[:, None]     # no viseme shapes while the voice is silent
    poses, _, _ = speech_poses(neutral)
    offset = {name: POSE_GAIN[name] * (poses[name] - neutral) for name in names}
    offset["rest"] = np.zeros_like(neutral)             # at rest the mouth is exactly as painted
    offset["consonant"] = .5 * offset["wide"]
    targets = neutral[None] + np.einsum("fp,pcd->fcd", weights, np.array([offset[name] for name in names]))
    already_shaped = weights[:, names.index("open")] + weights[:, names.index("rounded")] + 2 * weights[:, names.index("closed")]
    syllable = SYLLABLE_OPENING * envelope * np.clip(1 - already_shaped, 0, 1)
    return targets + syllable[:, None, None] * offset["open"][None], weights, names


def head_motion(times, envelope):
    """Roll about the neck (degrees) and a small shift (working pixels) for every frame."""
    speaking = gaussian_filter1d((times < SPEECH_END).astype(float), FPS * .6)
    emphasis = gaussian_filter1d(envelope, FPS * .22)
    emphasis = emphasis - gaussian_filter1d(emphasis, FPS * 2.5)   # nod on stressed syllables, not on loud passages
    sway = 1.3 * np.sin(2 * np.pi * times / 7.3) + .7 * np.sin(2 * np.pi * times / 3.1 + 1.)
    angle = sway * (.45 + .55 * speaking) + 7. * emphasis * speaking
    shift = np.stack([.9 * np.sin(2 * np.pi * times / 5.2 + .4), .7 * np.sin(2 * np.pi * times / 4.1) + 2.5 * emphasis * speaking], axis=1)
    return np.clip(angle, -4.5, 4.5), shift


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stills", type=int, nargs="*")
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=bool(args.stills))

    config = json.loads(first_render.CONFIG_PATH.read_text(encoding="utf-8"))
    image = np.asarray(Image.open(ROOT / "painting_crop.png").convert("RGB"))
    x0, y0, x1, y1 = config["crop_xyxy"]
    scan = cv2.cvtColor(cv2.imread(str(ROOT / "painting.jpg")), cv2.COLOR_BGR2RGB)[y0:y1, x0:x1]
    sharp = cv2.resize(scan, (image.shape[1] * UPSCALE, image.shape[0] * UPSCALE), interpolation=cv2.INTER_LANCZOS4)
    # Working corner pixels land exactly on render corner pixels, so the mesh covers every output pixel.
    SCALE = (np.array(sharp.shape[1::-1]) - 1) / (np.array(image.shape[1::-1]) - 1)

    landmarks = np.load(ROOT / "landmarks_detected.npy")
    controls = map_controls(landmarks)
    mouth = config["mouth_annotation"]
    controls[:7], controls[7:14] = mouth["inner_upper"], mouth["inner_lower"]
    controls[18:25], controls[25:32] = mouth["outer_upper"], mouth["outer_lower"]
    p, t, c, anchors, stationary, _ = build_rig(image, landmarks, controls=controls)
    rest_controls = p[c[:32]]

    audio, rate = sf.read(ROOT / "browning_clean.wav")
    duration = len(audio) / rate
    phones, _ = first_render.load_phones(ROOT / "alignment-denoised", duration)
    frame_count = int(CLIP_SECONDS * FPS)
    times = (np.arange(int(np.ceil(duration * FPS - 1e-9))) + .5) / FPS
    envelope = voice_envelope(audio, rate, times) * (times < SPEECH_END)
    lips, pose_weights, pose_names = mouth_targets(phones, rest_controls, duration, envelope)
    jaw_controls = np.mean(lips[:, 15:17] - rest_controls[None, 15:17], axis=1)
    chin_outline = p[c[32:]][None] + jaw_controls[:, None] * np.array([.3, .8, 1., 1., .8, .3])[None, :, None]
    requested = np.concatenate([lips, chin_outline], axis=1)
    angles, shifts = head_motion(times, envelope)

    # Lip solve: the same brush-aware ARAP as the first render.
    stiffness, metric, _ = triangle_stiffness(image, p, t, mode="anisotropic")
    area = np.linalg.det(edge_matrices(p, t)) / 2
    stiffness /= np.average(stiffness[~stationary], weights=area[~stationary])
    tangent = rest_controls[6] - rest_controls[0]
    length = float(np.linalg.norm(tangent)); tangent /= length
    normal = np.array([-tangent[1], tangent[0]])
    solver = Solver(p, t, c, anchors, length, 100, weights=stiffness, metrics=metric)

    # The render mesh adds a ring of fixed points outside the picture, so the head can move inside the frame.
    h, w = image.shape[:2]
    xs, ys = np.arange(-MARGIN, w + MARGIN + 1, 40.), np.arange(-MARGIN, h, 40.)
    ring = np.array([(x, -MARGIN) for x in xs] + [(side, y) for y in ys[1:] for side in (-MARGIN, w - 1 + MARGIN)])
    points = np.vstack([p, ring])
    triangles = triangulate(points)
    to_edge = np.minimum.reduce([points[:, 0] + MARGIN, w - 1 + MARGIN - points[:, 0], points[:, 1] + MARGIN])
    # 1 on the head, fading to 0 at the outer ring and down through the collar and shoulders.
    head_weight = smoothstep(to_edge / 75.) * (1 - smoothstep((points[:, 1] - 395.) / 150.))
    # Jaw and beard: strongest at the chin, nothing above the mouth line.
    offset = (points - JAW_CENTRE) / np.array([62., 70.])
    below_mouth = smoothstep(((points - rest_controls[[0, 6]].mean(0)) @ normal + 4.) / 22.)
    jaw_weight = np.exp(-np.sum(offset ** 2, axis=1)) * below_mouth

    # Mouth interior: one dark, warm shadow colour taken from the portrait's own mouth slit.
    slit = image[int(rest_controls[:14, 1].min()) - 1:int(rest_controls[:14, 1].max()) + 2, int(rest_controls[0, 0]):int(rest_controls[6, 0])]
    shadow = np.stack([np.percentile(slit.reshape(-1, 3), 15, axis=0) * .5,    # under the moustache
                       np.percentile(slit.reshape(-1, 3), 65, axis=0) * .62])  # toward the lower lip

    def frame(index, previous):
        solved, log = solver.solve(requested[index], initial=previous)
        moved = np.vstack([solved, ring])
        opening = max(float(np.mean((requested[index][9:12] - requested[index][2:5]) @ normal)) - float(np.mean((rest_controls[9:12] - rest_controls[2:5]) @ normal)), 0.)
        moved = moved + (JAW_DROP_PER_OPENING * opening * jaw_weight)[:, None] * normal
        theta = np.deg2rad(angles[index])
        rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        rigid = (moved - NECK_PIVOT) @ rotation.T + NECK_PIVOT + shifts[index]
        moved = moved + head_weight[:, None] * (rigid - moved)
        warped, owner, _ = inverse_warp(sharp, points * SCALE, moved * SCALE, triangles)
        lip_points = moved[c[:32]] * SCALE
        gap = float(np.mean((moved[c[9:12]] - moved[c[2:5]]) @ normal) / length)
        closure = float(np.clip(1 - gap / .06, 0, 1))
        rendered, alpha = dark_interior(warped, lip_points, shadow)
        rendered, _ = compressed_lip_contact(rendered, lip_points, closure)
        determinant = np.linalg.det(edge_matrices(moved, triangles) @ np.linalg.inv(edge_matrices(points, triangles)))
        row = dict(frame=index, time_seconds=float(times[index]), head_angle_degrees=float(angles[index]), lip_opening_px=opening,
                   voice_envelope=float(envelope[index]), pose=pose_names[int(np.argmax(pose_weights[index]))],
                   min_determinant=float(determinant.min()), foldovers=int(np.sum(determinant <= 0)),
                   uncovered_pixels=int(np.sum(owner < 0)), solver_status=log["status"], interior_area_px=float(alpha.sum()))
        return rendered, solved, row

    cv2.setNumThreads(1)
    if args.stills:
        for index in args.stills:
            rendered, _, row = frame(index, p.copy())
            Image.fromarray(rendered).save(out / f"still_{index:04d}.png")
            print(row, flush=True)
        return

    writer = cv2.VideoWriter(str(out / "portrait_silent.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, sharp.shape[1::-1])
    if not writer.isOpened():
        raise RuntimeError("Could not open the video writer")
    previous, rows = p.copy(), []
    for index in range(frame_count):
        rendered, previous, row = frame(index, previous)
        rows.append(row)
        writer.write(cv2.cvtColor(rendered, cv2.COLOR_RGB2BGR))
        if index % 90 == 0:
            print(f"rendered {index}/{frame_count}", flush=True)
    writer.release()
    with (out / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        table = csv.DictWriter(f, fieldnames=list(rows[0])); table.writeheader(); table.writerows(rows)

    ffmpeg = Path(".tools/aligner/Library/bin/ffmpeg.exe").resolve()
    fade = f"afade=t=out:st={SPEECH_END}:d={CLIP_SECONDS - SPEECH_END}"
    subprocess.run([str(ffmpeg), "-v", "error", "-nostdin", "-y", "-i", str(out / "portrait_silent.mp4"), "-i", str((ROOT / "browning_clean.wav").resolve()),
                    "-map", "0:v:0", "-map", "1:a:0", "-t", str(CLIP_SECONDS), "-af", fade, "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(out / "browning_speaking.mp4")], check=True)
    save_json(out / "summary.json", dict(
        frames=len(rows), fps=FPS, duration_seconds=CLIP_SECONDS, resolution=list(sharp.shape[1::-1]),
        audio="runs/browning_1889/browning_clean.wav (tools/clean_browning_audio.py); original recording, no synthesis",
        foldovers=sum(r["foldovers"] for r in rows), uncovered_pixels=sum(r["uncovered_pixels"] for r in rows),
        min_determinant=min(r["min_determinant"] for r in rows),
        head_angle_range_degrees=[min(r["head_angle_degrees"] for r in rows), max(r["head_angle_degrees"] for r in rows)],
        max_lip_opening_px=max(r["lip_opening_px"] for r in rows),
        motion="Aligned visemes gated and supplemented by the voice's loudness; jaw and beard follow lip opening; head nods on stressed syllables over a slow sway. Head and jaw motion are authored cues, not measured from Browning.",
        interior="Dark recess in the portrait's own shadow colour; no teeth.",
        human_review="Lip timing is still machine-aligned on a noisy cylinder and has not been validated."))
    print(json.dumps(json.loads((out / "summary.json").read_text()), indent=2))


def dark_interior(warped, lips, shadow):
    """Paint the opening between the inner lip rims as a soft shadow: darkest under the moustache,
    warmer toward the lower lip, and carrying the grain of the paint it covers."""
    h, w = warped.shape[:2]
    lo = np.floor(lips[:14].min(0)).astype(int) - 6
    hi = np.ceil(lips[:14].max(0)).astype(int) + 7
    size = (hi - lo) * 4
    mask = np.zeros((size[1], size[0]), np.uint8)
    outline = np.concatenate((lips[:7], lips[7:14][::-1]))
    cv2.fillPoly(mask, [np.round((outline - lo) * 4).astype(np.int32)], 255)
    mask = cv2.resize(mask, tuple(hi - lo), interpolation=cv2.INTER_AREA).astype(float) / 255
    mask = cv2.GaussianBlur(mask, (0, 0), 1.6) ** 1.5   # soft edge that stays inside the lips
    alpha = np.zeros((h, w)); alpha[lo[1]:hi[1], lo[0]:hi[0]] = mask
    patch = warped[lo[1]:hi[1], lo[0]:hi[0]].astype(float)
    # How far down the opening each pixel sits: 0 at the upper rim, 1 at the lower rim.
    columns = np.arange(lo[0], hi[0])
    top = np.interp(columns, lips[:7, 0], lips[:7, 1]); bottom = np.interp(columns, lips[7:14, 0], lips[7:14, 1])
    rows = np.arange(lo[1], hi[1])[:, None]
    depth = smoothstep((rows - top[None]) / np.maximum(bottom - top, 1.)[None])[..., None]
    colour = shadow[0] * (1 - depth ** 1.6) + shadow[1] * depth ** 1.6
    grain = (patch - cv2.GaussianBlur(patch, (0, 0), 2.5)) * .45
    patch = patch * (1 - mask[..., None]) + (colour + grain) * mask[..., None]
    result = warped.copy()
    result[lo[1]:hi[1], lo[0]:hi[0]] = np.clip(np.round(patch), 0, 255).astype(np.uint8)
    return result, alpha


if __name__ == "__main__":
    main()
