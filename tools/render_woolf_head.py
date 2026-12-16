"""Virginia Woolf, 1937 BBC talk: Roger Fry's painted portrait speaks an excerpt of the recording.

This follows tools/render_browning_head.py (brush-aware ARAP lip solve, jaw field, head motion about
the neck, painted dark mouth interior, 896x1120 output) with these differences:
  - Timing: this recording aligns cleanly (92 of 92 words), so the aligned phones drive the mouth
    directly: smoothed viseme weights plus a graded B/P/M closure, as in tools/render_browning_1889.py.
    Loudness only scales how far the vowels open; it does not decide when the mouth opens.
  - Face: the portrait is close to frontal, so head motion is a small tilt and bob, not a nod.
  - Lips: hand-placed lip controls from data/woolf_1937/mouth_annotation.json.

What the result is: a mesh-warped painting driven by phoneme timing from a real recording. Head, jaw
and lip shapes are authored poses. It is not a reconstruction of how Virginia Woolf actually moved.

Run from the project root:
  PYTHONPATH=src .venv-animation/Scripts/python tools/render_woolf_head.py --output runs/woolf_1937/speaking-001
  --overlay            write the mesh overlay (rest and widest-open frame) into the output folder and stop
  --stills 113 400     write those frames as PNGs and stop
  --mouth painted      second version (speaking-002): lips keep their painted thickness, B/P/M close without
                       narrowing, and the open mouth is painted with teeth, tongue and cavity in Fry's palette.
                       The default, --mouth dark, reproduces speaking-001 (plain dark recess).
  --mouth ivory        third version (speaking-003): the lip poses of "painted", the deep cavity of "dark", and a
                       thin band of warm ivory upper teeth in separate dabs under the upper lip.
"""
import argparse
import csv
import json
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, sosfiltfilt

from portraits.align import generate_targets, read_textgrid, speech_poses, validate_intervals
from portraits.arap import Solver
from portraits.brushstroke import triangle_stiffness
from portraits.composite import compressed_lip_contact
from portraits.gallery import build_rig, map_controls
from portraits.io import digest, save_json
from portraits.mesh import edge_matrices, triangulate
from portraits.validation import geometry_metrics, passes_geometry
from portraits.warp import inverse_warp

ROOT = Path("runs/woolf_1937")
CONFIG_PATH = Path("configs/woolf_1937.json")
ANNOTATION_PATH = Path("data/woolf_1937/mouth_annotation.json")
GATES_PATH = Path("runs/m1-vermeer-static-001/config.json")   # the project's geometry gates
FFMPEG = Path(".tools/ffmpeg-bin/ffmpeg.exe")
FPS = 30
UPSCALE = 2                           # render pixels per working pixel (the working image is 448x560)
POSE_GAIN = {"open": .8, "wide": .9, "rounded": .9, "consonant": 1., "labiodental": 1., "rest": 1., "closed": 1.}
QUIET_VOWEL_SHARE = .6                # share of a vowel's opening kept on the quietest syllables
NECK_PIVOT = np.array([215., 380.])   # working pixels: where the neck meets the collar
JAW_CENTRE = np.array([212., 300.])   # working pixels: chin, under the lower lip
JAW_RADII = np.array([55., 38.])
JAW_DROP_PER_OPENING = .6             # extra chin travel per pixel of lip opening
MARGIN = 60.                          # the mesh extends this far past the top and sides so the head can move
BILABIALS = {"B", "P", "M"}


def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def voice_envelope(audio, rate, times):
    """Loudness of the voiced band, 0 (noise bed) to 1 (loud speech), sampled at the frame times."""
    band = sosfiltfilt(butter(4, [200, 3000], btype="band", fs=rate, output="sos"), audio)
    hop = rate // 100
    rms = np.sqrt(np.mean(band[:len(band) // hop * hop].reshape(-1, hop) ** 2, axis=1))
    rms = gaussian_filter1d(rms, 2.5)
    low, high = np.percentile(rms, 25), np.percentile(rms, 93)
    return np.interp(times, (np.arange(len(rms)) + .5) / 100, np.clip((rms - low) / (high - low), 0, 1) ** .8)


def load_alignment(path, duration):
    tiers = read_textgrid(path)
    phones = validate_intervals(next(v for k, v in tiers.items() if k.endswith("phones")), duration, fill_gaps=True)
    words = validate_intervals(next(v for k, v in tiers.items() if k.endswith("words")), duration, fill_gaps=True)
    for phone in phones:
        if phone["label"] in {"spn", "<unk>", "<eps>"}:   # an unaligned word has no verified viseme; hold it at rest
            phone["label"] = "sil"
    return phones, [w for w in words if w["label"] not in {"", "<eps>", "<unk>"}]


def mouth_targets(phones, neutral, duration, envelope, painted=False):
    """Lip control targets per frame, as offsets from the painted mouth."""
    generated, _ = generate_targets(phones, neutral, duration, fps=FPS, preserve_closures=False)
    names, timestamps = generated["pose_names"].tolist(), generated["timestamps"]
    # Phones as short as 10 ms would flip the pose within one frame; smooth the pose weights over 67 ms.
    weights = gaussian_filter1d(generated["weights"], sigma=2.0, axis=0, mode="nearest")
    weights /= weights.sum(axis=1, keepdims=True)
    # B/P/M: 80% closed pose, a plateau of at least 40 ms, 45 ms cosine ramps on both sides.
    closure, ramp = np.zeros(len(timestamps)), .045
    for phone in phones:
        if phone["label"] in BILABIALS:
            hold = max(phone["end"] - phone["start"], .04)
            outside = np.abs(timestamps - (phone["start"] + phone["end"]) / 2) - hold / 2
            pulse = np.where(outside <= 0, .8, np.where(outside < ramp, .4 * (1 + np.cos(np.pi * np.maximum(outside, 0) / ramp)), 0.))
            closure = np.maximum(closure, pulse)
    closed = names.index("closed")
    closed_weight = np.maximum(weights[:, closed], closure)
    others = weights.copy(); others[:, closed] = 0
    weights = others * ((1 - closed_weight) / np.maximum(others.sum(axis=1), 1e-12))[:, None]
    weights[:, closed] = closed_weight

    poses = painted_poses(neutral) if painted else speech_poses(neutral)[0]
    offset = {name: POSE_GAIN[name] * (poses[name] - neutral) for name in names}
    offset["rest"] = np.zeros_like(neutral)       # at rest the mouth is exactly as painted
    offset["consonant"] = .5 * offset["wide"]
    loudness = QUIET_VOWEL_SHARE + (1 - QUIET_VOWEL_SHARE) * envelope
    scale = np.ones((len(timestamps), len(names)))
    for name in ("open", "wide", "rounded"):
        scale[:, names.index(name)] = loudness
    targets = neutral[None] + np.einsum("fp,pcd->fcd", weights * scale, np.array([offset[name] for name in names]))
    return targets, weights, names, generated["phone_ids"]


def head_motion(times, envelope, speaking):
    """Tilt about the neck (degrees) and a small shift (working pixels) for every frame."""
    active = gaussian_filter1d(speaking.astype(float), FPS * .6)
    emphasis = gaussian_filter1d(envelope, FPS * .22)
    emphasis = emphasis - gaussian_filter1d(emphasis, FPS * 2.5)   # stressed syllables, not loud passages
    sway = .9 * np.sin(2 * np.pi * times / 7.3) + .5 * np.sin(2 * np.pi * times / 3.1 + 1.)
    angle = sway * (.45 + .55 * active) + 2.5 * emphasis * active
    shift = np.stack([.9 * np.sin(2 * np.pi * times / 5.2 + .4), .6 * np.sin(2 * np.pi * times / 4.1) + 3. * emphasis * active], axis=1)
    return np.clip(angle, -2.5, 2.5), shift


def dark_interior(warped, lips, shadow):
    """Paint the opening between the inner lip rims as a soft shadow that keeps the grain of the paint it covers."""
    h, w = warped.shape[:2]
    lo = np.maximum(np.floor(lips[:14].min(0)).astype(int) - 6, 0)
    hi = np.minimum(np.ceil(lips[:14].max(0)).astype(int) + 7, [w, h])
    size = (hi - lo) * 4
    mask = np.zeros((size[1], size[0]), np.uint8)
    outline = np.concatenate((lips[:7], lips[7:14][::-1]))
    cv2.fillPoly(mask, [np.round((outline - lo) * 4).astype(np.int32)], 255)
    mask = cv2.resize(mask, tuple(hi - lo), interpolation=cv2.INTER_AREA).astype(float) / 255
    mask = cv2.GaussianBlur(mask, (0, 0), 1.6) ** 1.5   # soft edge that stays inside the lips
    alpha = np.zeros((h, w)); alpha[lo[1]:hi[1], lo[0]:hi[0]] = mask
    patch = warped[lo[1]:hi[1], lo[0]:hi[0]].astype(float)
    columns = np.arange(lo[0], hi[0])
    top = np.interp(columns, lips[:7, 0], lips[:7, 1]); bottom = np.interp(columns, lips[7:14, 0], lips[7:14, 1])
    rows = np.arange(lo[1], hi[1])[:, None]
    depth = smoothstep((rows - top[None]) / np.maximum(bottom - top, 1.)[None])[..., None]   # 0 at the upper rim, 1 at the lower
    colour = shadow[0] * (1 - depth ** 1.6) + shadow[1] * depth ** 1.6
    grain = (patch - cv2.GaussianBlur(patch, (0, 0), 2.5)) * .45
    patch = patch * (1 - mask[..., None]) + (colour + grain) * mask[..., None]
    result = warped.copy()
    result[lo[1]:hi[1], lo[0]:hi[0]] = np.clip(np.round(patch), 0, 255).astype(np.uint8)
    return result, alpha


# Lip poses for --mouth painted. Same construction as portraits.articulation.articulation_poses, with settings for
# this portrait: the red lip strokes keep their painted thickness, the upper lip lifts less, and the closed pose
# presses the lips together at nearly full width instead of pursing them.
PAINTED_POSES = {
    "closed": dict(width=.97, gap=.008, jaw=0., upper_share=.45, thickness=.96),
    "open": dict(width=.96, gap=.30, jaw=.09, upper_share=.10, thickness=1.),
    "wide": dict(width=1.10, gap=.12, jaw=.02, upper_share=.15, thickness=1.),
    "rounded": dict(width=.80, gap=.22, jaw=.045, upper_share=.30, thickness=1.06),
    "labiodental": dict(width=.98, gap=.04, jaw=.005, upper_share=0., thickness=.97),
}


def painted_poses(controls):
    left = (controls[0] + controls[7]) / 2; right = (controls[6] + controls[13]) / 2
    length = float(np.linalg.norm(right - left)); tangent = (right - left) / length
    normal = np.array([-tangent[1], tangent[0]]); centre = (left + right) / 2
    basis = np.stack((tangent, normal), axis=1)
    local = (controls - centre) @ basis
    upper, lower = local[:7], local[7:14]
    middle = (upper + lower) / 2
    profile = np.sin(np.linspace(0, np.pi, 7)) ** .8
    painted_gap = lower[:, 1] - upper[:, 1]
    poses = {}
    for name, s in PAINTED_POSES.items():
        target = local.copy()
        gap = np.maximum(painted_gap * (.06 if name == "closed" else .12), s["gap"] * length * profile)
        delta = gap - painted_gap
        target[:7, 0] = upper[:, 0] * s["width"]; target[7:14, 0] = lower[:, 0] * s["width"]
        target[:7, 1] = upper[:, 1] - s["upper_share"] * delta
        target[7:14, 1] = lower[:, 1] + (1 - s["upper_share"]) * delta
        if name == "closed":
            target[:7, 1] = middle[:, 1] - gap / 2; target[7:14, 1] = middle[:, 1] + gap / 2
        for inner, outer in [(slice(0, 7), slice(18, 25)), (slice(7, 14), slice(25, 32))]:
            offset = local[outer] - local[inner]
            offset[:, 0] *= s["width"]; offset[:, 1] *= s["thickness"]
            target[outer] = target[inner] + offset
        target[14:18, 1] += s["jaw"] * length * np.array([.7, 1., .9, .4])
        poses[name] = target @ basis.T + centre
    poses["rest"] = controls.copy()
    poses["consonant"] = controls + .5 * (poses["wide"] - controls)
    return poses


def mouth_palette(image, controls):
    """Colours for the painted interior, all taken from the portrait: the dark line between the lips, the lip red,
    and a tooth colour mixed from the greenish cream of the whites of the eyes and the pale cream of the throat."""
    pixels = image.astype(float)
    seam = pixels[int(controls[:14, 1].min()):int(controls[:14, 1].max()) + 1, int(controls[0, 0]) + 3:int(controls[6, 0]) - 3].reshape(-1, 3)
    dark = np.percentile(seam, 25, axis=0)
    lips = np.zeros(image.shape[:2], np.uint8)
    cv2.fillPoly(lips, [np.round(np.concatenate((controls[18:25], controls[25:32][::-1]))).astype(np.int32)], 1)
    red = pixels[(lips > 0) & (pixels[..., 0] - pixels[..., 1] > 60)]
    whites = np.concatenate([pixels[180:194, 135:168].reshape(-1, 3), pixels[176:190, 196:240].reshape(-1, 3)])
    whites = whites[(whites[:, 1] >= whites[:, 0] - 5) & (whites.sum(1) > np.percentile(whites.sum(1), 60))]
    cream = pixels[325:346, 200:231].reshape(-1, 3)                      # the pale paint of the throat
    cream = cream[cream.sum(1) > np.percentile(cream.sum(1), 60)]
    return dict(dark=dark, red=np.median(red, axis=0), white=.5 * np.median(whites, axis=0) + .5 * np.median(cream, axis=0))


TOOTH_EDGES = np.array([.14, .26, .385, .51, .635, .76, .87])   # along the mouth; the two middle teeth are widest
TOOTH_TONE = np.array([.93, .97, 1.03, 1., .96, 1.02, .94, .9])    # each tooth is one dab, a little lighter or darker


def painted_interior(warped, lips, rest_seam, palette, grain, softness):
    """Paint what shows between the inner lip rims: a dark cavity, the edge of the upper teeth, a sliver of lower
    teeth and a hint of tongue, as a few soft dabs in the portrait's own colours.

    lips: the 32 moved lip controls (render pixels). rest_seam: the painted line between the lips, carried by the
    head motion only (7 points, render pixels); the upper teeth hang from it, so they stay fixed to the head while
    the lips and jaw move. Lower teeth and tongue sit on the lower lip rim, so they follow the jaw.
    Everything is a smooth function of the lip positions, so nothing switches on or off between frames."""
    h, w = warped.shape[:2]
    lo = np.maximum(np.floor(lips[:14].min(0)).astype(int) - 8, 0)
    hi = np.minimum(np.ceil(lips[:14].max(0)).astype(int) + 9, [w, h])
    size = (hi - lo) * 4
    mask = np.zeros((size[1], size[0]), np.uint8)
    cv2.fillPoly(mask, [np.round((np.concatenate((lips[:7], lips[7:14][::-1])) - lo) * 4).astype(np.int32)], 255)
    mask = cv2.resize(mask, tuple(hi - lo), interpolation=cv2.INTER_AREA).astype(float) / 255
    mask = cv2.GaussianBlur(mask, (0, 0), softness * .8) ** 1.3          # soft edge that stays inside the lips
    alpha = np.zeros((h, w)); alpha[lo[1]:hi[1], lo[0]:hi[0]] = mask
    if mask.max() < .02:
        return warped.copy(), alpha

    # Mouth coordinates: a along the mouth (0 at the painted left corner, 1 at the right), d down from the painted seam.
    origin = rest_seam[0]; along = rest_seam[6] - rest_seam[0]
    width = float(np.linalg.norm(along)); along /= width
    down = np.array([-along[1], along[0]])
    yy, xx = np.mgrid[lo[1]:hi[1], lo[0]:hi[0]]
    offset = np.stack([xx - origin[0], yy - origin[1]], axis=-1).astype(float)
    a, d = offset @ along / width, offset @ down
    def curve(points):
        local = (points - origin)
        return np.interp(a, local @ along / width, local @ down)
    upper_rim, lower_rim, seam = curve(lips[:7]), curve(lips[7:14]), curve(rest_seam)
    gap = np.maximum(lower_rim - upper_rim, 0.)
    arch = np.clip(np.sin(np.pi * np.clip(a, 0, 1)), 0, 1)               # 0 at the corners of the mouth, 1 in the middle
    unit = width / 100.                                                    # sizes below are for a mouth 100 pixels wide

    # Cavity: the colour of Fry's dark lip line, deeper as the mouth opens, a little warmer toward the lower lip.
    depth = smoothstep(gap / (24. * unit))
    colour = palette["dark"][None, None] * (.95 - .35 * depth[..., None])
    floor = smoothstep((d - upper_rim) / np.maximum(gap, 1.))[..., None]
    colour = colour * (1 - .25 * floor) + (.55 * palette["dark"] + .45 * palette["red"] * .5)[None, None] * .25 * floor

    # Tongue: a dull red dab low in the middle, sitting on the lower rim; it only appears on the larger openings.
    tongue_colour = .5 * palette["red"] + .35 * palette["dark"]
    tongue_top = lower_rim - np.minimum(.42 * gap, 9. * unit)
    tongue = smoothstep((d - tongue_top) / (5. * unit)) * smoothstep((arch - .45) / .4) * smoothstep((gap - 9. * unit) / (10. * unit)) * .75
    colour = colour * (1 - tongue[..., None]) + tongue_colour[None, None] * tongue[..., None]

    # Upper teeth: fixed to the head. Their edge hangs a little below the painted seam, lower in the middle than at
    # the sides. They sit in the shadow of the upper lip, so they are a greyed cream, darkest right under the lip
    # and toward the corners. Each tooth is one dab with a slightly different tone and a soft dark join.
    tooth = np.searchsorted(TOOTH_EDGES, np.clip(a, 0, 1))
    tone = TOOTH_TONE[tooth] * (1 - .16 * np.exp(-((np.clip(a, 0, 1)[..., None] - TOOTH_EDGES) / .012) ** 2).sum(-1))
    edge = seam + (6.5 * arch ** .7 - 1.) * unit + .5 * unit * np.sin(tooth * 2.4)   # a slightly uneven edge
    edge = np.minimum(edge, upper_rim + .62 * gap)                                      # always leave dark below the teeth
    under_lip = smoothstep((d - upper_rim) / (4.5 * unit))                               # shadow cast by the upper lip
    light = (.78 + .30 * under_lip) * (.55 + .45 * arch ** .8) * tone
    tooth_colour = (palette["white"][None, None] * light[..., None]) * .9 + palette["dark"][None, None] * .1
    upper_teeth = smoothstep((edge - d) / (2.2 * unit) + .5) * smoothstep((arch - .1) / .3) * .95
    colour = colour * (1 - upper_teeth[..., None]) + tooth_colour * upper_teeth[..., None]

    # Fry's dark line under the upper lip stays: the lip's shadow on the teeth.
    lip_line = (1 - smoothstep((d - upper_rim) / (2. * unit))) * .7
    colour = colour * (1 - lip_line[..., None]) + palette["dark"][None, None] * .9 * lip_line[..., None]

    # Lower teeth: a dim sliver just above the lower lip, only when the mouth is well open.
    sliver = np.minimum(2.6 * unit, .16 * gap)
    lower_teeth = smoothstep((d - (lower_rim - sliver)) / (1.8 * unit)) * smoothstep((arch - .4) / .4) * smoothstep((gap - 10. * unit) / (10. * unit)) * .45
    lower_colour = palette["white"] * .50 + palette["dark"] * .12
    colour = colour * (1 - lower_teeth[..., None]) + lower_colour[None, None] * lower_teeth[..., None] * (1 - .8 * tongue[..., None]) + colour * lower_teeth[..., None] * .8 * tongue[..., None]

    # Inner surface of the lower lip: a darker red just inside the rim, so the lip turns into the mouth instead of ending at an edge.
    inner_lip = smoothstep((d - (lower_rim - 2.2 * unit)) / (2.2 * unit)) * .5 * smoothstep(gap / (6. * unit))
    colour = colour * (1 - inner_lip[..., None]) + (.62 * palette["red"] + .25 * palette["dark"])[None, None] * inner_lip[..., None]

    # Match the picture: the same softness as the enlarged scan, and the grain of the painted board, fixed to the head.
    colour = cv2.GaussianBlur(colour, (0, 0), softness)
    gx = (a * width).astype(np.float32) % (grain.shape[1] - 1); gy = (d + grain.shape[0] / 2).astype(np.float32) % (grain.shape[0] - 1)
    colour = colour + cv2.remap(grain, gx, gy, cv2.INTER_LINEAR) * (colour.mean(-1, keepdims=True) / 160. + .2)
    patch = warped[lo[1]:hi[1], lo[0]:hi[0]].astype(float)
    patch = patch * (1 - mask[..., None]) + colour * mask[..., None]
    result = warped.copy()
    result[lo[1]:hi[1], lo[0]:hi[0]] = np.clip(np.round(patch), 0, 255).astype(np.uint8)
    return result, alpha


IVORY_JOINS = np.array([.12, .22, .34, .5, .66, .78, .88])      # along the mouth: two broad middle teeth, narrower ones beside
IVORY_TONE = np.array([.9, .95, 1.02, 1., 1.03, .97, .93, .9])
IVORY_EDGE = np.array([0., -.6, .5, .9, .7, .3, -.5, 0.])       # each tooth ends a little higher or lower


def ivory_interior(warped, lips, rest_seam, palette, shadow, grain, softness, labiodental):
    """Third mouth: a deep dark cavity with a thin band of ivory upper teeth under the upper lip.

    The teeth are at most about a third of the opening, fade and darken toward the corners of the mouth, and are
    broken into a few dabs by faint darker joins and an uneven lower edge. The joins are added after the softening,
    so they survive it. On small openings only a faint glint shows in the middle; on F/V (labiodental, 0 to 1) the
    tooth edge rests on the lower lip. A dull red tongue dab appears low in the cavity on the widest vowels only."""
    h, w = warped.shape[:2]
    lo = np.maximum(np.floor(lips[:14].min(0)).astype(int) - 8, 0)
    hi = np.minimum(np.ceil(lips[:14].max(0)).astype(int) + 9, [w, h])
    size = (hi - lo) * 4
    mask = np.zeros((size[1], size[0]), np.uint8)
    cv2.fillPoly(mask, [np.round((np.concatenate((lips[:7], lips[7:14][::-1])) - lo) * 4).astype(np.int32)], 255)
    mask = cv2.resize(mask, tuple(hi - lo), interpolation=cv2.INTER_AREA).astype(float) / 255
    mask = cv2.GaussianBlur(mask, (0, 0), 1.6) ** 1.5
    alpha = np.zeros((h, w)); alpha[lo[1]:hi[1], lo[0]:hi[0]] = mask
    if mask.max() < .02:
        return warped.copy(), alpha

    origin = rest_seam[0]; along = rest_seam[6] - rest_seam[0]
    width = float(np.linalg.norm(along)); along /= width
    down = np.array([-along[1], along[0]])
    yy, xx = np.mgrid[lo[1]:hi[1], lo[0]:hi[0]]
    offset = np.stack([xx - origin[0], yy - origin[1]], axis=-1).astype(float)
    a, d = offset @ along / width, offset @ down
    def curve(points):
        local = points - origin
        return np.interp(a, local @ along / width, local @ down)
    upper_rim, lower_rim, seam = curve(lips[:7]), curve(lips[7:14]), curve(rest_seam)
    gap = np.maximum(lower_rim - upper_rim, 0.)
    a = np.clip(a, 0, 1)
    arch = np.sin(np.pi * a)
    unit = width / 100.

    # Cavity, as in the first render: dark under the upper lip, a little warmer toward the lower lip, deeper when wide.
    fall = smoothstep((d - upper_rim) / np.maximum(gap, 1.))[..., None]
    colour = shadow[0] * (1 - fall ** 1.6) + shadow[1] * fall ** 1.6
    colour = colour * (1 - .25 * smoothstep(gap / (22. * unit)))[..., None]
    # Tongue: a small dull red dab low in the middle, on the widest vowels only.
    tongue = smoothstep((d - (lower_rim - np.minimum(.35 * gap, 7. * unit))) / (4. * unit)) * smoothstep((arch - .6) / .3) * smoothstep((gap - 14. * unit) / (7. * unit)) * .7
    colour = colour * (1 - tongue[..., None]) + (.55 * palette["red"] + .3 * palette["dark"])[None, None] * tongue[..., None]
    colour = cv2.GaussianBlur(colour, (0, 0), softness)

    # Upper teeth. The edge is fixed to the head (it hangs from the painted seam) but never takes more than about a
    # third of the opening; on F/V it comes down to the lower lip.
    tooth = np.searchsorted(IVORY_JOINS, a)
    join = np.exp(-((a[..., None] - IVORY_JOINS) / .013) ** 2).sum(-1)               # 1 on a join, 0 inside a tooth
    edge = seam + (5.5 * arch ** .6 - 1. + IVORY_EDGE[tooth]) * unit - 1.6 * unit * join   # rounded corners at each join
    edge = np.minimum(edge, upper_rim + .36 * gap + 1.2 * unit)
    edge = edge * (1 - labiodental) + np.minimum(lower_rim - .5 * unit, upper_rim + 5. * unit) * labiodental
    showing = np.maximum(smoothstep((gap - 5. * unit) / (7. * unit)), labiodental)   # small openings: a glint at most
    sides = smoothstep((arch - .28) / .5)                                              # nothing at the corners of the mouth
    teeth = smoothstep((edge - d) / (1.6 * unit) + .5) * smoothstep((d - upper_rim) / (1.4 * unit)) * sides * showing * .96
    corner = (.5 * palette["ivory"] + .5 * palette["dark"]) * np.array([1., .95, .85])     # warm grey-brown
    light = (.86 + .14 * smoothstep((d - upper_rim) / (4. * unit))) * IVORY_TONE[tooth]
    tooth_colour = palette["ivory"][None, None] * (light * sides ** .5)[..., None] + corner[None, None] * (1 - sides ** .5)[..., None]
    tooth_colour = tooth_colour * (1 - .38 * join)[..., None] + palette["dark"][None, None] * (.2 * join)[..., None]
    layer = np.dstack([tooth_colour * teeth[..., None], teeth])
    layer = cv2.GaussianBlur(layer, (0, 0), 1.2)                                       # a brush edge, not a hard one
    colour = colour * (1 - layer[..., 3:]) + layer[..., :3]

    gx = (a * width).astype(np.float32) % (grain.shape[1] - 1); gy = (d + grain.shape[0] / 2).astype(np.float32) % (grain.shape[0] - 1)
    colour = colour + cv2.remap(grain, gx, gy, cv2.INTER_LINEAR) * (colour.mean(-1, keepdims=True) / 200. + .2)
    patch = warped[lo[1]:hi[1], lo[0]:hi[0]].astype(float)
    patch = patch * (1 - mask[..., None]) + colour * mask[..., None]
    result = warped.copy()
    result[lo[1]:hi[1], lo[0]:hi[0]] = np.clip(np.round(patch), 0, 255).astype(np.uint8)
    return result, alpha


def draw_mesh(picture, points, triangles, controls, anchors, scale):
    canvas = Image.fromarray(picture).convert("RGB")
    draw = ImageDraw.Draw(canvas)
    for a, b, c in triangles:
        draw.line([tuple(points[a] * scale), tuple(points[b] * scale), tuple(points[c] * scale), tuple(points[a] * scale)], fill=(255, 255, 255), width=1)
    for index in anchors:
        x, y = points[index] * scale
        draw.rectangle((x - 2, y - 2, x + 2, y + 2), fill=(60, 120, 255))
    colours = [(0, 255, 255)] * 7 + [(0, 140, 255)] * 7 + [(255, 0, 255)] * 4 + [(255, 255, 0)] * 7 + [(255, 150, 0)] * 7 + [(0, 255, 0)] * 6
    for index, colour in zip(controls, colours):
        x, y = points[index] * scale
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=colour, outline=(0, 0, 0))
    return canvas


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stills", type=int, nargs="*")
    parser.add_argument("--overlay", action="store_true")
    parser.add_argument("--mouth", choices=["dark", "painted", "ivory"], default="dark")
    args = parser.parse_args()
    out = args.output
    preview = bool(args.stills) or args.overlay
    out.mkdir(parents=True, exist_ok=preview)

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    annotation = json.loads(ANNOTATION_PATH.read_text(encoding="utf-8"))
    gates = json.loads(GATES_PATH.read_text(encoding="utf-8"))["gates"]
    image = np.asarray(Image.open(ROOT / "rig/painting_crop.png").convert("RGB"))
    x0, y0, x1, y1 = config["crop_xyxy"]
    scan = cv2.cvtColor(cv2.imread(str(ROOT / "source/fry_virginia_woolf_c1917.jpg")), cv2.COLOR_BGR2RGB)[y0:y1, x0:x1]
    sharp = cv2.resize(scan, (image.shape[1] * UPSCALE, image.shape[0] * UPSCALE), interpolation=cv2.INTER_LANCZOS4)
    # Working corner pixels land exactly on render corner pixels, so the mesh covers every output pixel.
    SCALE = (np.array(sharp.shape[1::-1]) - 1) / (np.array(image.shape[1::-1]) - 1)

    landmarks = np.load(ROOT / "rig/landmarks_detected.npy")
    controls = map_controls(landmarks)
    controls[:7], controls[7:14] = annotation["inner_upper"], annotation["inner_lower"]
    controls[18:25], controls[25:32] = annotation["outer_upper"], annotation["outer_lower"]
    p, t, c, anchors, stationary, _ = build_rig(image, landmarks, controls=controls)
    rest_controls = p[c[:32]]

    audio_path = ROOT / "audio/woolf_excerpt_gain11dB.wav"
    audio, rate = sf.read(ROOT / "audio/woolf_excerpt_mono16k.wav")
    duration = len(audio) / rate
    phones, words = load_alignment(ROOT / "alignment/woolf.TextGrid", duration)
    frame_count = int(np.ceil(duration * FPS - 1e-9))
    times = (np.arange(frame_count) + .5) / FPS
    envelope = voice_envelope(audio, rate, times)
    lips, pose_weights, pose_names, phone_ids = mouth_targets(phones, rest_controls, duration, envelope, painted=args.mouth != "dark")
    jaw_controls = np.mean(lips[:, 15:17] - rest_controls[None, 15:17], axis=1)
    chin_outline = p[c[32:]][None] + jaw_controls[:, None] * np.array([.3, .8, 1., 1., .8, .3])[None, :, None]
    requested = np.concatenate([lips, chin_outline], axis=1)
    speaking = np.array([phones[i]["label"] not in {"", "sil", "sp"} for i in phone_ids])
    angles, shifts = head_motion(times, envelope, speaking)

    # Lip solve: brush-aware ARAP, as in the Browning renders.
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
    rest_inverse = np.linalg.inv(edge_matrices(points, triangles))
    to_edge = np.minimum.reduce([points[:, 0] + MARGIN, w - 1 + MARGIN - points[:, 0], points[:, 1] + MARGIN])
    # 1 on the head, fading to 0 at the outer ring and down through the neck and shoulders.
    head_weight = smoothstep(to_edge / 75.) * (1 - smoothstep((points[:, 1] - 325.) / 130.))
    # Jaw: strongest at the chin, nothing above the mouth line.
    below_mouth = smoothstep(((points - rest_controls[[0, 6]].mean(0)) @ normal + 4.) / 22.)
    jaw_weight = np.exp(-np.sum(((points - JAW_CENTRE) / JAW_RADII) ** 2, axis=1)) * below_mouth

    # Mouth interior: the dark, warm colour Fry used for the line between the lips.
    seam = image[int(rest_controls[:14, 1].min()):int(rest_controls[:14, 1].max()) + 1, int(rest_controls[0, 0]) + 3:int(rest_controls[6, 0]) - 3]
    shadow = np.stack([np.percentile(seam.reshape(-1, 3), 20, axis=0) * .8, np.percentile(seam.reshape(-1, 3), 45, axis=0) * .9])
    rest_gap = float(np.mean((rest_controls[9:12] - rest_controls[2:5]) @ normal))
    palette = mouth_palette(image, rest_controls)
    # Ivory for the third mouth: the lightest warm paint on the face and throat (nose highlight, throat).
    warm = np.concatenate([image[205:236, 166:180].reshape(-1, 3), image[325:346, 200:231].reshape(-1, 3)]).astype(float)
    warm = warm[(warm[:, 0] >= warm[:, 1]) & (warm[:, 1] >= warm[:, 2])]
    palette["ivory"] = np.median(warm[warm.sum(1) > np.percentile(warm.sum(1), 75)], axis=0)
    # Grain: the fine texture of a patch of painted cheek, at render scale, with its broad colour removed.
    cheek = sharp[int(222 * SCALE[1]):int(256 * SCALE[1]), int(232 * SCALE[0]):int(282 * SCALE[0])].astype(np.float32)
    grain = cv2.GaussianBlur(cheek, (0, 0), 1.2) - cv2.GaussianBlur(cheek, (0, 0), 5.)
    softness = 1.15 * float(np.mean(SCALE)) * (x1 - x0) / image.shape[1] * 1.0 + .6   # about the blur of the enlarged scan
    seam_ids = c[:14]

    def frame(index, previous):
        solved, log = solver.solve(requested[index], initial=previous)
        row = geometry_metrics(p, t, solved, c, anchors, requested[index], length, normal, log)
        lip_solve_pass = passes_geometry(row, gates)
        moved = np.vstack([solved, ring])
        opening = max(float(np.mean((requested[index][9:12] - requested[index][2:5]) @ normal)) - rest_gap, 0.)
        moved = moved + (JAW_DROP_PER_OPENING * opening * jaw_weight)[:, None] * normal
        theta = np.deg2rad(angles[index])
        rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        rigid = (moved - NECK_PIVOT) @ rotation.T + NECK_PIVOT + shifts[index]
        moved = moved + head_weight[:, None] * (rigid - moved)
        warped, owner, _ = inverse_warp(sharp, points * SCALE, moved * SCALE, triangles)
        lip_points = moved[c[:32]] * SCALE
        gap = float(np.mean((moved[c[9:12]] - moved[c[2:5]]) @ normal))
        closure = float(np.clip(1 - gap / length / .06, 0, 1))
        if args.mouth != "dark":
            # The painted seam carried by the head motion alone: where the upper teeth hang.
            seam_rest = (points[seam_ids[:7]] + points[seam_ids[7:14]]) / 2
            seam_rigid = (seam_rest - NECK_PIVOT) @ rotation.T + NECK_PIVOT + shifts[index]
            seam_head = seam_rest + ((head_weight[seam_ids[:7]] + head_weight[seam_ids[7:14]]) / 2)[:, None] * (seam_rigid - seam_rest)
            if args.mouth == "painted":
                rendered, alpha = painted_interior(warped, lip_points, seam_head * SCALE, palette, grain, softness)
            if args.mouth == "ivory":
                rendered, alpha = ivory_interior(warped, lip_points, seam_head * SCALE, palette, shadow, grain, softness,
                                                 float(pose_weights[index][pose_names.index("labiodental")]))
        else:
            rendered, alpha = dark_interior(warped, lip_points, shadow)
        rendered, _ = compressed_lip_contact(rendered, lip_points, closure)
        determinant = np.linalg.det(edge_matrices(moved, triangles) @ rest_inverse)
        phone = phones[int(phone_ids[index])]["label"] or "sil"
        word = next((x["label"] for x in words if x["start"] <= times[index] < x["end"]), "")
        row = dict(frame=index, time_seconds=float(times[index]), word=word, phone=phone,
                   pose=pose_names[int(np.argmax(pose_weights[index]))], closed_weight=float(pose_weights[index][pose_names.index("closed")]),
                   lip_gap_px=gap, lip_opening_px=gap - rest_gap, voice_envelope=float(envelope[index]), head_angle_degrees=float(angles[index]),
                   lip_solve_min_determinant=row["min_determinant"], lip_solve_foldovers=row["foldovers"], solver_status=row["solver_status"],
                   solver_iterations=row["iterations"], linear_residual=row["linear_residual"], tracking_rmse=row["tracking_rmse"],
                   tracking_max=row["tracking_max"], anchor_error=row["anchor_error"], lip_solve_pass=lip_solve_pass,
                   min_determinant=float(determinant.min()), foldovers=int(np.sum(determinant <= 0)),
                   uncovered_pixels=int(np.sum(owner < 0)), interior_area_px=float(alpha.sum()))
        row["accepted"] = bool(lip_solve_pass and row["foldovers"] == 0 and row["min_determinant"] > gates["min_determinant"] and row["uncovered_pixels"] == 0)
        return rendered, solved, row, moved

    cv2.setNumThreads(1)
    if args.overlay:
        widest = int(np.argmax(np.mean((lips[:, 9:12] - lips[:, 2:5]) @ normal, axis=1)))
        draw_mesh(sharp, points, triangles, c, anchors, SCALE).save(out / "mesh_overlay_rest.png")
        rendered, _, row, moved = frame(widest, p.copy())
        draw_mesh(rendered, moved, triangles, c, anchors, SCALE).save(out / "mesh_overlay_widest_open.png")
        box = (int(140 * SCALE[0]), int(215 * SCALE[1]), int(275 * SCALE[0]), int(335 * SCALE[1]))
        for name in ("mesh_overlay_rest", "mesh_overlay_widest_open"):
            crop = Image.open(out / f"{name}.png").crop(box)
            crop.resize((crop.width * 3, crop.height * 3), Image.Resampling.LANCZOS).save(out / f"{name}_mouth.png")
        print(json.dumps(dict(vertices=len(points), triangles=len(triangles), lip_solve_vertices=len(p), lip_solve_triangles=len(t),
                              anchors=len(anchors), mouth_width_px=length, widest_frame=row), indent=1))
        return
    if args.stills:
        for index in args.stills:
            rendered, _, row, _ = frame(index, p.copy())
            Image.fromarray(rendered).save(out / f"still_{index:04d}.png")
            print(row, flush=True)
        return

    writer = cv2.VideoWriter(str(out / "portrait_silent.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, sharp.shape[1::-1])
    if not writer.isOpened():
        raise RuntimeError("Could not open the video writer")
    previous, rows, started = p.copy(), [], time.perf_counter()
    for index in range(frame_count):
        rendered, previous, row, _ = frame(index, previous)
        rows.append(row)
        writer.write(cv2.cvtColor(rendered, cv2.COLOR_RGB2BGR))
        if index % 90 == 0:
            print(f"rendered {index}/{frame_count}", flush=True)
    writer.release()
    with (out / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        table = csv.DictWriter(f, fieldnames=list(rows[0])); table.writeheader(); table.writerows(rows)

    subprocess.run([str(FFMPEG.resolve()), "-v", "error", "-nostdin", "-y", "-i", str(out / "portrait_silent.mp4"), "-i", str(audio_path.resolve()),
                    "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(out / "woolf_speaking.mp4")], check=True)

    # How closed the lips are on each B/P/M, against the frames around it.
    gaps = np.array([r["lip_gap_px"] for r in rows])
    bilabials = []
    for phone in phones:
        if phone["label"] in BILABIALS:
            middle = (phone["start"] + phone["end"]) / 2
            at = int(np.clip(round(middle * FPS - .5), 0, frame_count - 1))
            word = next((x["label"] for x in words if x["start"] <= middle < x["end"]), "")
            bilabials.append(dict(phone=phone["label"], word=word, time_seconds=round(middle, 3), frame=at, lip_gap_px=float(gaps[at]),
                                  minimum_gap_within_2_frames_px=float(gaps[max(at - 2, 0):at + 3].min()),
                                  largest_gap_within_5_frames_px=float(gaps[max(at - 5, 0):at + 6].max())))
    save_json(out / "summary.json", dict(
        label=config["label"],
        portrait="Virginia Woolf by Roger Fry, c. 1917, oil on board", frames=len(rows), fps=FPS, duration_seconds=duration,
        resolution=list(sharp.shape[1::-1]), render_seconds=time.perf_counter() - started,
        excerpt=config["excerpt"], audio_in_video=str(audio_path).replace("\\", "/") + " (cut from the original recording, 11 dB gain, no filtering, no synthesis)",
        painting_sha256=digest(ROOT / "source/fry_virginia_woolf_c1917.jpg"), recording_sha256=digest(ROOT / "source/woolf_craftsmanship_1937_original.flac"),
        alignment_sha256=digest(ROOT / "alignment/woolf.TextGrid"),
        gates=dict(thresholds=gates, frames_accepted=sum(r["accepted"] for r in rows), failed_frames=[r["frame"] for r in rows if not r["accepted"]],
                   foldovers=sum(r["foldovers"] for r in rows), min_determinant=min(r["min_determinant"] for r in rows),
                   lip_solve_foldovers=sum(r["lip_solve_foldovers"] for r in rows), lip_solve_min_determinant=min(r["lip_solve_min_determinant"] for r in rows),
                   solver_not_converged=sum(r["solver_status"] != "converged" for r in rows), max_solver_iterations=max(r["solver_iterations"] for r in rows),
                   max_tracking_rmse=max(r["tracking_rmse"] for r in rows), max_tracking_max=max(r["tracking_max"] for r in rows),
                   max_anchor_error=max(r["anchor_error"] for r in rows), max_linear_residual=max(r["linear_residual"] for r in rows),
                   uncovered_pixels=sum(r["uncovered_pixels"] for r in rows)),
        head_angle_range_degrees=[min(r["head_angle_degrees"] for r in rows), max(r["head_angle_degrees"] for r in rows)],
        painted_lip_gap_px=rest_gap, max_lip_opening_px=max(r["lip_opening_px"] for r in rows), bilabials=bilabials,
        motion="MFA phones mapped to the project's authored visemes; 67 ms smoothing; B/P/M get an 80% closed pose with a 40 ms plateau and 45 ms ramps; "
               "vowel opening scaled 60-100% by loudness; jaw follows lip opening; head tilts on stressed syllables over a slow sway. "
               "All of it is authored or derived from the audio; none of it is measured from Virginia Woolf.",
        mouth=args.mouth, palette={k: [float(x) for x in v] for k, v in palette.items()},
        interior=("Painted interior in colours sampled from the portrait: dark cavity, upper teeth fixed to the head and mostly in shadow, "
                  "a sliver of lower teeth and a hint of tongue on the lower lip rim; blurred to the scan's softness with the board's grain. "
                  "Lip poses keep the painted lip thickness and the closed pose keeps 97% of the mouth width.") if args.mouth == "painted"
                 else ("Deep dark cavity as in the first render, with a thin band of warm ivory upper teeth (colour of the lightest warm paint on the "
                       "nose and throat) in separate dabs under the upper lip, fixed to the head, at most about a third of the opening; a faint glint on "
                       "small openings; tooth edge on the lower lip for F/V; a dull red tongue dab on the widest vowels. Lip poses as in 'painted'.") if args.mouth == "ivory"
                 else "Dark recess in the colour of the painted line between the lips; no teeth.",
        human_review="Not reviewed by a person. Lip timing is machine-aligned; lip controls were placed by image inspection."))
    print(json.dumps(json.loads((out / "summary.json").read_text())["gates"], indent=1))


if __name__ == "__main__":
    main()
