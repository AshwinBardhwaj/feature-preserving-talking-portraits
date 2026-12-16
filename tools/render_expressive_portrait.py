"""Speech-coupled animation of any landmarked portrait in portraits.styles (Browning included).

One code path for every painting: the lip solve and dark mouth interior of tools/render_browning_head.py,
the brush-aware (directional) ARAP stiffness, and on top of it the speech-coupled head, brow, blink, gaze,
cheek and jaw motion of portraits.speech_motion, applied through portraits.expressive_render.FaceFields
placed from the MediaPipe landmarks. Every channel is a function of the audio, its alignment and a seed.

Geometry gates are those of the earlier renders (no foldovers, smallest triangle determinant, uncovered
pixels, solver status) plus the strain in the band where the head motion fades out and the motion of the
eye corners relative to the head. Per-frame control curves are saved for figures.

Run from the project root, for example:
  PYTHONPATH=src .venv-animation/Scripts/python tools/render_expressive_portrait.py renoir_samary --output runs/expressive-styles-001/renoir_samary
  PYTHONPATH=src .venv-animation/Scripts/python tools/render_expressive_portrait.py browning --output runs/browning_1889/expressive-001
Add --stills 20 60 to write single frames instead of the video.
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import render_browning_head as browning
from portraits import styles
from portraits.arap import Solver
from portraits.brushstroke import triangle_stiffness
from portraits.composite import compressed_lip_contact
from portraits.expressive_render import AMPLITUDE, FaceFields
from portraits.gallery import ART_CLIPS, build_rig, map_controls, portrait_controls
from portraits.io import save_json
from portraits.mesh import edge_matrices, triangulate
from portraits.speech_motion import follow_mouth, motion_controls, save_controls, smoothstep
from portraits.warp import inverse_warp

FPS = 30
UPSCALE = 2
MARGIN = 60.
EYE_LANDMARKS = {"left": dict(corners=[33, 133], upper=[160, 159, 158], lower=[144, 145, 153], iris=[468, 469, 470, 471, 472], brow=[70, 63, 105, 66, 107], cheek=205),
                 "right": dict(corners=[362, 263], upper=[385, 386, 387], lower=[380, 374, 373], iris=[473, 474, 475, 476, 477], brow=[336, 296, 334, 293, 300], cheek=425)}
FEMALE_CLIP = dict(audio="data/audio/female_clip/corpus/clip02.wav", timing="data/audio/female_clip/alignment-smooth-001/timing.json",
                   credit="LibriSpeech excerpt; see data/audio/female_clip/CREDITS.txt")
# Which recording drives which painting, and per-painting settings. ``jaw`` scales the jaw drop (low where a
# hand rests on the chin); ``speech_end`` and ``clip_seconds`` trim a recording.
PORTRAITS = {
    "browning": dict(audio="runs/browning_1889/browning_clean.wav", phones=None, speech_end=36.2, clip_seconds=37.0,
                     max_opening=1., neck_pivot=(235., 470.), jaw_centre=(338., 392.), jaw_radii=(62., 70.), fade_start=395., fade_length=150.,
                     credit="Robert Browning, Edison cylinder, 1889; cleaned by tools/clean_browning_audio.py; alignment not trusted, so events come from loudness"),
    "renoir_samary": dict(FEMALE_CLIP, jaw=.45),
    "van_gogh_1887": dict(ravdess="03-01-01-01-02-01-07"),
    "van_gogh": dict(ravdess=ART_CLIPS["van_gogh"]),
    "rembrandt": dict(ravdess=ART_CLIPS["rembrandt"]),
    "mona_lisa": dict(ravdess=ART_CLIPS["mona_lisa"]),
    "young_woman": dict(ravdess=ART_CLIPS["young_woman"]),
}


def load_speech(setting):
    """Audio samples, rate, phones (or None), words and a credit line for one painting."""
    if "ravdess" in setting:
        manifest = json.loads(Path("data/motion/ravdess/prepared/manifest.json").read_text())
        clip = next(c for c in manifest["clips"] if c["id"] == setting["ravdess"])
        audio, rate = sf.read(clip["audio_path"])
        return audio, rate, clip["phones"], [], Path(clip["audio_path"]), f"RAVDESS actor {clip['speaker']} (Livingstone & Russo 2018, CC BY-NC-SA 4.0): {clip['transcript']}"
    audio, rate = sf.read(setting["audio"])
    if "timing" in setting:
        timing = json.loads(Path(setting["timing"]).read_text(encoding="utf-8"))
        return audio, rate, timing["phones"], timing["words"], Path(setting["audio"]), setting["credit"]
    return audio, rate, None, [], Path(setting["audio"]), setting["credit"]


def eyes_from_landmarks(landmarks):
    """Eye, brow and cheek anchors for FaceFields. A far eye much narrower than the near one (a face in
    near profile) is left out: its landmarks are guesses and moving it would smear paint."""
    eyes, brows, cheeks = {}, {}, {}
    widths = {name: np.linalg.norm(landmarks[ids["corners"][1], :2] - landmarks[ids["corners"][0], :2]) for name, ids in EYE_LANDMARKS.items()}
    for name, ids in EYE_LANDMARKS.items():
        if widths[name] < .6 * max(widths.values()):
            continue
        eyes[name] = {key: landmarks[ids[key], :2].astype(float) for key in ("corners", "upper", "lower", "iris")}
        brows[name] = landmarks[ids["brow"], :2].astype(float)
        cheeks[name] = landmarks[ids["cheek"], :2].astype(float)
    return eyes, brows, cheeks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("portrait", choices=list(PORTRAITS))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--stills", type=int, nargs="*")
    parser.add_argument("--geometry-only", action="store_true",
                        help="re-solve every frame of an existing run without drawing it and write geometry_recheck.csv/json there")
    parser.add_argument("--ffmpeg", type=Path, default=Path(".tools/ffmpeg-bin/ffmpeg.exe"))
    parser.add_argument("--audio", help="another recording for this painting (WAV); give --timing with it")
    parser.add_argument("--timing", help="timing.json (phones, words) aligned to --audio")
    parser.add_argument("--credit", help="credit line for --audio")
    args = parser.parse_args()
    name, setting, out = args.portrait, PORTRAITS[args.portrait], args.output
    if args.audio:
        if not args.timing:
            parser.error("--audio needs --timing")
        setting = {k: v for k, v in setting.items() if k not in ("ravdess", "audio", "timing", "credit", "speech_end", "clip_seconds", "phones")}
        setting.update(audio=args.audio, timing=args.timing, credit=args.credit or args.audio)
    out.mkdir(parents=True, exist_ok=bool(args.stills) or args.geometry_only)

    image = styles.working_image(name)
    sharp = styles.detail_image(name, UPSCALE)
    SCALE = (np.array(sharp.shape[1::-1]) - 1) / (np.array(image.shape[1::-1]) - 1)
    landmarks = styles.landmarks(name)
    if name == "browning":
        config = json.loads(Path("configs/browning_1889.json").read_text(encoding="utf-8"))
        controls = map_controls(landmarks)
        mouth = config["mouth_annotation"]
        controls[:7], controls[7:14] = mouth["inner_upper"], mouth["inner_lower"]
        controls[18:25], controls[25:32] = mouth["outer_upper"], mouth["outer_lower"]
    else:
        controls = portrait_controls(name, landmarks)
    p, t, c, anchors, stationary, region = build_rig(image, landmarks, controls=controls)
    rest_controls = p[c[:32]]
    tangent = rest_controls[6] - rest_controls[0]
    length = float(np.linalg.norm(tangent)); tangent /= length
    normal = np.array([-tangent[1], tangent[0]])

    audio, rate, phones, words, audio_path, credit = load_speech(setting)
    if audio.ndim == 2:
        audio = audio.mean(1)
    duration = len(audio) / rate
    clip_seconds = min(setting.get("clip_seconds", duration), duration)
    speech_end = setting.get("speech_end")
    curves = motion_controls(audio, rate, FPS, phones, words, seed=args.seed, speech_end=speech_end)
    times = curves["time_seconds"]
    frame_count = min(int(clip_seconds * FPS), len(times))
    browning.FPS, browning.SPEECH_END = FPS, speech_end or duration
    envelope = browning.voice_envelope(audio, rate, times) * (times < (speech_end or duration))
    mouth_phones = phones if phones is not None else browning.first_render.load_phones(browning.ROOT / "alignment-denoised", duration)[0]
    lips, pose_weights, pose_names = browning.mouth_targets(mouth_phones, rest_controls, duration, envelope)
    # Keep the widest opening modest relative to the mouth: a painted mouth opened far reads as a hole.
    widest = float(np.max(np.mean((lips[:, 9:12] - lips[:, 2:5]) @ normal, axis=1)) - np.mean((rest_controls[9:12] - rest_controls[2:5]) @ normal))
    lips = rest_controls[None] + min(1., setting.get("max_opening", .2) * length / max(widest, 1e-9)) * (lips - rest_controls[None])
    jaw_controls = np.mean(lips[:, 15:17] - rest_controls[None, 15:17], axis=1)
    chin_outline = p[c[32:]][None] + jaw_controls[:, None] * np.array([.3, .8, 1., 1., .8, .3])[None, :, None]
    requested = np.concatenate([lips, chin_outline], axis=1)
    rest_gap = float(np.mean((rest_controls[9:12] - rest_controls[2:5]) @ normal))
    opening_px = np.maximum(np.mean((requested[:, 9:12] - requested[:, 2:5]) @ normal, axis=1) - rest_gap, 0.)
    wide = pose_weights[:, pose_names.index("wide")]
    jaw_curve, cheek_curve = follow_mouth(opening_px / max(opening_px.max(), 1e-9), wide, FPS)
    curves["mouth_opening"], curves["jaw"], curves["cheek"] = opening_px / max(opening_px.max(), 1e-9), jaw_curve, cheek_curve

    stiffness, metric, _ = triangle_stiffness(image, p, t, mode="anisotropic")
    area = np.linalg.det(edge_matrices(p, t)) / 2
    stiffness /= np.average(stiffness[~stationary], weights=area[~stationary])
    solver = Solver(p, t, c, anchors, length, 100, weights=stiffness, metrics=metric)

    # Render mesh: the lip-solve mesh, a ring of fixed points outside the picture, and a fine grid over the eyes and brows.
    h, w = image.shape[:2]
    eyes, brows, cheeks = eyes_from_landmarks(landmarks)
    xs, ys = np.arange(-MARGIN, w + MARGIN + 1, 40.), np.arange(-MARGIN, h, 40.)
    ring = np.array([(x, -MARGIN) for x in xs] + [(side, y) for y in ys[1:] for side in (-MARGIN, w - 1 + MARGIN)])
    extra = []
    for key, eye in eyes.items():
        stack = np.vstack([eye["corners"], eye["upper"], eye["lower"], eye["iris"], brows[key]])
        width = np.linalg.norm(eye["corners"][1] - eye["corners"][0])
        step = max(width / 7, 2.5)
        lo, hi = stack.min(0) - .5 * width, stack.max(0) + .6 * width
        extra += [eye["corners"], eye["upper"], eye["lower"], eye["iris"][:1],
                  np.array([(x, y) for y in np.arange(lo[1], hi[1], step) for x in np.arange(lo[0], hi[0], step)])]
    extra = np.vstack(extra)
    extra = extra[(extra[:, 0] > 1) & (extra[:, 0] < w - 2) & (extra[:, 1] > 1) & (extra[:, 1] < h - 2)]
    extra = extra[[cv2.pointPolygonTest(region, (float(x), float(y)), True) < -3 for x, y in extra]]
    kept = []
    for q in extra:      # keep points clear of the existing mesh and of each other
        if np.min(np.linalg.norm(p - q, axis=1)) > 2. and all(np.linalg.norm(q - k) > 1.5 for k in kept[-400:]):
            kept.append(q)
    extra = np.array(kept)
    points = np.vstack([p, ring, extra])
    triangles = triangulate(points)
    fields = FaceFields(points, eyes, brows, cheeks)
    eye_width = fields.eye_width
    eye_corner_ids = np.array([int(np.argmin(np.linalg.norm(points - corner, axis=1))) for eye in eyes.values() for corner in eye["corners"]])

    face_height = float(np.linalg.norm(landmarks[152, :2] - landmarks[10, :2]))
    chin = landmarks[152, :2].astype(float)
    fade_start = setting.get("fade_start", chin[1] + .05 * face_height)
    fade_length = setting.get("fade_length", .75 * face_height)
    pivot = np.array(setting.get("neck_pivot", (landmarks[[10, 152], 0].mean(), chin[1] + .4 * face_height)))
    jaw_centre = np.array(setting.get("jaw_centre", .35 * rest_controls[10] + .65 * chin))
    jaw_radii = np.array(setting.get("jaw_radii", (1.0 * length, 1.15 * length)))
    to_edge = np.minimum.reduce([points[:, 0] + MARGIN, w - 1 + MARGIN - points[:, 0], points[:, 1] + MARGIN])
    head_weight = smoothstep(to_edge / 75.) * (1 - smoothstep((points[:, 1] - fade_start) / fade_length))
    offset = (points - jaw_centre) / jaw_radii
    below_mouth = smoothstep(((points - rest_controls[[0, 6]].mean(0)) @ normal + 4.) / 22.)
    jaw_weight = np.exp(-np.sum(offset ** 2, axis=1)) * below_mouth
    jaw_gain = browning.JAW_DROP_PER_OPENING * setting.get("jaw", 1.)
    slit = image[int(rest_controls[:14, 1].min()) - 1:int(rest_controls[:14, 1].max()) + 2, int(rest_controls[:14, 0].min()):int(rest_controls[:14, 0].max()) + 1]
    shadow = np.stack([np.percentile(slit.reshape(-1, 3), 15, axis=0) * .5, np.percentile(slit.reshape(-1, 3), 65, axis=0) * .62])
    angle = AMPLITUDE["head_roll_degrees"] * curves["head_roll"]
    shift = np.stack([AMPLITUDE["head_dx_eye_widths"] * eye_width * curves["head_dx"], AMPLITUDE["head_dy_eye_widths"] * eye_width * curves["head_dy"]], axis=1)
    fade_band = np.any(head_weight[triangles] > .02, axis=1) & np.any(head_weight[triangles] < .98, axis=1)
    rest_inverse = np.linalg.inv(edge_matrices(points, triangles))

    def head_pose(vertices, index):
        theta = np.deg2rad(angle[index])
        rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        return vertices + head_weight[:, None] * ((vertices - pivot) @ rotation.T + pivot + shift[index] - vertices)

    def frame(index, previous):
        solved, log = solver.solve(requested[index], initial=previous)
        moved = np.vstack([solved, ring, extra])
        moved = moved + (jaw_gain * opening_px[index] * jaw_weight)[:, None] * normal
        attached = head_pose(moved, index)[eye_corner_ids]       # where the eye corners sit if only the head moves
        moved = moved + fields.displacement(curves["brow"][index], curves["blink"][index], (curves["gaze_x"][index], curves["gaze_y"][index]),
                                            float(np.clip(cheek_curve[index], -1, 1)))
        before = moved
        moved = head_pose(moved, index)
        jacobian = edge_matrices(moved, triangles) @ rest_inverse
        determinant = np.linalg.det(jacobian)
        head_only = edge_matrices(moved, triangles)[fade_band] @ np.linalg.inv(edge_matrices(before, triangles)[fade_band])
        geometry = dict(min_determinant=float(determinant.min()), foldovers=int(np.sum(determinant <= 0)),
                        # Strain of the head pose alone where it fades into the fixed border (the gate of the earlier renders).
                        head_fade_strain=float(np.linalg.norm(head_only - np.eye(2), axis=(1, 2)).max()),
                        # Everything in that band, lips, jaw and beard included: larger wherever the mouth lies inside the band.
                        max_boundary_strain=float(np.linalg.norm(jacobian[fade_band] - np.eye(2), axis=(1, 2)).max()),
                        eye_head_attachment_error=float(np.linalg.norm(moved[eye_corner_ids] - attached, axis=1).max()), solver_status=log["status"])
        if args.geometry_only:
            return None, solved, dict(frame=index, time_seconds=float(times[index]), **geometry)
        warped, owner, _ = inverse_warp(sharp, points * SCALE, moved * SCALE, triangles)
        lip_points = moved[c[:32]] * SCALE
        gap = float(np.mean((moved[c[9:12]] - moved[c[2:5]]) @ normal) / length)
        closure = float(np.clip(1 - gap / .06, 0, 1))
        rendered, alpha = browning.dark_interior(warped, lip_points, shadow)
        rendered, _ = compressed_lip_contact(rendered, lip_points, closure)
        row = dict(frame=index, time_seconds=float(times[index]), head_angle_degrees=float(angle[index]), head_dx_px=float(shift[index, 0]),
                   head_dy_px=float(shift[index, 1]), brow=float(curves["brow"][index]), blink=float(curves["blink"][index]),
                   gaze_x=float(curves["gaze_x"][index]), lip_opening_px=float(opening_px[index]), loudness=float(curves["loudness"][index]),
                   uncovered_pixels=int(np.sum(owner < 0)), interior_area_px=float(alpha.sum()), **geometry)
        return rendered, solved, row

    cv2.setNumThreads(1)
    if args.geometry_only:
        previous, rows = p.copy(), []
        for index in range(frame_count):
            _, previous, row = frame(index, previous)
            rows.append(row)
        with (out / "geometry_recheck.csv").open("w", newline="", encoding="utf-8") as f:
            table = csv.DictWriter(f, fieldnames=list(rows[0])); table.writeheader(); table.writerows(rows)
        result = dict(portrait=name, frames=len(rows), seed=args.seed, foldovers=sum(r["foldovers"] for r in rows),
                      min_determinant=min(r["min_determinant"] for r in rows), max_head_fade_strain=max(r["head_fade_strain"] for r in rows),
                      max_boundary_strain_all_motion=max(r["max_boundary_strain"] for r in rows),
                      max_eye_head_attachment_error=max(r["eye_head_attachment_error"] for r in rows),
                      solver_line_search_stops=sum(r["solver_status"] == "line_search_failed" for r in rows),
                      note="Same solve as the render, frame by frame, without drawing. head_fade_strain is the head pose alone in the band where it "
                           "fades into the fixed border; max_boundary_strain_all_motion also counts lips, jaw and beard inside that band.")
        save_json(out / "geometry_recheck.json", result)
        print(json.dumps(result, indent=2))
        return
    if args.stills:
        for index in args.stills:
            rendered, _, row = frame(index, p.copy())
            Image.fromarray(rendered).save(out / f"still_{index:04d}.png")
            print(row, flush=True)
        return
    (out / "frames").mkdir()
    writer = cv2.VideoWriter(str(out / "portrait_silent.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, sharp.shape[1::-1])
    if not writer.isOpened():
        raise RuntimeError("Could not open the video writer")
    previous, rows = p.copy(), []
    for index in range(frame_count):
        rendered, previous, row = frame(index, previous)
        rows.append(row)
        writer.write(cv2.cvtColor(rendered, cv2.COLOR_RGB2BGR))
        Image.fromarray(rendered).save(out / "frames" / f"{index:04d}.jpg", quality=90)
        if index % 60 == 0:
            print(f"{name}: rendered {index}/{frame_count}", flush=True)
    writer.release()
    with (out / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        table = csv.DictWriter(f, fieldnames=list(rows[0])); table.writeheader(); table.writerows(rows)
    for key in list(curves):
        if key != "events":
            curves[key] = curves[key][:frame_count]
    save_controls(out / "controls", curves)
    filters = ["-af", f"afade=t=out:st={speech_end}:d={clip_seconds - speech_end}"] if speech_end else []
    subprocess.run([str(args.ffmpeg.resolve()), "-v", "error", "-nostdin", "-y", "-i", str(out / "portrait_silent.mp4"), "-i", str(audio_path.resolve()),
                    "-map", "0:v:0", "-map", "1:a:0", "-t", str(frame_count / FPS), *filters, "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(out / f"{name}_speaking.mp4")], check=True)
    peak = lambda key: max(abs(r[key]) for r in rows)
    save_json(out / "summary.json", dict(
        status="REVIEW_REQUIRED", portrait=name, title=styles.PAINTINGS[name]["title"], frames=len(rows), fps=FPS, duration_seconds=len(rows) / FPS,
        resolution=list(sharp.shape[1::-1]), seed=args.seed, audio=str(audio_path), audio_credit=credit,
        foldovers=sum(r["foldovers"] for r in rows), uncovered_pixels=sum(r["uncovered_pixels"] for r in rows),
        min_determinant=min(r["min_determinant"] for r in rows), max_head_fade_strain=peak("head_fade_strain"),
        max_boundary_strain=peak("max_boundary_strain"),
        max_eye_head_attachment_error=peak("eye_head_attachment_error"),
        solver_failures=sum(r["solver_status"] == "line_search_failed" for r in rows),
        head_angle_range_degrees=[min(r["head_angle_degrees"] for r in rows), max(r["head_angle_degrees"] for r in rows)],
        max_head_shift_px=[peak("head_dx_px"), peak("head_dy_px")], max_lip_opening_px=peak("lip_opening_px"),
        eyes_animated=list(eyes), eye_width_px=eye_width, max_brow_raise_px=AMPLITUDE["brow_eye_widths"] * eye_width * peak("brow"),
        max_gaze_px=AMPLITUDE["gaze_eye_widths"] * eye_width * peak("gaze_x"), max_blink_closure=AMPLITUDE["blink_closure"] * peak("blink"),
        amplitude=AMPLITUDE, events=curves["events"],
        motion="Lips: aligned visemes gated and supplemented by loudness (as tools/render_browning_head.py). Jaw and cheeks follow the lips. "
               "Head, brows, blinks and glances: authored rules driven by the audio and its alignment, seeded (portraits.speech_motion). "
               "Not measured from the sitter or the speaker.",
        interior="Dark recess in the portrait's own shadow colour; no teeth.",
        human_review="Lip timing is machine-aligned and not validated; playback has not been watched by a person."))
    print(json.dumps({k: v for k, v in json.loads((out / "summary.json").read_text()).items() if k not in ("events", "amplitude")}, indent=2))


if __name__ == "__main__":
    main()
