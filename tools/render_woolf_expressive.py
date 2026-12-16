"""Virginia Woolf with the speech-coupled motion, moving the figure and not the background.

Combines the two existing render paths:
  - tools/render_woolf_head.py: the Woolf rig, the aligned-phone lip targets with the "painted" lip poses,
    and the ivory mouth interior (speaking-003);
  - tools/render_expressive_portrait.py / portraits.speech_motion: head settling per phrase, nods on stressed
    syllables, brows on pitch accents, blinks and glances in pauses, cheeks following the lips.

What is new here is that the background does not move. The earlier renders warped the whole picture, so
everything above the shoulders moved with the head, background included. Here the picture is two layers: the
figure (a silhouette from GrabCut seeded with the face landmarks) is warped as before and laid over a fixed
background plate. The plate is the untouched painting, with a rim just inside the silhouette filled in from the
surrounding background (cv2.inpaint), because the head uncovers a few pixels of it as it moves. Those few
uncovered pixels are the only background pixels that are not Fry's paint.

Run from the project root:
  PYTHONPATH=src .venv-animation/Scripts/python tools/render_woolf_expressive.py --output runs/woolf_1937/speaking-004
  --mask-preview       write the silhouette and head-weight previews into the output folder and stop
  --stills 113 400     write those frames as PNGs and stop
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
from scipy.ndimage import binary_fill_holes

sys.path.insert(0, str(Path(__file__).parent))
import render_woolf_head as woolf
from render_expressive_portrait import eyes_from_landmarks
from portraits.arap import Solver
from portraits.brushstroke import triangle_stiffness
from portraits.composite import compressed_lip_contact
from portraits.expressive_render import AMPLITUDE, GATES, FaceFields
from portraits.gallery import build_rig, map_controls
from portraits.io import save_json
from portraits.mesh import edge_matrices, triangulate
from portraits.speech_motion import follow_mouth, motion_controls, save_controls, smoothstep
from portraits.warp import inverse_warp

ROOT, FPS, UPSCALE, MARGIN = woolf.ROOT, woolf.FPS, woolf.UPSCALE, woolf.MARGIN
RIM = 16            # working pixels inside the silhouette that the background plate fills in


def figure_silhouette(image, landmarks):
    """Head, hair and body against the painted background (bool mask), by GrabCut seeded from the face."""
    h, w = image.shape[:2]
    face = cv2.convexHull(landmarks[:, :2].astype(np.float32)).astype(np.int32)
    x, y, fw, fh = cv2.boundingRect(face)
    seed = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
    # Probably figure: a generous ellipse around the head and hair, and everything below the chin.
    cv2.ellipse(seed, (x + fw // 2, y + int(.3 * fh)), (int(.95 * fw), int(.95 * fh)), 0, 0, 360, int(cv2.GC_PR_FGD), -1)
    seed[y + fh + 25:] = cv2.GC_PR_FGD
    # Certainly background: the top edge and the side edges above the shoulders.
    seed[:5] = cv2.GC_BGD
    seed[:y + fh, :8] = cv2.GC_BGD
    seed[:y + fh, w - 8:] = cv2.GC_BGD
    # Certainly figure: the face, and the middle of the chest.
    inner = np.zeros((h, w), np.uint8); cv2.fillConvexPoly(inner, face, 1)
    seed[cv2.erode(inner, np.ones((9, 9), np.uint8)) > 0] = cv2.GC_FGD
    seed[y + fh + 60:, x:x + fw] = cv2.GC_FGD
    cv2.setRNGSeed(0)
    cv2.grabCut(cv2.cvtColor(image, cv2.COLOR_RGB2BGR), seed, None, np.zeros((1, 65)), np.zeros((1, 65)), 8, cv2.GC_INIT_WITH_MASK)
    mask = ((seed == cv2.GC_FGD) | (seed == cv2.GC_PR_FGD)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    count, labels = cv2.connectedComponents(mask)
    mask = labels == labels[int(landmarks[1, 1]), int(landmarks[1, 0])]      # the piece that holds the nose
    return binary_fill_holes(mask)


def background_plate(sharp, silhouette, scale):
    """The painting with a rim inside the figure's edge filled from the background around it, and the figure's
    soft matte, both at render size. Only the rim can ever be uncovered; the rest of the figure is left as it is."""
    size = sharp.shape[1::-1]
    figure = cv2.resize(silhouette.astype(np.uint8), size, interpolation=cv2.INTER_LINEAR)
    grown = cv2.dilate(figure, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))          # keep the figure's edge colours out of the fill
    core = cv2.erode(figure, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(RIM * scale) + 1,) * 2))
    plate = cv2.inpaint(sharp, ((grown > 0) & (core == 0)).astype(np.uint8), 7, cv2.INPAINT_TELEA)
    matte = cv2.GaussianBlur(figure.astype(np.float32), (0, 0), 1.3)
    plate = np.where(matte[..., None] < .004, sharp, plate)      # outside the figure the plate is the painting, untouched
    return plate, matte


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--stills", type=int, nargs="*")
    parser.add_argument("--mask-preview", action="store_true")
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=bool(args.stills) or args.mask_preview)

    config = json.loads(woolf.CONFIG_PATH.read_text(encoding="utf-8"))
    annotation = json.loads(woolf.ANNOTATION_PATH.read_text(encoding="utf-8"))
    image = np.asarray(Image.open(ROOT / "rig/painting_crop.png").convert("RGB"))
    x0, y0, x1, y1 = config["crop_xyxy"]
    scan = cv2.cvtColor(cv2.imread(str(ROOT / "source/fry_virginia_woolf_c1917.jpg")), cv2.COLOR_BGR2RGB)[y0:y1, x0:x1]
    sharp = cv2.resize(scan, (image.shape[1] * UPSCALE, image.shape[0] * UPSCALE), interpolation=cv2.INTER_LANCZOS4)
    SCALE = (np.array(sharp.shape[1::-1]) - 1) / (np.array(image.shape[1::-1]) - 1)
    h, w = image.shape[:2]

    landmarks = np.load(ROOT / "rig/landmarks_detected.npy")
    controls = map_controls(landmarks)
    controls[:7], controls[7:14] = annotation["inner_upper"], annotation["inner_lower"]
    controls[18:25], controls[25:32] = annotation["outer_upper"], annotation["outer_lower"]
    p, t, c, anchors, stationary, region = build_rig(image, landmarks, controls=controls)
    rest_controls = p[c[:32]]
    tangent = rest_controls[6] - rest_controls[0]
    length = float(np.linalg.norm(tangent)); tangent /= length
    normal = np.array([-tangent[1], tangent[0]])

    # Two layers: the figure moves over a fixed background plate.
    silhouette = figure_silhouette(image, landmarks)
    plate, matte = background_plate(sharp, silhouette, float(np.mean(SCALE)))
    matte_rgb = np.repeat((255 * matte).astype(np.uint8)[..., None], 3, axis=2)

    # Speech: the Woolf alignment drives the lips; the same audio and alignment drive every other channel.
    audio_path = ROOT / "audio/woolf_excerpt_gain11dB.wav"
    audio, rate = sf.read(ROOT / "audio/woolf_excerpt_mono16k.wav")
    duration = len(audio) / rate
    phones, words = woolf.load_alignment(ROOT / "alignment/woolf.TextGrid", duration)
    curves = motion_controls(audio, rate, FPS, phones, words, seed=args.seed)
    times = curves["time_seconds"]
    frame_count = len(times)
    envelope = woolf.voice_envelope(audio, rate, times)
    lips, pose_weights, pose_names, phone_ids = woolf.mouth_targets(phones, rest_controls, duration, envelope, painted=True)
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
    extra = extra[[cv2.pointPolygonTest(region, (float(x), float(y)), True) < -3 for x, y in extra]]   # outside the lip solve's moving region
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
    fade_start, fade_length = chin[1] + .05 * face_height, .75 * face_height
    pivot = woolf.NECK_PIVOT
    to_edge = np.minimum.reduce([points[:, 0] + MARGIN, w - 1 + MARGIN - points[:, 0], points[:, 1] + MARGIN])
    head_weight = smoothstep(to_edge / 75.) * (1 - smoothstep((points[:, 1] - fade_start) / fade_length))
    below_mouth = smoothstep(((points - rest_controls[[0, 6]].mean(0)) @ normal + 4.) / 22.)
    jaw_weight = np.exp(-np.sum(((points - woolf.JAW_CENTRE) / woolf.JAW_RADII) ** 2, axis=1)) * below_mouth
    angle = AMPLITUDE["head_roll_degrees"] * curves["head_roll"]
    shift = np.stack([AMPLITUDE["head_dx_eye_widths"] * eye_width * curves["head_dx"], AMPLITUDE["head_dy_eye_widths"] * eye_width * curves["head_dy"]], axis=1)
    fade_band = np.any(head_weight[triangles] > .02, axis=1) & np.any(head_weight[triangles] < .98, axis=1)
    rest_inverse = np.linalg.inv(edge_matrices(points, triangles))

    if args.mask_preview:
        tint = image.astype(float)
        tint[~silhouette] = .35 * tint[~silhouette] + .65 * np.array([255, 0, 255])
        Image.fromarray(tint.astype(np.uint8)).save(out / "silhouette.png")
        Image.fromarray(plate).save(out / "background_plate.png")
        print(dict(vertices=len(points), triangles=len(triangles), extra_points=len(extra), figure_share=float(silhouette.mean())))
        return

    # Mouth interior and its palette, exactly as in speaking-003 (tools/render_woolf_head.py --mouth ivory).
    seam = image[int(rest_controls[:14, 1].min()):int(rest_controls[:14, 1].max()) + 1, int(rest_controls[0, 0]) + 3:int(rest_controls[6, 0]) - 3]
    shadow = np.stack([np.percentile(seam.reshape(-1, 3), 20, axis=0) * .8, np.percentile(seam.reshape(-1, 3), 45, axis=0) * .9])
    palette = woolf.mouth_palette(image, rest_controls)
    warm = np.concatenate([image[205:236, 166:180].reshape(-1, 3), image[325:346, 200:231].reshape(-1, 3)]).astype(float)
    warm = warm[(warm[:, 0] >= warm[:, 1]) & (warm[:, 1] >= warm[:, 2])]
    palette["ivory"] = np.median(warm[warm.sum(1) > np.percentile(warm.sum(1), 75)], axis=0)
    cheek_patch = sharp[int(222 * SCALE[1]):int(256 * SCALE[1]), int(232 * SCALE[0]):int(282 * SCALE[0])].astype(np.float32)
    grain = cv2.GaussianBlur(cheek_patch, (0, 0), 1.2) - cv2.GaussianBlur(cheek_patch, (0, 0), 5.)
    softness = 1.15 * float(np.mean(SCALE)) * (x1 - x0) / image.shape[1] + .6
    seam_rest = (points[c[:7]] + points[c[7:14]]) / 2
    seam_weight = (head_weight[c[:7]] + head_weight[c[7:14]]) / 2
    rest_frame = sharp.astype(np.int16)
    rest_background = matte < .004

    def rigid(vertices, index):
        theta = np.deg2rad(angle[index])
        rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        return (vertices - pivot) @ rotation.T + pivot + shift[index]

    def head_pose(vertices, index):
        return vertices + head_weight[:, None] * (rigid(vertices, index) - vertices)

    def frame(index, previous):
        solved, log = solver.solve(requested[index], initial=previous)
        moved = np.vstack([solved, ring, extra])
        moved = moved + (woolf.JAW_DROP_PER_OPENING * opening_px[index] * jaw_weight)[:, None] * normal
        attached = head_pose(moved, index)[eye_corner_ids]
        moved = moved + fields.displacement(curves["brow"][index], curves["blink"][index], (curves["gaze_x"][index], curves["gaze_y"][index]),
                                            float(np.clip(cheek_curve[index], -1, 1)))
        before = moved
        moved = head_pose(moved, index)
        jacobian = edge_matrices(moved, triangles) @ rest_inverse
        determinant = np.linalg.det(jacobian)
        head_only = edge_matrices(moved, triangles)[fade_band] @ np.linalg.inv(edge_matrices(before, triangles)[fade_band])
        warped, owner, _ = inverse_warp(sharp, points * SCALE, moved * SCALE, triangles)
        cover = inverse_warp(matte_rgb, points * SCALE, moved * SCALE, triangles)[0][..., :1].astype(np.float32) / 255   # the figure's matte, moved with it
        lip_points = moved[c[:32]] * SCALE
        gap = float(np.mean((moved[c[9:12]] - moved[c[2:5]]) @ normal))
        closure = float(np.clip(1 - gap / length / .06, 0, 1))
        seam_head = seam_rest + seam_weight[:, None] * (rigid(seam_rest, index) - seam_rest)   # upper teeth stay fixed to the head
        rendered, alpha = woolf.ivory_interior(warped, lip_points, seam_head * SCALE, palette, shadow, grain, softness,
                                               float(pose_weights[index][pose_names.index("labiodental")]))
        rendered, _ = compressed_lip_contact(rendered, lip_points, closure)
        rendered = np.clip(np.round(rendered * cover + plate * (1 - cover)), 0, 255).astype(np.uint8)
        clear = rest_background & (cover[..., 0] < .004)      # background in the painting and still background in this frame
        uncovered = (matte > .5) & (cover[..., 0] < .5)       # figure in the painting, background now: filled from the plate
        phone = phones[int(phone_ids[index])]["label"] or "sil"
        word = next((x["label"] for x in words if x["start"] <= times[index] < x["end"]), "")
        row = dict(frame=index, time_seconds=float(times[index]), word=word, phone=phone, pose=pose_names[int(np.argmax(pose_weights[index]))],
                   lip_gap_px=gap, lip_opening_px=gap - rest_gap, head_angle_degrees=float(angle[index]), head_dx_px=float(shift[index, 0]),
                   head_dy_px=float(shift[index, 1]), brow=float(curves["brow"][index]), blink=float(curves["blink"][index]),
                   gaze_x=float(curves["gaze_x"][index]), loudness=float(curves["loudness"][index]),
                   min_determinant=float(determinant.min()), foldovers=int(np.sum(determinant <= 0)),
                   head_fade_strain=float(np.linalg.norm(head_only - np.eye(2), axis=(1, 2)).max()),
                   eye_head_attachment_error=float(np.linalg.norm(moved[eye_corner_ids] - attached, axis=1).max()),
                   solver_status=log["status"], uncovered_pixels=int(np.sum(owner < 0)), interior_area_px=float(alpha.sum()),
                   # Largest change of the visible background from the untouched painting, in 8-bit levels: 0 means it did not move.
                   background_change_levels=float(np.abs(rendered.astype(np.int16) - rest_frame)[clear].max()),
                   background_share=float(clear.mean()), filled_in_share=float(uncovered.mean()))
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
    save_controls(out / "controls", curves)
    subprocess.run([str(woolf.FFMPEG.resolve()), "-v", "error", "-nostdin", "-y", "-i", str(out / "portrait_silent.mp4"), "-i", str(audio_path.resolve()),
                    "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(out / "woolf_speaking.mp4")], check=True)

    gaps = np.array([r["lip_gap_px"] for r in rows])
    bilabial_gaps = [float(gaps[int(np.clip(round((ph["start"] + ph["end"]) / 2 * FPS - .5), 0, frame_count - 1))]) for ph in phones if ph["label"] in woolf.BILABIALS]
    peak = lambda key: max(abs(r[key]) for r in rows)
    save_json(out / "summary.json", dict(
        status="REVIEW_REQUIRED", label=config["label"], portrait="Virginia Woolf by Roger Fry, c. 1917, oil on board",
        frames=len(rows), fps=FPS, duration_seconds=duration, resolution=list(sharp.shape[1::-1]), seed=args.seed, excerpt=config["excerpt"],
        gates=dict(thresholds=GATES, foldovers=sum(r["foldovers"] for r in rows), min_determinant=min(r["min_determinant"] for r in rows),
                   max_head_fade_strain=peak("head_fade_strain"), frames_over_strain_gate=sum(r["head_fade_strain"] > GATES["max_boundary_strain"] for r in rows),
                   max_eye_head_attachment_error=peak("eye_head_attachment_error"), uncovered_pixels=sum(r["uncovered_pixels"] for r in rows),
                   solver_line_search_stops=sum(r["solver_status"] == "line_search_failed" for r in rows),
                   solver_not_converged=sum(r["solver_status"] != "converged" for r in rows)),
        background=dict(max_change_levels=peak("background_change_levels"), min_share_of_picture=min(r["background_share"] for r in rows),
                        max_filled_in_share_of_picture=peak("filled_in_share"), rim_px=RIM,
                        note="Two layers: the warped figure over a fixed plate. max_change_levels compares every background pixel not covered by the "
                             "figure with the untouched painting. filled_in is background the head uncovered, which comes from cv2.inpaint, not from the painting."),
        head_angle_range_degrees=[min(r["head_angle_degrees"] for r in rows), max(r["head_angle_degrees"] for r in rows)],
        max_head_shift_px=[peak("head_dx_px"), peak("head_dy_px")], max_lip_opening_px=max(r["lip_opening_px"] for r in rows),
        bilabial_lip_gap_px=[min(bilabial_gaps), max(bilabial_gaps)], painted_lip_gap_px=rest_gap,
        eyes_animated=list(eyes), eye_width_px=eye_width, max_brow_raise_px=AMPLITUDE["brow_eye_widths"] * eye_width * peak("brow"),
        max_gaze_px=AMPLITUDE["gaze_eye_widths"] * eye_width * peak("gaze_x"), max_blink_closure=AMPLITUDE["blink_closure"] * peak("blink"),
        blinks=len(curves["events"]["blink_onsets"]), events=curves["events"],
        motion="Lips: MFA phones mapped to authored visemes, as speaking-003. Head, brows, blinks and glances: authored rules driven by the audio "
               "and its alignment, seeded (portraits.speech_motion); cheeks follow the lips. The figure is composited over a fixed background plate, "
               "so the painted background does not move. None of it is measured from Virginia Woolf.",
        interior="Ivory mouth interior of speaking-003: dark cavity, a thin band of ivory upper teeth fixed to the head.",
        human_review="Not reviewed by a person at playback speed. Lip timing is machine-aligned."))
    print(json.dumps({k: v for k, v in json.loads((out / "summary.json").read_text()).items() if k not in ("events",)}, indent=1))


if __name__ == "__main__":
    main()
