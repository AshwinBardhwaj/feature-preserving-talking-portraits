"""Source strokes vs brushstroke-aware mesh ARAP, SadTalker, and EchoMimic V1.

Extends render_sadtalker_brushstroke_triptych.py (same source crop, regions,
Farneback settings, and arrow overlay) with a third animated model and the
Phase 1 stroke measures: tangential stretch, cross-axis shear, and stroke angle
change after removing each region's best-fit rigid rotation. Because the
generated videos have no exact correspondence, two flow-reliability checks are
reported per model: appearance residual after flow alignment and the share of
region pixels whose forward and backward flows agree.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import wave
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from portraits.brushstroke import structure_field
from portraits.stroke_metrics import (best_fit_rotation, flow_jacobian, rotation_degrees, stroke_measures,
                                      weighted_quantile)
from render_sadtalker_brushstroke_triptych import (AUDIO, FPS, MESH_VIDEO, PANEL, SAD_VIDEO, SOURCE, choose_samples,
                                                   draw_vectors, frame_to_panel, get_flow, get_font, open_capture)

ECHO_VIDEO = Path("runs/echomimic-comfyui-v1/echomimic_v1_vermeer_quick4.mp4")
OUT = Path("runs/feature_preserving_review/triptych_three_model")
MODELS = (
    ("mesh", "Brushstroke-aware mesh ARAP (ours)", (52, 129, 180)),
    ("sadtalker", "SadTalker", (198, 87, 65)),
    ("echomimic", "EchoMimic V1 - 4-step smoke test", (128, 128, 128)),
)
SMOKE_TEST = True  # set by --echomimic-label: a quality-valid render drops the warnings
TOP, FOOTER = 72, 222
WIDTH, HEIGHT = PANEL * 4, TOP + PANEL + FOOTER
MEASURES = ("tangential_stretch", "shear_deg", "angle_change_deg")
FB_TOLERANCE_PX = 1.5
YY, XX = np.mgrid[:PANEL, :PANEL].astype(np.float32)
GRID = np.stack([XX, YY], -1)


def frame_metrics(source_gray, frame_bgr, direction, regions, weights):
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    flow = get_flow(source_gray, frame_bgr)
    back = cv2.calcOpticalFlowFarneback(gray, source_gray, None, .5, 3, 21, 3, 5, 1.2, 0)
    mx, my = XX + flow[..., 0], YY + flow[..., 1]
    back_at = cv2.remap(back, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    fb_error = np.linalg.norm(flow + back_at, axis=-1)
    aligned = cv2.remap(gray, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    residual = np.abs(aligned.astype(np.float32) - source_gray.astype(np.float32))
    j = flow_jacobian(flow)
    row = {}
    for name, valid in regions.items():
        w = weights[name][valid]
        jv, tv = j[valid], direction[valid]
        rotation = best_fit_rotation(GRID[valid], GRID[valid] + flow[valid], w)
        m = stroke_measures(jv, tv, rotation=rotation)
        row[f"{name}_legacy_rms"] = float(np.sqrt(np.average(m["tangential_stretch"] ** 2, weights=w)))
        row[f"{name}_rigid_rotation_deg"] = rotation_degrees(rotation)
        for key in MEASURES:
            values = np.abs(m[key])
            row[f"{name}_{key}_median"] = weighted_quantile(values, w, .5)
            row[f"{name}_{key}_p95"] = weighted_quantile(values, w, .95)
        row[f"{name}_flow_residual_levels"] = float(residual[valid].mean())
        row[f"{name}_flow_consistent_fraction"] = float((fb_error[valid] < FB_TOLERANCE_PX).mean())
    return row


def scan(source_gray, direction, regions, weights, path, kind, frame_count):
    capture = open_capture(path)
    rows = []
    try:
        for i in range(frame_count):
            ok, raw = capture.read()
            if not ok:
                raise RuntimeError(f"{path} ended at frame {i}")
            rows.append(frame_metrics(source_gray, frame_to_panel(raw, kind), direction, regions, weights))
    finally:
        capture.release()
    return rows


COLUMNS = (
    ("turban_legacy_rms", "Along-stroke strain", "RMS (earlier metric)", "{:.4f}"),
    ("turban_tangential_stretch_p95", "Stroke stretch", "95th pct, |ratio - 1|", "{:.3f}"),
    ("turban_shear_deg_p95", "Cross-axis shear", "95th pct, degrees", "{:.2f}"),
    ("turban_angle_change_deg_p95", "Stroke angle change", "95th pct, degrees", "{:.2f}"),
    ("turban_flow_consistent_fraction", "Flow agreement", "share of patch, fwd vs back", "{:.0%}"),
)


def draw_footer(canvas, means):
    draw = ImageDraw.Draw(canvas)
    y0 = TOP + PANEL + 6
    draw.rectangle((0, y0, WIDTH, HEIGHT), fill=(249, 248, 244))
    ink, soft = (25, 31, 38), (75, 80, 84)
    draw.text((22, y0 + 8), "STROKE DISTORTION IN THE BLUE-TURBAN PATCH", font=get_font(17, True), fill=ink)
    draw.text((470, y0 + 11), "Mean over all frames. Each patch's best-fit rigid rotation is removed first, so head roll is not counted. Lower is better, except flow agreement.",
              font=get_font(12), fill=soft)
    label_w, col_w = 330, (WIDTH - 330 - 22) // len(COLUMNS)
    head_y, row_y, row_h = y0 + 38, y0 + 82, 30
    for ci, (key, title, unit, fmt) in enumerate(COLUMNS):
        x = label_w + ci * col_w
        draw.text((x, head_y), title, font=get_font(14, True), fill=ink)
        draw.text((x, head_y + 19), unit, font=get_font(11), fill=soft)
        top = max(means[m][key] for m, _, _ in MODELS)
        for ri, (model, _, color) in enumerate(MODELS):
            y = row_y + ri * row_h
            value = means[model][key]
            draw.text((x, y + 2), fmt.format(value), font=get_font(14, True), fill=ink)
            bar_x, bar_w = x + 66, col_w - 110
            draw.rounded_rectangle((bar_x, y + 5, bar_x + bar_w, y + 17), 3, fill=(232, 231, 226))
            draw.rounded_rectangle((bar_x, y + 5, bar_x + max(3, int(bar_w * value / max(top, 1e-9))), y + 17), 3, fill=color)
    for ri, (model, label, color) in enumerate(MODELS):
        y = row_y + ri * row_h
        draw.rounded_rectangle((22, y + 5, 34, y + 17), 3, fill=color)
        draw.text((42, y + 2), label, font=get_font(13, True), fill=ink)
    draw.line((22, row_y - 4, WIDTH - 22, row_y - 4), fill=(215, 216, 215), width=1)
    notes_y = row_y + 3 * row_h + 8
    if SMOKE_TEST:
        draw.text((22, notes_y), "EchoMimic row: the 4-step render lost the face and paint texture, so optical flow cannot follow strokes there. Its numbers describe flow failure, not stroke handling; do not rank it.",
                  font=get_font(12, True), fill=(150, 60, 45))
    draw.text((22, notes_y + 19), "Measured from dense optical flow (source to frame), a geometric proxy: synthesis and tone changes also move the flow. Same source crop, audio, timing, and resolution. Cyan arrows: source stroke tangents carried into each frame.",
              font=get_font(11), fill=soft)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--mesh-video", type=Path, default=MESH_VIDEO)
    parser.add_argument("--sadtalker-video", type=Path, default=SAD_VIDEO)
    parser.add_argument("--echomimic-video", type=Path, default=ECHO_VIDEO)
    parser.add_argument("--echomimic-label", help="Label for a quality-valid EchoMimic render; removes the smoke-test warnings")
    parser.add_argument("--audio", type=Path, default=AUDIO)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    global MODELS, SMOKE_TEST
    if args.echomimic_label:
        MODELS = MODELS[:2] + (("echomimic", args.echomimic_label, (122, 92, 168)),)
        SMOKE_TEST = False
    videos = {"mesh": args.mesh_video, "sadtalker": args.sadtalker_video, "echomimic": args.echomimic_video}

    source_rgb = np.asarray(Image.open(args.source).convert("RGB").resize((PANEL, PANEL), Image.Resampling.LANCZOS))
    source_gray = cv2.cvtColor(source_rgb, cv2.COLOR_RGB2GRAY)
    field = structure_field(source_rgb)
    direction = field["direction"].astype(np.float32)
    confidence = field["confidence"].astype(np.float32)
    # Regions copied unchanged from render_sadtalker_brushstroke_triptych.py.
    head_region = ((XX - 256) / 220) ** 2 + ((YY - 256) / 246) ** 2 <= 1
    turban_polygon = np.array([[150, 176], [174, 117], [235, 83], [310, 91], [380, 132],
                               [433, 185], [438, 248], [402, 296], [355, 314], [304, 286],
                               [257, 245], [206, 218], [167, 201]], dtype=np.int32)
    turban_mask = np.zeros((PANEL, PANEL), np.uint8)
    cv2.fillPoly(turban_mask, [turban_polygon], 255)
    turban_mask = cv2.erode(turban_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))) > 0
    regions = {"head": head_region & (confidence >= .10), "turban": turban_mask & (confidence >= .10)}
    weights = {name: np.where(mask, confidence ** 2, 0).astype(np.float32) for name, mask in regions.items()}
    samples = choose_samples(direction, confidence, regions["turban"])

    with wave.open(str(args.audio), "rb") as wav:
        duration = wav.getnframes() / wav.getframerate()
    counts = []
    for path in videos.values():
        capture = open_capture(path)
        counts.append(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        capture.release()
    frame_count = min(*counts, round(duration * FPS))

    per_frame = {}
    for model, path in videos.items():
        print("Measuring", model, flush=True)
        per_frame[model] = scan(source_gray, direction, regions, weights, path, model, frame_count)
    keys = list(per_frame["mesh"][0])
    means = {m: {k: float(np.mean([r[k] for r in rows])) for k in keys} for m, rows in per_frame.items()}
    peaks = {m: {k: float(np.max([r[k] for r in rows])) for k in keys} for m, rows in per_frame.items()}
    # Same poster rule as the existing triptych: SadTalker's peak turban strain frame.
    peak_frame = int(np.argmax([r["turban_legacy_rms"] for r in per_frame["sadtalker"]]))

    source_bgr = cv2.cvtColor(source_rgb, cv2.COLOR_RGB2BGR)
    identity = np.broadcast_to(np.eye(2, dtype=np.float32), (PANEL, PANEL, 2, 2))
    source_annotated = draw_vectors(source_bgr, identity, np.zeros((PANEL, PANEL, 2), np.float32), direction, samples)
    captures = {m: open_capture(p) for m, p in videos.items()}
    silent_path = args.output / "silent.mp4"
    writer = cv2.VideoWriter(str(silent_path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
    if not writer.isOpened():
        raise RuntimeError("Could not create video")
    poster = None
    try:
        for i in range(frame_count):
            panels = [source_annotated]
            for model, capture in captures.items():
                ok, raw = capture.read()
                if not ok:
                    raise RuntimeError(f"{model} ended early at frame {i}")
                panel = frame_to_panel(raw, model)
                flow = get_flow(source_gray, panel)
                panels.append(draw_vectors(panel, flow_jacobian(flow).astype(np.float32), flow, direction, samples))
            canvas = Image.new("RGB", (WIDTH, HEIGHT), "white")
            draw = ImageDraw.Draw(canvas)
            draw.text((22, 5), "VERMEER - SPEECH-DRIVEN MOTION AND BRUSHSTROKE DISTORTION", font=get_font(19, True), fill=(25, 31, 38))
            draw.text((22, 31), f"Detected source stroke tangents carried through each rendered frame; same crop, audio, and {frame_count / FPS:.2f}-second interval.",
                      font=get_font(13), fill=(65, 70, 75))
            labels = ("Source strokes",) + tuple(label for _, label, _ in MODELS)
            for col, (label, panel) in enumerate(zip(labels, panels)):
                draw.text((col * PANEL + 12, 53), label, font=get_font(16, True), fill=(30, 35, 40))
                canvas.paste(Image.fromarray(cv2.cvtColor(panel, cv2.COLOR_BGR2RGB)), (col * PANEL, TOP))
            x = 3 * PANEL
            if SMOKE_TEST:
              draw.rectangle((x, TOP + PANEL - 30, x + PANEL, TOP + PANEL), fill=(150, 60, 45))
              draw.text((x + 12, TOP + PANEL - 24), "Not a quality-valid render: execution test only (4 of 20+ steps)", font=get_font(14, True), fill="white")
            draw_footer(canvas, means)
            if i == peak_frame:
                poster = canvas.copy()
            writer.write(cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR))
            if i % 40 == 0:
                print(f"assembled {i}/{frame_count}", flush=True)
    finally:
        writer.release()
        for capture in captures.values():
            capture.release()
    poster.save(args.output / "brushstroke_triptych_three_model_peak.png")
    poster.save(args.output / "brushstroke_triptych_three_model_poster.jpg", quality=94)

    try:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        ffmpeg = str(Path(".tools/aligner/Library/bin/ffmpeg.exe").resolve())
    final_video = args.output / "brushstroke_triptych_three_model.mp4"
    subprocess.run([
        ffmpeg, "-v", "error", "-nostdin", "-y", "-i", str(silent_path), "-i", str(args.audio),
        "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k", "-shortest", "-movflags", "+faststart", str(final_video),
    ], check=True)
    silent_path.unlink()

    metrics = {
        "frame_count": frame_count, "fps": FPS, "peak_frame": peak_frame,
        "source": str(args.source), "videos": {m: str(p) for m, p in videos.items()},
        "stroke_pixels": {name: int(mask.sum()) for name, mask in regions.items()},
        "definitions": {
            "legacy_rms": "confidence^2-weighted RMS(||J t|| - 1); the 2026-12-02 triptych metric",
            "tangential_stretch": "| ||J t|| - 1 |",
            "shear_deg": "asin(|cos angle(J t, J n)|): loss of perpendicularity of stroke axis and normal",
            "angle_change_deg": "|angle(R^T J t, t)| with R the region's per-frame best-fit rotation",
            "aggregation": "confidence^2-weighted median / 95th percentile per frame; mean_over_frames and max_over_frames across frames",
            "flow_residual_levels": "mean |source - frame warped back by flow| in 8-bit gray levels; includes tone shifts",
            "flow_consistent_fraction": f"share of region pixels with forward/backward flow disagreement < {FB_TOLERANCE_PX} px",
            "J": "Jacobian of Farneback optical flow from the source image to each frame",
        },
        "mean_over_frames": means, "max_over_frames": peaks,
        "echomimic_validity": f"{args.echomimic_label}; see the run folder's run.json" if args.echomimic_label else "4-step low-VRAM smoke test; facial detail and paint texture destroyed. Flow correspondence is unreliable, so its stroke numbers are not evidence about EchoMimic or diffusion models.",
        "caveat": "Optical-flow measures are geometric proxies and respond to synthesis, shading, and texture changes. Mesh and generated videos are scored with the same flow method, not exact mesh correspondences.",
    }
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    with (args.output / "per_frame_metrics.csv").open("w", newline="", encoding="utf-8") as file:
        out = csv.writer(file)
        out.writerow(["model", "frame", "time_seconds", *keys])
        for model, rows in per_frame.items():
            out.writerows([model, i, i / FPS, *[r[k] for k in keys]] for i, r in enumerate(rows))
    print(json.dumps({m: {k: round(v, 5) for k, v in d.items()} for m, d in means.items()}, indent=1))


if __name__ == "__main__":
    main()
