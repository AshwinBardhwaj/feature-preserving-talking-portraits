"""Render a matched Van Gogh triptych with video-guided cheek support."""
from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from portraits.brushstroke import triangle_stiffness
from portraits.dental import fit_dental_model
from portraits.face_revision import composite
from portraits.io import save_json
from portraits.mesh import edge_matrices


RUN = Path("runs/face-cheekgain-003/van_gogh")
SOURCE = RUN / "source.png"
OUT = Path("runs/brushstroke-triptych-007")
MODES = [("uniform", "cheeks"), ("auto", "auto"), ("directional", "directional")]
LABELS = ["Uniform ARAP", "Automatic weighting", "Directional weighting"]
DISPLAY = dict(zip((m for m, _ in MODES), LABELS))


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    path = Path("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf")
    return ImageFont.truetype(str(path), size)


def stroke_samples(direction: np.ndarray, confidence: np.ndarray) -> list[tuple[int, int]]:
    picks: list[tuple[int, int]] = []
    for y in range(174, 279, 17):
        for x in range(230, 354, 17):
            if confidence[y, x] < .18 or (130 < x < 265 and 243 < y < 308):
                continue
            if all((x - px) ** 2 + (y - py) ** 2 >= 20 ** 2 for px, py in picks):
                picks.append((x, y))
    if len(picks) < 5:
        raise RuntimeError(f"Only {len(picks)} usable cheek stroke samples found")
    return picks[:12]


def add_advected_vectors(frame: np.ndarray, source_gray: np.ndarray, direction: np.ndarray,
                         samples: list[tuple[int, int]]) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    flow = cv2.calcOpticalFlowFarneback(source_gray, gray, None, .5, 3, 21, 3, 5, 1.2, 0)
    du_dy, du_dx = np.gradient(flow[..., 0]); dv_dy, dv_dx = np.gradient(flow[..., 1])
    out = cv2.cvtColor(frame.copy(), cv2.COLOR_RGB2BGR)
    for x, y in samples:
        base = np.array([x, y], dtype=float) + flow[y, x]
        jac = np.array([[1 + du_dx[y, x], du_dy[y, x]], [dv_dx[y, x], 1 + dv_dy[y, x]]])
        tangent = jac @ direction[y, x]; norm = np.linalg.norm(tangent)
        tangent = direction[y, x].copy() if not np.isfinite(norm) or norm < .2 else tangent / norm
        p0 = tuple(np.round(base - tangent * 6.5).astype(int)); p1 = tuple(np.round(base + tangent * 6.5).astype(int))
        if all(5 <= q[0] < 443 and 5 <= q[1] < 555 for q in (p0, p1)):
            cv2.arrowedLine(out, p0, p1, (16, 25, 25), 3, cv2.LINE_AA, tipLength=.38)
            cv2.arrowedLine(out, p0, p1, (245, 245, 40), 1, cv2.LINE_AA, tipLength=.38)
            cv2.circle(out, tuple(np.round(base).astype(int)), 2, (16, 25, 25), -1, cv2.LINE_AA)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def strain_means(image: np.ndarray, rigs: dict[str, dict], field: dict) -> dict[str, float]:
    results: dict[str, float] = {}
    for label, mode in MODES:
        rig = rigs[mode]
        points, triangles = rig["P"], rig["T"]
        direction = field["direction"]
        score = np.clip(field["score"], 0, 1)
        areas = np.linalg.det(edge_matrices(points, triangles)) / 2
        measurement = areas * (~rig["stationary"]) * score
        inv = np.linalg.inv(edge_matrices((points - points[0]) / 65., triangles))
        frame_scores = []
        for pose in rig["poses"]:
            jac = edge_matrices((pose - points[0]) / 65., triangles) @ inv
            along = np.linalg.norm(np.einsum("tij,tj->ti", jac, direction), axis=1) - 1
            frame_scores.append(float(np.sqrt(np.average(along ** 2, weights=measurement))))
        results[DISPLAY[label]] = float(np.mean(frame_scores))
    return results


def draw_footer(canvas: Image.Image, scores: dict[str, float], max_cheek: float, y0: int) -> None:
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, y0, canvas.width, canvas.height), fill=(249, 248, 244))
    draw.text((24, y0 + 7), "MEAN ALONG-STROKE STRAIN  -  lower = less deformation along detected strokes", font=font(16, True), fill=(25, 31, 38))
    baseline = scores["Uniform ARAP"]
    axis_x, axis_w = 430, 500
    axis_y = y0 + 60
    for tick in (0, 3, 6, 9):
        x = axis_x + axis_w * tick / 9
        draw.line((x, axis_y, x, axis_y + 58), fill=(205, 208, 210), width=1)
        draw.text((x - 10, axis_y + 60), f"{tick}%", font=font(12), fill=(65, 72, 78))
    colors = ((122, 128, 134), (52, 129, 180), (31, 135, 111))
    for i, label in enumerate(("Uniform ARAP", "Automatic weighting", "Directional weighting")):
        value = scores[label]
        reduction = 100 * (baseline - value) / baseline
        yy = y0 + 40 + i * 28
        draw.text((24, yy), f"{label}  {value:.4f}  ({reduction:+.1f}% vs uniform)", font=font(14), fill=(35, 40, 44))
        if reduction > 0:
            draw.rounded_rectangle((axis_x, yy + 3, axis_x + axis_w * min(reduction, 9) / 9, yy + 18), 5, fill=colors[i])
    draw.text((965, y0 + 39), f"125 matched frames - 30 fps\nMoving cheek support: {max_cheek:.1f}px max\nRigidity gain: 4; anisotropy: .97\nOuter face, collar, background fixed", font=font(13), fill=(52, 59, 65), spacing=4)
    draw.text((24, canvas.height - 20), "Cyan arrows: detected source-paint stroke directions advected through each frame. Strain is a geometric proxy, not a human quality score.", font=font(11), fill=(70, 75, 79))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=False)
    setup = json.loads((RUN / "setup.json").read_text(encoding="utf-8"))
    if setup["cheek_limit"] < .089:
        raise ValueError("This comparison must use the expanded 0.09 mouth-width cheek limit")
    image = np.asarray(Image.open(SOURCE).convert("RGB"))
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    rigs: dict[str, dict] = {}
    for _, mode in MODES:
        data = np.load(RUN / f"{mode}_geometry.npz")
        rigs[mode] = {k: data[k] for k in data.files}
    p, t = rigs["cheeks"]["P"], rigs["cheeks"]["T"]
    if any(not np.array_equal(rigs[mode]["P"], p) or not np.array_equal(rigs[mode]["T"], t)
           for _, mode in MODES):
        raise RuntimeError("Triptych variants do not share the same expanded cheek mesh")
    _, _, field = triangle_stiffness(image, p, t, "auto", gain=4.)
    scores = strain_means(image, rigs, field)
    model = fit_dental_model(image, p[rigs["cheeks"]["C"]], envelope=rigs["cheeks"]["targets"])
    audio = Path(setup["audio"])
    writers = {label: cv2.VideoWriter(str(OUT / f"{label}_silent.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (448, 600))
               for label, _ in MODES}
    if not all(writer.isOpened() for writer in writers.values()):
        raise RuntimeError("Could not open variant video writer")
    rows = []
    max_cheek = 0.
    try:
        for i in range(setup["frames"]):
            row = {}
            for label, mode in MODES:
                rig = rigs[mode]
                pose = rig["poses"][i]
                max_cheek = max(max_cheek, float(np.linalg.norm(pose[rig["C"][38:]] - p[rig["C"][38:]], axis=1).max()))
                rendered, checks = composite(image, rig, pose, model, 65., np.array(setup["normal"]))
                row[label] = checks
                panel = Image.new("RGB", (448, 600), (244, 243, 238))
                panel.paste(Image.fromarray(rendered), (0, 0))
                ImageDraw.Draw(panel).text((8, 567), label, fill="black")
                writers[label].write(cv2.cvtColor(np.asarray(panel), cv2.COLOR_RGB2BGR))
            rows.append(row)
            if i % 30 == 0:
                print(f"rendered {i}/{setup['frames']} matched frames", flush=True)
    finally:
        for writer in writers.values():
            writer.release()
    save_json(OUT / "render_metrics.json", rows)

    tensor = np.load("runs/brushstroke-001/van_gogh/structure_tensor.npz")
    direction, confidence = tensor["direction"], tensor["confidence"]
    samples = stroke_samples(direction, confidence)
    captures = [cv2.VideoCapture(str(OUT / f"{label}_silent.mp4")) for label, _ in MODES]
    if not all(c.isOpened() for c in captures):
        raise RuntimeError("Could not open expanded-face variant clips")
    width, height = 448 * 3, 100 + 448 + 150
    silent = OUT / "triptych_silent.mp4"
    triptych = cv2.VideoWriter(str(silent), cv2.VideoWriter_fourcc(*"mp4v"), 30, (width, height))
    source_gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    target_gap = np.mean((rigs["cheeks"]["targets"][:, 9:12] - rigs["cheeks"]["targets"][:, 2:5]) @ np.asarray(setup["normal"]), axis=1)
    peak = int(np.argmax(target_gap))
    peak_frame = None
    try:
        for i in range(setup["frames"]):
            canvas = Image.new("RGB", (width, height), "white")
            draw = ImageDraw.Draw(canvas)
            draw.text((22, 5), "VAN GOGH - MATCHED SPEECH WITH MOVING CHEEK SUPPORT", font=font(19, True), fill=(25, 31, 38))
            draw.text((22, 34), "Stroke direction overlay - video-guided cheeks move; outer face, collar and background stay anchored", font=font(13), fill=(65, 70, 75))
            for col, ((label, _), cap) in enumerate(zip(MODES, captures)):
                ok, bgr = cap.read()
                if not ok:
                    raise RuntimeError(f"Unexpected end of {label} at frame {i}")
                rgb = cv2.cvtColor(bgr[:560], cv2.COLOR_BGR2RGB)
                rgb = add_advected_vectors(rgb, source_gray, direction, samples)
                rgb = cv2.resize(rgb[75:395, 65:385], (448, 448), interpolation=cv2.INTER_CUBIC)
                draw.text((col * 448 + 12, 68), LABELS[col], font=font(16, True), fill=(30, 35, 40))
                canvas.paste(Image.fromarray(rgb), (col * 448, 100))
            draw_footer(canvas, scores, max_cheek, 548)
            if i == peak:
                peak_frame = canvas.copy()
            triptych.write(cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR))
            if i % 30 == 0:
                print(f"assembled {i}/{setup['frames']} triptych frames", flush=True)
    finally:
        triptych.release()
        for cap in captures:
            cap.release()
    if peak_frame is None:
        raise RuntimeError("Missing peak frame")
    peak_frame.save(OUT / "triptych_peak.png")
    peak_frame.save(OUT / "triptych_poster.jpg", quality=94)
    ffmpeg = str(Path(".tools/aligner/Library/bin/ffmpeg.exe").resolve())
    final = OUT / "brushstroke_triptych.mp4"
    subprocess.run([ffmpeg, "-v", "error", "-nostdin", "-y", "-i", str(silent), "-i", str(audio),
                    "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-crf", "18",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-shortest",
                    "-movflags", "+faststart", str(final)], check=True)
    summary = {"frames": setup["frames"], "fps": 30, "cheek_limit_mouth_width": setup["cheek_limit"],
               "max_cheek_site_displacement_px": max_cheek, "strain_rmse": scores,
               "reduction_vs_uniform_percent": {k: 100 * (scores["Uniform ARAP"] - v) / scores["Uniform ARAP"] for k, v in scores.items()},
               "geometry_failed_frames": setup["geometry"],
               "measurement": "Area/confidence-weighted RMS along detected source stroke directions, averaged across the 125 frames. Geometric proxy only.",
               "gain": setup["gain"], "directional_anisotropy": setup["anisotropy"],
               "matched_inputs": "Same image, expanded mesh, 1.0x mouth motion, video-guided cheek controls, teeth, audio, anchors and equal area-weighted rigidity budget.",
               "source_run": str(RUN).replace("\\", "/")}
    save_json(OUT / "metrics.json", summary)
    (OUT / "README.txt").write_text(
        "Expanded-face Van Gogh triptych. The cheek sites use smoothed motion inferred from the matching RAVDESS face track, expanded to a smooth saturation cap of 0.09 mouth widths. This is an amplified video-guided support signal, not a measured cheek-skin ground truth. All three columns use the identical expanded mesh and targets. The outer face boundary, collar and background remain anchored.\n\n"
        f"Maximum cheek-site movement: {max_cheek:.2f}px. Along-stroke strain reductions versus uniform: automatic {summary['reduction_vs_uniform_percent']['Automatic weighting']:.2f}%, directional {summary['reduction_vs_uniform_percent']['Directional weighting']:.2f}%. This is a geometric proxy, not an aesthetic score. See metrics.json.\n", encoding="utf-8")
    print(json.dumps({"video": str(final), "peak": str(OUT / "triptych_peak.png"), "metrics": summary}, indent=2))


if __name__ == "__main__":
    main()
