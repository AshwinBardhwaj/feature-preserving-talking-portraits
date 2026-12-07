"""Render source, brushstroke-aware mesh ARAP, and SadTalker with stroke vectors and strain."""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import wave
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from portraits.brushstroke import structure_field


SOURCE = Path("runs/hallo2-comparison-input-001/portrait.png")
MESH_VIDEO = Path("runs/m2-female-head-004/vermeer_speech_head.mp4")
SAD_VIDEO = Path("runs/sadtalker-vermeer/2026_12_02_20.27.11.mp4")
AUDIO = Path("runs/hallo2-comparison-input-001/driving_audio.wav")
OUT = Path("runs/feature_preserving_review/triptych")
FPS = 25
PANEL = 512
WIDTH, HEIGHT = PANEL * 3, 724
CROP = (105, 75, 325, 295)


def get_font(size: int, bold: bool = False):
    path = Path("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf")
    try:
        return ImageFont.truetype(str(path), size)
    except OSError:
        return ImageFont.load_default()


def open_capture(path: Path) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    return capture


def get_flow(source_gray: np.ndarray, frame_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.calcOpticalFlowFarneback(source_gray, gray, None, .5, 3, 21, 3, 5, 1.2, 0)


def jacobian(flow: np.ndarray) -> np.ndarray:
    dx_dy, dx_dx = np.gradient(flow[..., 0])
    dy_dy, dy_dx = np.gradient(flow[..., 1])
    j = np.empty((*flow.shape[:2], 2, 2), dtype=np.float32)
    j[..., 0, 0] = 1 + dx_dx
    j[..., 0, 1] = dx_dy
    j[..., 1, 0] = dy_dx
    j[..., 1, 1] = 1 + dy_dy
    return j


def weighted_stroke_rms(j: np.ndarray, direction: np.ndarray, weight: np.ndarray,
                        valid: np.ndarray) -> float:
    jt = np.einsum("...ij,...j->...i", j, direction)
    strain = np.linalg.norm(jt, axis=-1) - 1
    w = weight[valid]
    return float(np.sqrt(np.average(strain[valid] ** 2, weights=w)))


def choose_samples(direction: np.ndarray, confidence: np.ndarray,
                   valid: np.ndarray, count: int = 36) -> list[tuple[int, int]]:
    # Greedily select spatially distributed high-confidence stroke tangents.
    candidates = np.argwhere(valid & (confidence >= .24))
    candidates = sorted(candidates, key=lambda p: float(confidence[p[0], p[1]]), reverse=True)
    samples: list[tuple[int, int]] = []
    for y, x in candidates:
        if all((int(x) - px) ** 2 + (int(y) - py) ** 2 >= 28 ** 2 for px, py in samples):
            samples.append((int(x), int(y)))
            if len(samples) == count:
                break
    if len(samples) < 8:
        raise RuntimeError(f"Only {len(samples)} brushstroke samples found")
    return samples


def draw_vectors(image: np.ndarray, j: np.ndarray, flow: np.ndarray,
                 direction: np.ndarray, samples: list[tuple[int, int]]) -> np.ndarray:
    out = image.copy()
    height, width = out.shape[:2]
    for x, y in samples:
        transform = j[y, x]
        tangent = transform @ direction[y, x]
        stretch = float(np.linalg.norm(tangent))
        if not np.isfinite(stretch) or stretch < .12:
            continue
        # Preserve vector length changes so local along-stroke stretch is visible.
        vector = tangent / max(stretch, 1e-8) * (12.0 * np.clip(stretch, .35, 2.0))
        base = np.array([x, y], dtype=float) + flow[y, x]
        p0 = tuple(np.round(base - vector / 2).astype(int))
        p1 = tuple(np.round(base + vector / 2).astype(int))
        if not all(2 <= point[0] < width - 2 and 2 <= point[1] < height - 2 for point in (p0, p1)):
            continue
        cv2.arrowedLine(out, p0, p1, (18, 25, 28), 3, cv2.LINE_AA, tipLength=.34)
        cv2.arrowedLine(out, p0, p1, (40, 244, 245), 1, cv2.LINE_AA, tipLength=.34)
    return out


def frame_to_panel(frame_bgr: np.ndarray, kind: str) -> np.ndarray:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    if kind == "mesh":
        x0, y0, x1, y1 = CROP
        rgb = rgb[y0:y1, x0:x1]
    if rgb.shape[:2] != (PANEL, PANEL):
        rgb = cv2.resize(rgb, (PANEL, PANEL), interpolation=cv2.INTER_CUBIC)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def scan_metrics(source_gray: np.ndarray, direction: np.ndarray, confidence: np.ndarray,
                 valid_regions: dict[str, np.ndarray], weights: dict[str, np.ndarray],
                 path: Path, kind: str, frame_count: int) -> dict[str, list[float]]:
    capture = open_capture(path)
    scores = {name: [] for name in valid_regions}
    try:
        for i in range(frame_count):
            ok, raw = capture.read()
            if not ok:
                raise RuntimeError(f"{path} ended at frame {i}")
            frame = frame_to_panel(raw, kind)
            flow = get_flow(source_gray, frame)
            j = jacobian(flow)
            for name, valid in valid_regions.items():
                scores[name].append(weighted_stroke_rms(j, direction, weights[name], valid))
    finally:
        capture.release()
    return scores


def draw_footer(canvas: Image.Image, mesh_scores: dict[str, float], sad_scores: dict[str, float],
                mesh_peaks: dict[str, float], sad_peaks: dict[str, float]) -> None:
    draw = ImageDraw.Draw(canvas)
    y0 = 590
    draw.rectangle((0, y0, WIDTH, HEIGHT), fill=(249, 248, 244))
    turban_mesh, turban_sad = mesh_scores["turban"], sad_scores["turban"]
    head_mesh, head_sad = mesh_scores["head"], sad_scores["head"]
    turban_delta = 100 * (turban_sad / turban_mesh - 1) if turban_mesh > 0 else 0.
    head_delta = 100 * (head_sad / head_mesh - 1) if head_mesh > 0 else 0.
    draw.text((22, y0 + 7), "RMS STRAIN ALONG DETECTED SOURCE BRUSHSTROKES", font=get_font(17, True), fill=(25, 31, 38))
    draw.text((22, y0 + 32), f"Blue-turban patch: mesh {turban_mesh:.4f}  |  SadTalker {turban_sad:.4f}  |  SadTalker {turban_delta:+.1f}%",
              font=get_font(14, True), fill=(35, 40, 44))
    draw.text((22, y0 + 55), f"Whole head region: mesh {head_mesh:.4f}  |  SadTalker {head_sad:.4f}  |  SadTalker {head_delta:+.1f}%",
              font=get_font(13), fill=(45, 50, 55))
    max_score = max(mesh_peaks["turban"], sad_peaks["turban"], 1e-6)
    axis_x, axis_w = 500, 400
    for tick in (0, .5, 1):
        x = axis_x + int(axis_w * tick)
        draw.line((x, y0 + 82, x, y0 + 119), fill=(215, 216, 215), width=1)
        draw.text((x - 8, y0 + 119), f"{max_score * tick:.2f}", font=get_font(9), fill=(75, 80, 84))
    for index, (label, value, color) in enumerate((("Mesh", turban_mesh, (52, 129, 180)), ("SadTalker", turban_sad, (198, 87, 65)))):
        y = y0 + 83 + index * 20
        draw.text((22, y), label, font=get_font(11, True), fill=(35, 40, 44))
        draw.rounded_rectangle((axis_x, y + 2, axis_x + max(2, int(axis_w * value / max_score)), y + 14), 3, fill=color)
    draw.text((970, y0 + 35), f"Turban peak: mesh {mesh_peaks['turban']:.4f}; SadTalker {sad_peaks['turban']:.4f}\nWhole-head peak: mesh {mesh_peaks['head']:.4f}; SadTalker {sad_peaks['head']:.4f}",
              font=get_font(12), fill=(55, 62, 68), spacing=4)
    draw.text((970, y0 + 82), "Cyan arrows: source tangents advected into each frame.\nLower bars mean less along-stroke stretch/compression.",
              font=get_font(11), fill=(55, 62, 68), spacing=4)
    draw.text((22, HEIGHT - 14), "Optical-flow strain is a geometric proxy; synthesis changes can affect flow. Same source crop, audio, timing, and resolution.",
              font=get_font(10), fill=(75, 80, 84))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--mesh-video", type=Path, default=MESH_VIDEO)
    parser.add_argument("--sadtalker-video", type=Path, default=SAD_VIDEO)
    parser.add_argument("--audio", type=Path, default=AUDIO)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    source_rgb = np.asarray(Image.open(args.source).convert("RGB").resize((PANEL, PANEL), Image.Resampling.LANCZOS))
    source_gray = cv2.cvtColor(source_rgb, cv2.COLOR_RGB2GRAY)
    field = structure_field(source_rgb)
    direction = field["direction"].astype(np.float32)
    confidence = field["confidence"].astype(np.float32)
    yy, xx = np.mgrid[:PANEL, :PANEL]
    head_region = ((xx - 256) / 220) ** 2 + ((yy - 256) / 246) ** 2 <= 1
    turban_polygon = np.array([[150, 176], [174, 117], [235, 83], [310, 91], [380, 132],
                               [433, 185], [438, 248], [402, 296], [355, 314], [304, 286],
                               [257, 245], [206, 218], [167, 201]], dtype=np.int32)
    turban_mask = np.zeros((PANEL, PANEL), np.uint8)
    cv2.fillPoly(turban_mask, [turban_polygon], 255)
    turban_mask = cv2.erode(turban_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))) > 0
    valid_regions = {
        "head": head_region & (confidence >= .10),
        "turban": turban_mask & (confidence >= .10),
    }
    weights = {name: np.where(mask, confidence ** 2, 0).astype(np.float32)
               for name, mask in valid_regions.items()}
    if any(int(mask.sum()) < 1000 for mask in valid_regions.values()):
        raise RuntimeError("Too few confident source-stroke pixels in a comparison region")
    samples = choose_samples(direction, confidence, valid_regions["turban"])

    with wave.open(str(args.audio), "rb") as wav:
        duration = wav.getnframes() / wav.getframerate()
    mesh_cap, sad_cap = open_capture(args.mesh_video), open_capture(args.sadtalker_video)
    try:
        frame_count = min(int(mesh_cap.get(cv2.CAP_PROP_FRAME_COUNT)), int(sad_cap.get(cv2.CAP_PROP_FRAME_COUNT)), round(duration * FPS))
    finally:
        mesh_cap.release()
        sad_cap.release()
    if frame_count < 2:
        raise ValueError("No matched frames for comparison")

    print("Measuring mesh optical flow", flush=True)
    mesh_scores_by_region = scan_metrics(source_gray, direction, confidence, valid_regions, weights, args.mesh_video, "mesh", frame_count)
    print("Measuring SadTalker optical flow", flush=True)
    sad_scores_by_region = scan_metrics(source_gray, direction, confidence, valid_regions, weights, args.sadtalker_video, "sadtalker", frame_count)
    mesh_scores = {name: float(np.mean(scores)) for name, scores in mesh_scores_by_region.items()}
    sad_scores = {name: float(np.mean(scores)) for name, scores in sad_scores_by_region.items()}
    mesh_peaks = {name: float(np.max(scores)) for name, scores in mesh_scores_by_region.items()}
    sad_peaks = {name: float(np.max(scores)) for name, scores in sad_scores_by_region.items()}
    peak_frame = int(np.argmax(sad_scores_by_region["turban"]))

    source_flow = np.zeros((PANEL, PANEL, 2), np.float32)
    identity = np.broadcast_to(np.eye(2, dtype=np.float32), (PANEL, PANEL, 2, 2))
    source_bgr = cv2.cvtColor(source_rgb, cv2.COLOR_RGB2BGR)
    source_annotated = draw_vectors(source_bgr, identity, source_flow, direction, samples)
    mesh_cap, sad_cap = open_capture(args.mesh_video), open_capture(args.sadtalker_video)
    silent_path = args.output / "brushstroke_triptych_silent.mp4"
    writer = cv2.VideoWriter(str(silent_path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
    if not writer.isOpened():
        raise RuntimeError("Could not create triptych video")
    poster = None
    try:
        for i in range(frame_count):
            mesh_ok, mesh_raw = mesh_cap.read()
            sad_ok, sad_raw = sad_cap.read()
            if not mesh_ok or not sad_ok:
                raise RuntimeError(f"Comparison input ended early at frame {i}")
            mesh_panel = frame_to_panel(mesh_raw, "mesh")
            sad_panel = frame_to_panel(sad_raw, "sadtalker")
            mesh_flow = get_flow(source_gray, mesh_panel)
            sad_flow = get_flow(source_gray, sad_panel)
            mesh_annotated = draw_vectors(mesh_panel, jacobian(mesh_flow), mesh_flow, direction, samples)
            sad_annotated = draw_vectors(sad_panel, jacobian(sad_flow), sad_flow, direction, samples)

            canvas = Image.new("RGB", (WIDTH, HEIGHT), "white")
            draw = ImageDraw.Draw(canvas)
            draw.text((22, 5), "VERMEER - SPEECH-DRIVEN MOTION AND BRUSHSTROKE STRAIN", font=get_font(19, True), fill=(25, 31, 38))
            draw.text((22, 31), "Detected source stroke tangents carried through each rendered frame; same crop, audio, and 6.52-second interval.", font=get_font(13), fill=(65, 70, 75))
            labels = ("Source strokes", "Brushstroke-aware mesh ARAP", "SadTalker")
            panels = (source_annotated, mesh_annotated, sad_annotated)
            for col, (label, panel) in enumerate(zip(labels, panels)):
                draw.text((col * PANEL + 12, 53), label, font=get_font(16, True), fill=(30, 35, 40))
                rgb = cv2.cvtColor(panel, cv2.COLOR_BGR2RGB)
                canvas.paste(Image.fromarray(rgb), (col * PANEL, 72))
            draw_footer(canvas, mesh_scores, sad_scores, mesh_peaks, sad_peaks)
            if i == peak_frame:
                poster = canvas.copy()
            writer.write(cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR))
            if i % 40 == 0:
                print(f"assembled {i}/{frame_count} frames", flush=True)
    finally:
        writer.release()
        mesh_cap.release()
        sad_cap.release()
    if poster is None:
        raise RuntimeError("No peak-strain poster frame")
    poster.save(args.output / "brushstroke_triptych_poster.jpg", quality=94)
    poster.save(args.output / "brushstroke_triptych_peak.png")

    import imageio_ffmpeg
    final_video = args.output / "brushstroke_triptych_sadtalker.mp4"
    subprocess.run([
        imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-nostdin", "-y", "-i", str(silent_path), "-i", str(args.audio),
        "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k", "-shortest", "-movflags", "+faststart", str(final_video),
    ], check=True)
    silent_path.unlink()

    metrics = {
        "frame_count": frame_count,
        "fps": FPS,
        "duration_seconds": frame_count / FPS,
        "audio_duration_seconds": duration,
        "source": str(args.source),
        "mesh_video": str(args.mesh_video),
        "sadtalker_video": str(args.sadtalker_video),
        "stroke_pixels": {name: int(mask.sum()) for name, mask in valid_regions.items()},
        "stroke_vector_samples": len(samples),
        "metric": "Mean across frames of confidence-squared weighted RMS(||J*t||-1), where t is the source structure-tensor tangent and J is the dense optical-flow Jacobian. Regions: whole-head ellipse and eroded, manually defined blue-turban polygon.",
        "mesh_directional_arap": {"mean_along_stroke_strain_rms": mesh_scores, "peak_frame_strain_rms": mesh_peaks, "head_pose_range_degrees": [-2.519, 2.519], "anisotropy": .97, "gain": 4.0},
        "sadtalker": {"mean_along_stroke_strain_rms": sad_scores, "peak_frame_strain_rms": sad_peaks},
        "sadtalker_relative_to_mesh_percent": {name: 100 * (sad_scores[name] / mesh_scores[name] - 1) if mesh_scores[name] > 0 else None for name in mesh_scores},
        "caveat": "Optical-flow strain is a geometric proxy and can respond to synthesis, shading, and texture changes; it is not a perceptual score or ground-truth brushstroke correspondence.",
        "video": str(final_video),
    }
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    with (args.output / "per_frame_strain.csv").open("w", newline="", encoding="utf-8") as file:
        writer_csv = csv.writer(file)
        writer_csv.writerow(("frame", "time_seconds", "mesh_turban_rms", "sadtalker_turban_rms", "mesh_head_rms", "sadtalker_head_rms"))
        writer_csv.writerows((i, i / FPS, mesh_scores_by_region["turban"][i], sad_scores_by_region["turban"][i],
                              mesh_scores_by_region["head"][i], sad_scores_by_region["head"][i]) for i in range(frame_count))
    (args.output / "README.txt").write_text(
        "Matched Vermeer brushstroke comparison. The three video panels show source stroke directions, brushstroke-aware ARAP mesh animation, and SadTalker animation. The mesh uses source-image structure-tensor directions with gain 4 and anisotropy 0.97. Its head roll reverses smoothly within approximately +/-2.52 degrees. Both animated clips use the same source crop and audio.\n\n"
        f"Blue-turban mean along-stroke RMS: mesh {mesh_scores['turban']:.6f}; SadTalker {sad_scores['turban']:.6f}; SadTalker relative to mesh {metrics['sadtalker_relative_to_mesh_percent']['turban']:+.2f}%. Whole-head values: mesh {mesh_scores['head']:.6f}; SadTalker {sad_scores['head']:.6f}. This is an optical-flow geometric proxy; synthesized texture changes also affect it. See metrics.json and per_frame_strain.csv.\n",
        encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
