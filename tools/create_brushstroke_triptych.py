"""Create a synchronized 3-way motion comparison with advected stroke vectors."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


MODES = ("uniform", "auto", "anisotropic")
LABELS = ("Uniform ARAP", "Automatic weighting", "Directional weighting")
SOURCE = Path("runs/brushstroke-001/van_gogh")
DEFAULT_OUTPUT = Path("runs/brushstroke-triptych-001")


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    path = Path("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf")
    return ImageFont.truetype(str(path), size)


def stroke_samples(direction: np.ndarray, confidence: np.ndarray) -> list[tuple[int, int]]:
    """Pick legible, well-separated cheek strokes; keep picks identical by arm."""
    picks: list[tuple[int, int]] = []
    for y in range(174, 279, 17):
        for x in range(230, 354, 17):
            if confidence[y, x] < 0.18:
                continue
            if 130 < x < 265 and 243 < y < 308:  # keep marks off the moving lips
                continue
            if all((x - px) ** 2 + (y - py) ** 2 >= 20**2 for px, py in picks):
                picks.append((x, y))
    if len(picks) < 5:
        raise RuntimeError(f"Only {len(picks)} usable cheek stroke samples found")
    return picks[:12]


def add_advected_vectors(
    frame: np.ndarray,
    source_gray: np.ndarray,
    source_rgb: np.ndarray,
    direction: np.ndarray,
    confidence: np.ndarray,
    samples: list[tuple[int, int]],
) -> np.ndarray:
    """Map source stroke directions through dense optical flow for this frame."""
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    flow = cv2.calcOpticalFlowFarneback(
        source_gray, gray, None, 0.5, 3, 21, 3, 5, 1.2, 0
    )
    du_dy, du_dx = np.gradient(flow[..., 0])
    dv_dy, dv_dx = np.gradient(flow[..., 1])
    out = cv2.cvtColor(frame.copy(), cv2.COLOR_RGB2BGR)
    for x, y in samples:
        base = np.array([x, y], dtype=float) + flow[y, x]
        jac = np.array(
            [[1 + du_dx[y, x], du_dy[y, x]], [dv_dx[y, x], 1 + dv_dy[y, x]]]
        )
        tangent = jac @ direction[y, x]
        norm = np.linalg.norm(tangent)
        if not np.isfinite(norm) or norm < 0.2:
            tangent = direction[y, x].copy()
        else:
            tangent /= norm
        length = 13.0
        p0 = tuple(np.round(base - tangent * length / 2).astype(int))
        p1 = tuple(np.round(base + tangent * length / 2).astype(int))
        if not (5 <= p0[0] < 443 and 5 <= p0[1] < 555 and 5 <= p1[0] < 443 and 5 <= p1[1] < 555):
            continue
        cv2.arrowedLine(out, p0, p1, (16, 25, 25), 3, cv2.LINE_AA, tipLength=0.38)
        cv2.arrowedLine(out, p0, p1, (245, 245, 40), 1, cv2.LINE_AA, tipLength=0.38)
        cv2.circle(out, tuple(np.round(base).astype(int)), 2, (16, 25, 25), -1, cv2.LINE_AA)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def draw_footer(canvas: Image.Image, stats: dict, panel_y: int) -> None:
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, panel_y, canvas.width, canvas.height), fill=(249, 248, 244))
    draw.text((28, panel_y + 9), "MEAN ALONG-STROKE STRAIN  ·  lower = less deformation along detected strokes", font=font(17, True), fill=(25, 31, 38))
    baseline = stats["uniform"]["mean_stroke_strain_rmse"]
    axis_x, axis_w = 430, 520
    axis_y = panel_y + 61
    for tick in (0, 6, 12):
        x = axis_x + axis_w * tick / 12
        draw.line((x, axis_y, x, axis_y + 58), fill=(205, 208, 210), width=1)
        draw.text((x - 10, axis_y + 60), f"{tick}%", font=font(12), fill=(65, 72, 78))
    colors = ((122, 128, 134), (52, 129, 180), (31, 135, 111))
    for i, mode in enumerate(MODES):
        value = stats[mode]["mean_stroke_strain_rmse"]
        reduction = 100 * (baseline - value) / baseline
        y = panel_y + 42 + i * 28
        draw.text((28, y), f"{LABELS[i]}  {value:.4f}  ({reduction:+.1f}% vs uniform)", font=font(14), fill=(35, 40, 44))
        if reduction > 0:
            draw.rounded_rectangle((axis_x, y + 3, axis_x + axis_w * min(reduction, 12) / 12, y + 18), 5, fill=colors[i])
        else:
            draw.line((axis_x, y + 10, axis_x + axis_w * min(abs(reduction), 12) / 12, y + 10), fill=colors[i], width=5)
    draw.text((990, panel_y + 50), "125 matched frames · 30 fps\nSame audio, mesh, targets, teeth\nand mean rigidity budget", font=font(14), fill=(52, 59, 65), spacing=5)
    draw.text((28, canvas.height - 22), "Cyan arrows: detected source-paint stroke directions advected through each rendered frame. Proxy metric; not a human quality score.", font=font(12), fill=(70, 75, 79))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)

    source_bgr = cv2.imread(str(SOURCE / "source.png"), cv2.IMREAD_COLOR)
    if source_bgr is None:
        raise FileNotFoundError(SOURCE / "source.png")
    source = cv2.cvtColor(source_bgr, cv2.COLOR_BGR2RGB)
    source_gray = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
    with np.load(SOURCE / "structure_tensor.npz") as data:
        direction, confidence = data["direction"], data["confidence"]
    samples = stroke_samples(direction, confidence)
    stats = json.loads((SOURCE / "run.json").read_text())["variants"]
    rows = json.loads((SOURCE / "metrics.json").read_text())
    peak = int(np.argmax([r["aperture_ratio"] for r in rows["uniform"]]))

    captures = [cv2.VideoCapture(str(SOURCE / f"{mode}_silent.mp4")) for mode in MODES]
    if not all(cap.isOpened() for cap in captures):
        raise RuntimeError("Could not open all matched silent variants")
    counts = [int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) for cap in captures]
    fps_values = [cap.get(cv2.CAP_PROP_FPS) for cap in captures]
    if len(set(counts)) != 1 or not all(abs(fps - 30) < 0.01 for fps in fps_values):
        raise RuntimeError(f"Variant timing differs: frames={counts}, fps={fps_values}")

    header_h, video_h, footer_h = 100, 448, 150
    crop_x, crop_y, crop_size = 65, 75, 320
    width, height = 448 * 3, header_h + video_h + footer_h
    silent_path = out / "triptych_silent.mp4"
    writer = cv2.VideoWriter(str(silent_path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (width, height))
    if not writer.isOpened():
        raise RuntimeError("Could not open triptych video writer")
    peak_frame = None
    rendered_frames = 0
    try:
        for frame_index in range(counts[0]):
            canvas = Image.new("RGB", (width, height), (255, 255, 255))
            draw = ImageDraw.Draw(canvas)
            draw.text((22, 5), "VAN GOGH · MATCHED SPEECH-DRIVEN MOTION", font=font(20, True), fill=(25, 31, 38))
            draw.text((22, 34), "Brushstroke direction overlay in cyan  ·  identical input motion and audio in every column", font=font(13), fill=(65, 70, 75))
            for column, (mode, cap, label) in enumerate(zip(MODES, captures, LABELS)):
                ok, bgr = cap.read()
                if not ok:
                    raise RuntimeError(f"Unexpected end of {mode} at frame {frame_index}")
                rgb = cv2.cvtColor(bgr[:560], cv2.COLOR_BGR2RGB)
                rgb = add_advected_vectors(rgb, source_gray, source, direction, confidence, samples)
                rgb = cv2.resize(rgb[crop_y:crop_y + crop_size, crop_x:crop_x + crop_size], (448, 448), interpolation=cv2.INTER_CUBIC)
                x = column * 448
                draw.text((x + 12, 68), label, font=font(16, True), fill=(30, 35, 40), stroke_width=0)
                canvas.paste(Image.fromarray(rgb), (x, header_h + 0))
            draw_footer(canvas, stats, header_h + video_h)
            if frame_index == peak:
                peak_frame = canvas.copy()
            writer.write(cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR))
            rendered_frames += 1
    finally:
        writer.release()
        for cap in captures:
            cap.release()
    if rendered_frames != counts[0] or peak_frame is None:
        raise RuntimeError("Triptych output incomplete")
    peak_frame.save(out / "triptych_peak.png")
    Image.open(out / "triptych_peak.png").save(out / "triptych_poster.jpg", quality=94)

    ffmpeg = Path(".tools/aligner/Library/bin/ffmpeg.exe").resolve()
    if not ffmpeg.exists():
        raise FileNotFoundError(ffmpeg)
    final = out / "brushstroke_triptych.mp4"
    subprocess.run(
        [str(ffmpeg), "-v", "error", "-nostdin", "-y", "-i", str(silent_path),
         "-i", str(SOURCE / "comparison.mp4"), "-map", "0:v:0", "-map", "1:a:0",
         "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac",
         "-b:a", "128k", "-shortest", "-movflags", "+faststart", str(final)], check=True
    )
    (out / "metrics.json").write_text(json.dumps({
        "portrait": "Vincent van Gogh, Self-Portrait, 1889",
        "frames": rendered_frames,
        "fps": 30,
        "peak_aperture_frame": peak,
        "stroke_vector_samples": samples,
        "display_crop_xy_size": [crop_x, crop_y, crop_size],
        "methods": {m: {"mean_along_stroke_strain_rmse": stats[m]["mean_stroke_strain_rmse"],
                         "reduction_vs_uniform_percent": 100 * (stats["uniform"]["mean_stroke_strain_rmse"] - stats[m]["mean_stroke_strain_rmse"]) / stats["uniform"]["mean_stroke_strain_rmse"],
                         "mean_tracking_rmse": stats[m]["mean_tracking_rmse"],
                         "frames_failed": stats[m]["failed_frames"]} for m in MODES},
        "controls": "same source painting, audio, mesh, requested landmarks, teeth, anchors, and matched rigidity budget",
        "interpretation": "Optical-flow-advected cyan arrows visualize detected source stroke directions. Along-stroke strain is a proxy, not a perceptual or art-historical ground-truth score.",
        "source_run": str(SOURCE).replace("\\", "/"),
    }, indent=2), encoding="utf-8")
    (out / "index.html").write_text(f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Brushstroke preservation triptych</title><style>body{{font:16px/1.5 system-ui;max-width:1400px;margin:24px auto;padding:0 18px;color:#24282a;background:#f3f1ec}}video,img{{width:100%;height:auto;border-radius:8px}}section{{background:#fff;padding:18px;border-radius:10px}}small{{color:#5b6267}}</style><h1>Brushstroke preservation under speech motion</h1><section><video controls preload="metadata" poster="triptych_poster.jpg" src="brushstroke_triptych.mp4"></video><p><strong>Columns:</strong> uniform ARAP / automatic texture weighting / directional brushstroke weighting. Cyan arrows show source stroke directions advected into the moving frame.</p><img src="triptych_peak.png" alt="Peak mouth aperture comparison with stroke directions and measured strain"><small>All columns share the same audio, mesh, requested motion, teeth, anchors, and mean rigidity budget. The along-stroke strain score measures a geometric proxy, not aesthetic quality. See metrics.json.</small></section></html>''', encoding="utf-8")
    print(json.dumps({"video": str(final), "poster": str(out / "triptych_poster.jpg"), "frames": rendered_frames, "peak_frame": peak, "metrics": str(out / "metrics.json")}, indent=2))


if __name__ == "__main__":
    main()
