"""Assemble the expanded-face variants already rendered into one review video."""
from pathlib import Path
import json
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw

from render_expanded_face_triptych import (
    LABELS, MODES, OUT, RUN, add_advected_vectors, draw_footer, font,
    strain_means, stroke_samples,
)
from portraits.brushstroke import triangle_stiffness
from portraits.io import save_json


def main() -> None:
    setup = json.loads((RUN / "setup.json").read_text(encoding="utf-8"))
    image = np.asarray(Image.open(RUN / "source.png").convert("RGB"))
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    rigs = {mode: {k: v for k, v in np.load(RUN / f"{mode}_geometry.npz").items()}
            for _, mode in MODES}
    p, t = rigs["cheeks"]["P"], rigs["cheeks"]["T"]
    _, _, field = triangle_stiffness(image, p, t, "auto", gain=4.)
    scores = strain_means(image, rigs, field)
    maximum = float(np.linalg.norm(rigs["directional"]["poses"][:, rigs["directional"]["C"][38:]] - p[rigs["directional"]["C"][38:]], axis=-1).max())
    tensor = np.load("runs/brushstroke-001/van_gogh/structure_tensor.npz")
    direction, confidence = tensor["direction"], tensor["confidence"]
    samples = stroke_samples(direction, confidence)
    captures = [cv2.VideoCapture(str(OUT / f"{mode}_silent.mp4")) for mode, _ in MODES]
    if not all(c.isOpened() for c in captures):
        raise RuntimeError("Missing rendered variant videos")
    width, height = 1344, 698
    silent = OUT / "triptych_silent.mp4"
    writer = cv2.VideoWriter(str(silent), cv2.VideoWriter_fourcc(*"mp4v"), 30, (width, height))
    if not writer.isOpened():
        raise RuntimeError("Could not open triptych writer")
    normal = np.asarray(setup["normal"])
    target_gap = np.mean((rigs["cheeks"]["targets"][:, 9:12] - rigs["cheeks"]["targets"][:, 2:5]) @ normal, axis=1)
    peak = int(np.argmax(target_gap))
    peak_frame = None
    try:
        for frame in range(setup["frames"]):
            canvas = Image.new("RGB", (width, height), "white")
            draw = ImageDraw.Draw(canvas)
            draw.text((22, 5), "VAN GOGH - MATCHED SPEECH WITH MOVING CHEEK SUPPORT", font=font(19, True), fill=(25, 31, 38))
            draw.text((22, 34), "Stroke direction overlay - video-guided cheeks move; outer face, collar and background stay anchored", font=font(13), fill=(65, 70, 75))
            for col, (label, cap) in enumerate(zip(LABELS, captures)):
                ok, bgr = cap.read()
                if not ok:
                    raise RuntimeError(f"Unexpected end of {label} at frame {frame}")
                rgb = cv2.cvtColor(bgr[:560], cv2.COLOR_BGR2RGB)
                rgb = add_advected_vectors(rgb, gray, direction, samples)
                rgb = cv2.resize(rgb[75:395, 65:385], (448, 448), interpolation=cv2.INTER_CUBIC)
                draw.text((col * 448 + 12, 68), label, font=font(16, True), fill=(30, 35, 40))
                canvas.paste(Image.fromarray(rgb), (col * 448, 100))
            draw_footer(canvas, scores, maximum, 548)
            if frame == peak:
                peak_frame = canvas.copy()
            writer.write(cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR))
    finally:
        writer.release()
        for cap in captures:
            cap.release()
    if peak_frame is None:
        raise RuntimeError("Missing peak frame")
    peak_frame.save(OUT / "triptych_peak.png")
    peak_frame.save(OUT / "triptych_poster.jpg", quality=94)
    audio = Path(setup["audio"])
    final = OUT / "brushstroke_triptych.mp4"
    ffmpeg = str(Path(".tools/aligner/Library/bin/ffmpeg.exe").resolve())
    subprocess.run([ffmpeg, "-v", "error", "-nostdin", "-y", "-i", str(silent), "-i", str(audio),
                    "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-crf", "18",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-shortest",
                    "-movflags", "+faststart", str(final)], check=True)
    summary = {"frames": setup["frames"], "fps": 30, "cheek_limit_mouth_width": setup["cheek_limit"],
               "max_cheek_site_displacement_px": maximum, "strain_rmse": scores,
               "reduction_vs_uniform_percent": {k: 100 * (scores["Uniform ARAP"] - v) / scores["Uniform ARAP"] for k, v in scores.items()},
               "geometry": setup["geometry"], "measurement": "Area/confidence-weighted RMS along detected source stroke directions, averaged across 125 frames; geometric proxy only.",
               "matched_inputs": "Same expanded mesh, 1.0x mouth motion, video-guided cheek controls, teeth, audio, anchors and equal area-weighted rigidity budget."}
    save_json(OUT / "metrics.json", summary)
    (OUT / "README.txt").write_text(
        "Triptych with expanded video-guided cheek support. The cheek displacement cap is 0.09 mouth widths; this scales an inferred support signal, not measured cheek-skin motion. Outer face, collar and background remain anchored.\n\n"
        f"Max cheek movement: {maximum:.2f}px. Directional strain reduction: {summary['reduction_vs_uniform_percent']['Directional weighting']:.2f}%. Automatic: {summary['reduction_vs_uniform_percent']['Automatic weighting']:.2f}%. This metric is geometric, not perceptual.\n", encoding="utf-8")
    print(json.dumps({"video": str(final), "peak": str(OUT / "triptych_peak.png"), "metrics": summary}, indent=2))


if __name__ == "__main__":
    main()
