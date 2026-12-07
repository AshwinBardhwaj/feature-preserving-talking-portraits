"""Assemble source / mesh / SadTalker panels at a matched timestamp."""
import argparse
import json
import subprocess
import wave
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


def frame_at(path: Path, seconds: float) -> Image.Image:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    if fps <= 0 or count < 1:
        raise ValueError(f"Invalid video stream: {path}")
    index = min(round(seconds * fps), int(count) - 1)
    capture.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = capture.read()
    capture.release()
    if not ok:
        raise RuntimeError(f"Could not read frame {index} from {path}")
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-video", type=Path, required=True)
    parser.add_argument("--mesh-video", type=Path, default=Path("runs/m2-female-head-002/vermeer_speech_head.mp4"))
    parser.add_argument("--source", type=Path, default=Path("runs/hallo2-comparison-input-001/portrait.png"))
    parser.add_argument("--time", type=float, default=3.0)
    parser.add_argument("--model-label", default="SadTalker")
    parser.add_argument("--output", type=Path, default=Path("runs/sadtalker-comparison-001"))
    parser.add_argument("--audio", type=Path, default=Path("runs/hallo2-comparison-input-001/driving_audio.wav"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    source = Image.open(args.source).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
    mesh = frame_at(args.mesh_video, args.time).crop((105, 75, 325, 295)).resize((512, 512), Image.Resampling.LANCZOS)
    model = frame_at(args.model_video, args.time).resize((512, 512), Image.Resampling.LANCZOS)

    figure = Image.new("RGB", (1536, 552), "white")
    draw = ImageDraw.Draw(figure)
    for index, (label, image) in enumerate((("Source painting", source), ("Mesh + ARAP", mesh), (args.model_label, model))):
        figure.paste(image, (index * 512, 0))
        draw.text((index * 512 + 12, 522), f"{label} | t={args.time:.2f}s", fill="black")

    figure.save(args.output / "triptych.png")

    mesh_capture = cv2.VideoCapture(str(args.mesh_video))
    model_capture = cv2.VideoCapture(str(args.model_video))
    if not mesh_capture.isOpened() or not model_capture.isOpened():
        raise RuntimeError("Could not open both comparison videos")
    fps = 25
    with wave.open(str(args.audio), "rb") as audio_file:
        audio_duration = audio_file.getnframes() / audio_file.getframerate()
    frame_count = min(
        int(mesh_capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        int(model_capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        round(audio_duration * fps),
    )
    if frame_count < 1:
        raise ValueError("No matched frames available for the triptych video")

    silent_path = args.output / "triptych_silent.mp4"
    final_video = args.output / "brushstroke_triptych_sadtalker.mp4"
    writer = cv2.VideoWriter(str(silent_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1536, 552))
    if not writer.isOpened():
        raise RuntimeError("Could not open triptych video writer")
    labels = ("Source painting", "Mesh + ARAP", args.model_label)
    try:
        for index in range(frame_count):
            mesh_ok, mesh_frame = mesh_capture.read()
            model_ok, model_frame = model_capture.read()
            if not mesh_ok or not model_ok:
                raise RuntimeError(f"Comparison video ended early at frame {index}")
            mesh_rgb = cv2.cvtColor(mesh_frame, cv2.COLOR_BGR2RGB)
            mesh_rgb = cv2.resize(mesh_rgb[75:295, 105:325], (512, 512), interpolation=cv2.INTER_CUBIC)
            model_rgb = cv2.cvtColor(model_frame, cv2.COLOR_BGR2RGB)
            model_rgb = cv2.resize(model_rgb, (512, 512), interpolation=cv2.INTER_LANCZOS4)
            frames = (source, Image.fromarray(mesh_rgb), Image.fromarray(model_rgb))
            canvas = Image.new("RGB", (1536, 552), "white")
            draw = ImageDraw.Draw(canvas)
            for index_panel, (label, image) in enumerate(zip(labels, frames)):
                canvas.paste(image, (index_panel * 512, 0))
                draw.text((index_panel * 512 + 12, 522), f"{label} | {index / fps:.2f}s", fill="black")
            writer.write(cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR))
            if index % 50 == 0:
                print(f"assembled {index}/{frame_count} triptych frames", flush=True)
    finally:
        writer.release()
        mesh_capture.release()
        model_capture.release()

    import imageio_ffmpeg
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([
        ffmpeg, "-v", "error", "-nostdin", "-y", "-i", str(silent_path), "-i", str(args.audio),
        "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-crf", "18",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-shortest",
        "-movflags", "+faststart", str(final_video),
    ], check=True)
    silent_path.unlink()

    metadata = {
        "timestamp_seconds": args.time,
        "source": str(args.source),
        "mesh_video": str(args.mesh_video),
        "model_video": str(args.model_video),
        "audio": str(args.audio),
        "triptych_video": str(final_video),
        "triptych_video_frames": frame_count,
        "triptych_video_fps": fps,
        "model_label": args.model_label,
        "interpretation": "Matched-time visual comparison only; inspect outputs before making texture or fidelity claims.",
    }
    (args.output / "comparison.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(args.output / "triptych.png")
    print(final_video)


if __name__ == "__main__":
    main()
