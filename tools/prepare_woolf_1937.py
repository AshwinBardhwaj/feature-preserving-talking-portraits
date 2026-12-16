"""Fetch the Virginia Woolf recording and Roger Fry's painted portrait, cut the excerpt, crop the painting, detect landmarks.

Run from the project root with .venv-tracking (it has MediaPipe):
  .venv-tracking/Scripts/python tools/prepare_woolf_1937.py
Existing downloads are kept and re-verified against the hashes in configs/woolf_1937.json.
"""
import hashlib
import json
import subprocess
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from PIL import Image, ImageDraw

ROOT = Path("runs/woolf_1937")
CONFIG = json.loads(Path("configs/woolf_1937.json").read_text(encoding="utf-8"))
FFMPEG = Path(".tools/ffmpeg-bin/ffmpeg.exe").resolve()
AGENT = {"User-Agent": "PortraitResearch/1.0 academic project"}
FILES = {"painting": ROOT / "source/fry_virginia_woolf_c1917.jpg", "audio": ROOT / "source/woolf_craftsmanship_1937_original.flac"}
SHOWN = (61, 40, 37, 0, 267, 270, 291, 91, 84, 17, 314, 321, 78, 80, 82, 13, 312, 310, 308, 88, 87, 14, 317, 318,
         172, 150, 152, 377, 379, 365, 136, 397, 33, 133, 362, 263, 168, 6, 197)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ffmpeg(*args):
    subprocess.run([str(FFMPEG), "-v", "error", "-nostdin", "-y", *map(str, args)], check=True)


def main():
    for folder in ("source", "audio", "rig"):
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    for key, path in FILES.items():
        if not path.exists():
            with urllib.request.urlopen(urllib.request.Request(CONFIG[key]["download"], headers=AGENT), timeout=120) as response:
                path.write_bytes(response.read())
        if sha256(path) != CONFIG[key]["sha256"]:
            raise RuntimeError(f"{path} does not match the recorded SHA-256")

    # Excerpt: cut only. One copy as downloaded (stereo 44.1 kHz), one mono 16 kHz for the aligner, one with gain for the video.
    excerpt = CONFIG["excerpt"]
    start, length = excerpt["start_seconds_in_recording"], excerpt["duration_seconds"]
    cut = ["-ss", start, "-t", length, "-i", FILES["audio"]]
    outputs = {"woolf_excerpt_197.0-237.2_original.wav": [], "woolf_excerpt_mono16k.wav": ["-ac", "1", "-ar", "16000"],
               "woolf_excerpt_gain11dB.wav": ["-af", "volume=11dB"]}
    for name, options in outputs.items():
        if not (ROOT / "audio" / name).exists():
            ffmpeg(*cut, *options, "-c:a", "pcm_s16le", ROOT / "audio" / name)

    x0, y0, x1, y1 = CONFIG["crop_xyxy"]
    original = cv2.imread(str(FILES["painting"]), cv2.IMREAD_COLOR)
    image = cv2.resize(original[y0:y1, x0:x1], tuple(CONFIG["crop_size"]), interpolation=cv2.INTER_LANCZOS4)
    cv2.imwrite(str(ROOT / "rig/painting_crop.png"), image)

    options = vision.FaceLandmarkerOptions(base_options=python.BaseOptions(model_asset_path=".tools/face_landmarker.task"),
                                           running_mode=vision.RunningMode.IMAGE, num_faces=1,
                                           min_face_detection_confidence=.4, min_face_presence_confidence=.4)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    with vision.FaceLandmarker.create_from_options(options) as detector:
        result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    if len(result.face_landmarks) != 1:
        raise RuntimeError(f"Expected one painted face, detected {len(result.face_landmarks)}")
    points = np.array([[p.x * image.shape[1], p.y * image.shape[0], p.z * image.shape[1]] for p in result.face_landmarks[0]])
    np.save(ROOT / "rig/landmarks_detected.npy", points)

    review = Image.fromarray(rgb).resize((896, 1120), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(review)
    for index in SHOWN:
        px, py = points[index, :2] * 2
        draw.ellipse((px - 3, py - 3, px + 3, py + 3), outline=(255, 40, 30))
    review.save(ROOT / "rig/landmark_overlay.jpg", quality=95)
    mouth = points[[61, 291, 0, 17], :2]
    lo, hi = mouth.min(0) - 30, mouth.max(0) + 30
    zoom = Image.fromarray(rgb).crop((*lo, *hi))
    zoom = zoom.resize((zoom.width * 8, zoom.height * 8), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(zoom)
    for index in SHOWN[:24]:
        px, py = (points[index, :2] - lo) * 8
        draw.ellipse((px - 4, py - 4, px + 4, py + 4), outline=(255, 40, 30) if index in (61, 40, 37, 0, 267, 270, 291, 91, 84, 17, 314, 321) else (40, 220, 255))
    zoom.save(ROOT / "rig/mouth_zoom_detected.png")
    print(json.dumps({"landmarks": len(points), "mouth_width_px": float(np.linalg.norm(points[308, :2] - points[78, :2])),
                      "audio_sha256": sha256(FILES["audio"]), "painting_sha256": sha256(FILES["painting"]),
                      "excerpts": {name: sha256(ROOT / "audio" / name) for name in outputs}}, indent=1))


if __name__ == "__main__":
    main()
