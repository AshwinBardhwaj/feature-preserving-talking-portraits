"""Fetch the historical Browning painting/audio and prepare a review crop.

Run with .venv-tracking because it supplies MediaPipe's visual face landmarks.
The portrait file is catalogued by the National Portrait Gallery as an 1884
oil-on-canvas painting. No photograph is used for this example.
"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from PIL import Image, ImageDraw


ROOT = Path("runs/browning_1889")
CONFIG = json.loads(Path("configs/browning_1889.json").read_text(encoding="utf-8"))
URLS = {
    "painting.jpg": "https://commons.wikimedia.org/wiki/Special:FilePath/Robert_Browning_by_Rudolph_Lehmann.jpg",
    "browning_original.mp3": "https://archive.org/download/RobertBrowningTryingToReciteHisPoem1889EdisonCylinder/RobertBrowningRecitesHisPoem1889EdisonCylinder.mp3",
}


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    for filename, url in URLS.items():
        path = ROOT / filename
        if not path.exists():
            request = urllib.request.Request(url, headers={"User-Agent": "CS180-final-project/1.0"})
            with urllib.request.urlopen(request, timeout=45) as response, path.open("wb") as output:
                output.write(response.read())

    x0, y0, x1, y1 = CONFIG["crop_xyxy"]
    original = cv2.imread(str(ROOT / "painting.jpg"), cv2.IMREAD_COLOR)
    if original is None:
        raise RuntimeError("Could not read downloaded painting")
    h, w = original.shape[:2]
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError("Configured crop is outside the painting image")
    image = cv2.resize(original[y0:y1, x0:x1], tuple(CONFIG["crop_size"]), interpolation=cv2.INTER_AREA)
    crop_path = ROOT / "painting_crop.png"
    cv2.imwrite(str(crop_path), image)

    model_path = Path(".tools/face_landmarker.task")
    if not model_path.exists():
        raise FileNotFoundError("Download MediaPipe face_landmarker.task into .tools first")
    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.4,
        min_face_presence_confidence=0.4,
    )
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    with vision.FaceLandmarker.create_from_options(options) as detector:
        result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if len(result.face_landmarks) != 1:
        raise RuntimeError(f"Expected one painted face, detected {len(result.face_landmarks)}")
    points = np.array([[p.x * image.shape[1], p.y * image.shape[0], p.z * image.shape[1]]
                       for p in result.face_landmarks[0]], dtype=float)
    np.save(ROOT / "landmarks_detected.npy", points)

    review = Image.fromarray(rgb)
    draw = ImageDraw.Draw(review)
    for index in (61, 40, 37, 0, 267, 270, 291, 91, 84, 17, 314, 321,
                  78, 80, 82, 13, 312, 310, 308, 88, 87, 14, 317, 318,
                  172, 150, 152, 377, 379, 365):
        px, py = np.round(points[index, :2]).astype(int)
        draw.ellipse((px - 2, py - 2, px + 2, py + 2), fill=(255, 40, 30))
    review.save(ROOT / "landmark_overlay.jpg", quality=95)
    Image.fromarray(rgb).crop((270, 285, 410, 385)).resize((840, 600)).save(ROOT / "mouth_zoom.png")

    (ROOT / "SOURCES.txt").write_text(
        "Painting: Robert Browning, Rudolf Lehmann, 1884, oil on canvas, "
        "National Portrait Gallery NPG 839. Catalog record: " + CONFIG["painting"]["record"] + "\n"
        "Digital image: " + CONFIG["painting"]["digital_image"] + "\n"
        "Audio: Robert Browning trying to recite his poem (1889 Edison Cylinder), "
        "Internet Archive. The item's metadata carries Public Domain Mark 1.0: "
        + CONFIG["audio"]["source"] + "\n"
        "The transcript is a listening aid from Public Domain Review; one word is marked inaudible: "
        + CONFIG["audio"]["transcript_source"] + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"painting": str(ROOT / "painting.jpg"), "crop": str(crop_path),
                      "landmarks": len(points), "audio": str(ROOT / "browning_original.mp3")}, indent=2))


if __name__ == "__main__":
    main()
