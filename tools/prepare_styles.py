"""Crop and landmark the cross-style paintings (visual annotation only; MediaPipe is not a motion model).

Same crop rule and 448x560 working size as tools/track_gallery.py. For each painting in data/styles that has a
detectable face this writes data/styles/portraits_crop/<key>.png, <key>_landmarks.npy (478 points, working
pixels), <key>_crop.json (box in source pixels) and <key>_annotation.png for review. Paintings without a
detected face are reported and left for stroke analysis only.

Run from the project root:  .venv-tracking/Scripts/python tools/prepare_styles.py
"""
import json
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

ROOT = Path("data/styles")
KEYS = sys.argv[1:] or ["van_gogh_1887", "renoir_samary", "modigliani_hebuterne", "sharaku_oniji"]


def detect(detector, bgr):
    result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    if not result.face_landmarks:
        return None
    return np.array([[l.x * bgr.shape[1], l.y * bgr.shape[0], l.z * bgr.shape[1]] for l in result.face_landmarks[0]])


if __name__ == "__main__":
    work = ROOT / "portraits_crop"
    work.mkdir(exist_ok=True)
    options = vision.FaceLandmarkerOptions(base_options=python.BaseOptions(model_asset_path=".tools/face_landmarker.task"),
                                           running_mode=vision.RunningMode.IMAGE, num_faces=1,
                                           min_face_detection_confidence=.3, min_face_presence_confidence=.3)
    with vision.FaceLandmarker.create_from_options(options) as detector:
        for key in KEYS:
            original = cv2.imread(str(ROOT / f"{key}.jpg"))
            h, w = original.shape[:2]
            small = cv2.resize(original, (1024, round(1024 * h / w)), interpolation=cv2.INTER_AREA)
            first = detect(detector, small)
            if first is None:
                print(key, "NO FACE", flush=True)
                continue
            initial = first[:, :2] * (w / 1024)
            lo, hi = initial.min(0), initial.max(0)
            crop_width = (hi[0] - lo[0]) * 2.05
            crop_height = crop_width * 1.25
            x = (hi[0] + lo[0] - crop_width) / 2
            y = lo[1] - .25 * (hi[1] - lo[1])
            x = max(0, min(x, w - crop_width)); y = max(0, min(y, h - crop_height))
            x0, y0, x1, y1 = map(int, [x, y, min(w, x + crop_width), min(h, y + crop_height)])
            frame = cv2.resize(original[y0:y1, x0:x1], (448, 560), interpolation=cv2.INTER_AREA)
            landmarks = detect(detector, frame)
            if landmarks is None:
                print(key, "NO FACE IN CROP", flush=True)
                continue
            cv2.imwrite(str(work / f"{key}.png"), frame)
            np.save(work / f"{key}_landmarks.npy", landmarks)
            (work / f"{key}_crop.json").write_text(json.dumps(dict(source=str(ROOT / f"{key}.jpg"), box=[x0, y0, x1, y1], output_size=[448, 560])))
            review = cv2.resize(frame, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            for px, py in landmarks[:, :2] * 2:
                cv2.circle(review, (int(round(px)), int(round(py))), 1, (0, 255, 0), -1)
            cv2.imwrite(str(work / f"{key}_annotation.png"), review)
            print(key, "ok", [x0, y0, x1, y1], flush=True)
