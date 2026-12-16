"""Registry of the paintings used across styles: where the scan is, how it is cropped, and its stroke scale.

Every painting has a working image (the canvas the mesh is built on) and a larger ``detail`` copy of the same
view cut from the full-resolution scan. Stroke units are found on the detail copy, because single strokes are
only 2-3 pixels wide on the working canvases. ``stroke_width`` is the width of one visible stroke in detail
pixels at ``detail_scale``; it was set per painting by looking at close-ups (see runs/stroke-dabs-001).
``closeup`` is a region (x0, y0, x1, y1, working pixels) that shows the paint handling well.
"""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
GALLERY = Path("data/gallery/portraits_crop")
STYLES = Path("data/styles/portraits_crop")
PAINTINGS = {
    "van_gogh": dict(title="Van Gogh, Self-Portrait (1889)", short="Van Gogh 1889", style="Thick impasto", crop=GALLERY,
                     detail_scale=4, stroke_width=15, closeup=(180, 270, 250, 322)),
    "van_gogh_1887": dict(title="Van Gogh, Self-Portrait (1887)", short="Van Gogh 1887", style="Divisionist dabs", crop=STYLES,
                          detail_scale=4, stroke_width=12, closeup=(60, 60, 130, 112)),
    "renoir_samary": dict(title="Renoir, Jeanne Samary (1877)", short="Renoir", style="Loose impressionist", crop=STYLES,
                          detail_scale=4, stroke_width=14, closeup=(300, 140, 370, 192)),
    "rembrandt": dict(title="Rembrandt, Self-Portrait (1659)", short="Rembrandt", style="Late impasto and glazes", crop=GALLERY,
                      source="data/styles/rembrandt_hires.jpg", source_scale=3090 / 960, detail_scale=4, stroke_width=14,
                      closeup=(150, 150, 220, 202)),
    "modigliani_hebuterne": dict(title="Modigliani, Jeanne Hébuterne (1919)", short="Modigliani", style="Flat, outlined colour", crop=STYLES,
                                 detail_scale=3, stroke_width=14, closeup=(200, 150, 270, 202)),
    "young_woman": dict(title="Vermeer, Study of a Young Woman", short="Vermeer study", style="Smooth blended paint", crop=GALLERY,
                        source="data/styles/young_woman_hires.jpg", source_scale=3454 / 960, detail_scale=4, stroke_width=14,
                        closeup=(170, 190, 240, 242)),
    "mona_lisa": dict(title="Leonardo, Mona Lisa", short="Mona Lisa", style="Sfumato", crop=GALLERY,
                      detail_scale=3, stroke_width=12, closeup=(170, 200, 240, 252)),
    "girl_pearl": dict(title="Vermeer, Girl with a Pearl Earring", short="Girl with a Pearl Earring", style="Smooth blended paint",
                       source="proposal_revision/artwork/girl_pearl.jpg", box=(0, 0, 2112, 2500), size=(433, 512),
                       working="runs/m1-vermeer-static-001/neutral.png", detail_scale=4, stroke_width=14, closeup=(200, 70, 270, 122)),
    "browning": dict(title="Lehmann, Robert Browning (1884)", short="Lehmann", style="Academic portrait",
                     source="runs/browning_1889/painting.jpg", config="configs/browning_1889.json", size=(448, 560),
                     working="runs/browning_1889/painting_crop.png", landmarks="runs/browning_1889/landmarks_detected.npy",
                     detail_scale=4, stroke_width=14, closeup=(60, 150, 130, 202)),
    "sharaku_oniji": dict(title="Sharaku, The actor Ōtani Oniji (1794, woodblock print)", short="Sharaku print", style="Flat printed colour",
                          source="data/styles/sharaku_oniji.jpg", box=(1900, 1250, 3340, 3050), size=(448, 560),
                          detail_scale=3, stroke_width=14, closeup=(200, 200, 270, 252)),
}


def _box(entry, key):
    """Source file, crop box in source pixels, and working size (width, height)."""
    if "crop" in entry:
        crop = json.loads((entry["crop"] / f"{key}_crop.json").read_text())
        scale = entry.get("source_scale", 1.)
        return entry.get("source", crop["source"].replace("\\", "/")), [v * scale for v in crop["box"]], tuple(crop["output_size"])
    if "config" in entry:
        return entry["source"], json.loads(Path(entry["config"]).read_text(encoding="utf-8"))["crop_xyxy"], entry["size"]
    return entry["source"], entry["box"], entry["size"]


def working_image(key):
    entry = PAINTINGS[key]
    if "working" in entry:
        return np.asarray(Image.open(entry["working"]).convert("RGB"))
    if "crop" in entry:
        return np.asarray(Image.open(entry["crop"] / f"{key}.png").convert("RGB"))
    return detail_image(key, 1)


def detail_image(key, scale=None):
    """The working view cut from the full-resolution scan, ``scale`` times the working size."""
    entry = PAINTINGS[key]
    scale = entry["detail_scale"] if scale is None else scale
    source, (x0, y0, x1, y1), (width, height) = _box(entry, key)
    scan = np.asarray(Image.open(source).convert("RGB"))
    matrix = np.array([[(x1 - x0) / (width * scale), 0, x0], [0, (y1 - y0) / (height * scale), y0]], float)
    native = (x1 - x0) / (width * scale)
    if native > 1:  # shrinking: average over the source pixels each output pixel covers
        scan = cv2.GaussianBlur(scan, (0, 0), .5 * native) if native > 1.5 else scan
    return cv2.warpAffine(scan, matrix, (int(round(width * scale)), int(round(height * scale))),
                          flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


def native_scale(key):
    """Scan pixels per working pixel: the largest detail scale that adds real information."""
    _, (x0, _, x1, _), (width, _) = _box(PAINTINGS[key], key)
    return (x1 - x0) / width


def landmarks(key):
    entry = PAINTINGS[key]
    path = Path(entry["landmarks"]) if "landmarks" in entry else (entry["crop"] / f"{key}_landmarks.npy" if "crop" in entry else None)
    return np.load(path) if path is not None and path.exists() else None
