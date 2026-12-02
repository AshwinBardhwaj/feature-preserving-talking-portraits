import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


ASSETS = {
    "mona_lisa": ("0403529ec3f8ec8ef9900fd6c49b341da6235a07a9a8a44f75e628b93980e07d", [2835, 4289]),
    "girl_pearl": ("85e438a95db957491b2e77defa23266c7b806428079ca9149308794875aecedd", [2112, 2500]),
    "van_gogh": ("4eb378a30f6f23c4891b79d589236af65f9cfb6470c3ddd3ab30f62983faa60b", [3142, 4096]),
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def transform(points, affine):
    points = np.asarray(points, dtype=float)
    return (np.c_[points, np.ones(len(points))] @ np.asarray(affine).T)[:, :2]


def prepare(root, long_edge):
    records = []
    for name, (expected, size) in ASSETS.items():
        path = root / "proposal_revision/artwork" / (name + ".jpg")
        actual = digest(path)
        with Image.open(path) as im:
            if actual != expected or list(im.size) != size:
                raise ValueError(f"Asset mismatch: {name}")
            records.append(dict(id=name, path=str(path.relative_to(root)), sha256=actual,
                                dimensions=size, attribution_register="proposal_revision/credits/artwork_sources.txt"))
    save_json(root / "data/raw/manifest.json", records)
    path = root / "proposal_revision/artwork/girl_pearl.jpg"
    with Image.open(path) as im:
        w, h = im.size
        size = (round(w * long_edge / max(w, h)), round(h * long_edge / max(w, h)))
        # Pillow resize maps pixel centers with a half-pixel offset.
        sx, sy = size[0] / w, size[1] / h
        affine = [[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]]
        image = im.convert("RGB").resize(size, Image.Resampling.LANCZOS)
    out = root / "data/working/girl_pearl.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    image.save(out)
    meta = dict(id="girl_pearl", source_path=str(path.relative_to(root)), source_hash=digest(path),
                original_dimensions=[w, h], working_dimensions=list(size), source_to_working=affine,
                crop=[0, 0, w, h], convention="RGB; x right, y down; integer pixel centers")
    save_json(root / "data/working/portrait.json", meta)
    return np.asarray(image), meta
