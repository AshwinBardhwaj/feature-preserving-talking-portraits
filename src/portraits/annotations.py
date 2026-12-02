import json
import numpy as np
from .io import save_json, transform


def load_or_seed(path, meta):
    """Seed from direct inspection of the actual 433x512 image, never proposal labels."""
    affine = np.asarray(meta["source_to_working"])
    if not path.exists():
        # Inner upper/lower rims remain distinct even at corners (positive source area).
        upper = [[150, 261], [154, 262], [159, 264], [164, 266], [170, 268], [176, 270], [182, 271]]
        lower = [[151, 264], [155, 267], [160, 270], [165, 272], [171, 273], [177, 273], [182, 272.5]]
        jaw = [[154, 288], [170, 299], [192, 299], [215, 289]]
        masks = {
            "left_eye": [[137, 182], [159, 182], [161, 202], [138, 204]],
            "right_eye": [[178, 189], [209, 190], [214, 212], [181, 214]],
            "nose_bridge": [[158, 207], [174, 210], [179, 245], [151, 248]],
            "pearl": [[258, 268], [275, 267], [280, 291], [260, 293]],
        }
        seed_affine = np.array([[433/2112, 0, (433/2112-1)/2],
                                [0, 512/2500, (512/2500-1)/2], [0, 0, 1]])
        inverse = np.linalg.inv(seed_affine)
        points = upper + lower + jaw
        names = [f"upper_{i}" for i in range(7)] + [f"lower_{i}" for i in range(7)] + [f"jaw_{i}" for i in range(4)]
        save_json(path, dict(schema_version=1, revision=1, coordinate_space="original_source_pixels",
                  source_hash=meta["source_hash"], names=names, points=transform(points, inverse).tolist(),
                  upper_ids=list(range(7)), lower_ids=list(range(7, 14)), jaw_ids=list(range(14, 18)),
                  masks={k: transform(v, inverse).tolist() for k, v in masks.items()},
                  annotator="Codex; direct image/crop inspection", reviewer=None, date="2026-11-15",
                  review_status="PROVISIONAL: human annotation and appearance review pending"))
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["source_hash"] != meta["source_hash"]:
        raise ValueError("Annotations belong to a different source")
    points = transform(data["points"], affine)
    if not np.isfinite(points).all() or len(np.unique(points, axis=0)) != len(points):
        raise ValueError("Invalid annotation points")
    if len(data["names"]) != len(points) or len(set(data["names"])) != len(points):
        raise ValueError("Annotation names must be unique and match points")
    masks = {k: transform(v, affine) for k, v in data["masks"].items()}
    return data, points, masks
