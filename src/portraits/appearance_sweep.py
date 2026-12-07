"""Fast appearance-strength sweep on sampled frames from a saved ARAP run."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .hybrid_appearance import (
    apply_residual, autoregressive_residual, diffuse_residual,
    mesh_strain_field, polygon_protection,
)
from .io import save_json


def run(output, motion_run=Path("runs/m2-female-smooth-001"),
        source_run=Path("runs/m1-vermeer-static-001"),
        mesh_run=Path("runs/articulation-review-001"),
        strengths=(0.45, 1.0, 2.0, 4.0)):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    motion_run, source_run, mesh_run = map(Path, (motion_run, source_run, mesh_run))
    mesh_path = mesh_run / "mesh.npz"
    timing_path = motion_run / "timing.json"
    expected = json.loads(timing_path.read_text()).get("mesh_sha256")
    from .io import digest
    if expected and digest(mesh_path) != expected:
        raise ValueError("Mesh topology hash does not match motion run")
    mesh = np.load(mesh_path)
    vertices = np.load(motion_run / "vertices.npy", mmap_mode="r")
    paths = sorted((motion_run / "frames").glob("*.png"))
    if len(paths) != len(vertices) or vertices.shape[1:] != mesh["P"].shape:
        raise ValueError("Frames, vertices, and mesh topology do not align")
    image0 = np.asarray(Image.open(paths[0]).convert("RGB"))
    h, w = image0.shape[:2]
    protected, names = polygon_protection(Path("data/annotations/girl_pearl.json"),
                                           source_run / "portrait.json", (h, w))
    indices = sorted(set([0, len(paths)//8, len(paths)//4, len(paths)//2,
                          3*len(paths)//4, len(paths)-1]))
    selected = set(indices)
    previous = None
    residuals = {}
    for i, pose in enumerate(vertices):
        raw = mesh_strain_field(mesh["P"], pose, mesh["T"], (h, w))
        current = autoregressive_residual(diffuse_residual(raw), previous)
        previous = current
        if i in selected:
            residuals[i] = current.copy()
    strengths = tuple(float(x) for x in strengths)
    if not strengths or min(strengths) < 0 or not np.isfinite(strengths).all():
        raise ValueError("Strengths must be finite, nonnegative values")
    crop = (slice(72, 330), slice(92, 287))
    tile_w, tile_h = crop[1].stop-crop[1].start, crop[0].stop-crop[0].start
    labels = ["mesh only"] + [f"residual strength {s:g}" for s in strengths]
    sheet = Image.new("RGB", ((len(labels)) * tile_w, len(indices) * (tile_h + 24)), "white")
    rows = []
    for row_id, i in enumerate(indices):
        base = np.asarray(Image.open(paths[i]).convert("RGB"))
        panels = [base]
        for s in strengths:
            panels.append(apply_residual(base, residuals[i], s, protected))
        y = row_id * (tile_h + 24)
        for col, panel in enumerate(panels):
            tile = Image.fromarray(panel[crop[0], crop[1]])
            x = col * tile_w
            sheet.paste(tile, (x, y))
            ImageDraw.Draw(sheet).text((x+4, y+tile_h+4), labels[col], fill="black")
        deltas = [float(np.abs(p.astype(float)-base).mean()) for p in panels[1:]]
        rows.append(dict(frame=i, mean_abs_pixel_delta_by_strength=deltas,
                         protected_feature_max_delta=max(int(np.abs(p.astype(int)-base.astype(int))[protected>=1].max()) for p in panels[1:])))
    sheet.save(output / "strength_sweep_face_crops.png")
    save_json(output / "sweep.json", dict(status="REVIEW_REQUIRED", frames=indices,
        strengths=strengths, protected_features=names, rows=rows,
        note="Appearance residual only; no learned diffusion model or geometry changes. Inspect high-strength texture and temporal transitions before selecting a setting."))
    return dict(output=str(output), sampled_frames=indices, strengths=strengths)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("runs/hybrid-appearance-sweep-001"))
    args = p.parse_args()
    print(json.dumps(run(args.output), indent=2))


if __name__ == "__main__":
    main()
