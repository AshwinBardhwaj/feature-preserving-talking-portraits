"""Mesh-conditioned, autoregressive appearance-residual feasibility pilot.

This is not a learned diffusion model. It turns local 2-D ARAP area strain into
a small scalar illumination residual, applies spatial heat diffusion to that
residual, and blends it with the previous frame's residual. Geometry and
painted high-frequency detail stay in the existing mesh-warped image.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .io import digest, save_json
from .mesh import edge_matrices


def mesh_strain_field(reference, pose, triangles, shape, limit=0.12):
    """Rasterize bounded log-area strain from an ARAP mesh into image space."""
    reference = np.asarray(reference, dtype=float)
    pose = np.asarray(pose, dtype=float)
    triangles = np.asarray(triangles, dtype=int)
    h, w = shape
    if (reference.ndim != 2 or reference.shape[1] != 2 or pose.shape != reference.shape or
            triangles.ndim != 2 or triangles.shape[1] != 3 or
            not np.isfinite(reference).all() or not np.isfinite(pose).all() or
            np.any(triangles < 0) or np.any(triangles >= len(reference)) or
            not np.isfinite(limit) or limit <= 0):
        raise ValueError("Invalid mesh strain inputs")
    src = edge_matrices(reference, triangles)
    dst = edge_matrices(pose, triangles)
    src_det = np.linalg.det(src)
    dst_det = np.linalg.det(dst)
    if np.any(src_det <= 0) or np.any(dst_det <= 0):
        raise ValueError("Mesh strain requires positive source and destination areas")
    values = np.clip(np.log(dst_det / src_det), -limit, limit)
    field = np.zeros((h, w), dtype=np.float32)
    coverage = np.zeros((h, w), dtype=np.uint8)
    for tri, value in zip(triangles, values):
        polygon = np.round(pose[tri]).astype(np.int32)
        polygon[:, 0] = np.clip(polygon[:, 0], 0, w - 1)
        polygon[:, 1] = np.clip(polygon[:, 1], 0, h - 1)
        cv2.fillConvexPoly(field, polygon, float(value), lineType=cv2.LINE_AA)
        cv2.fillConvexPoly(coverage, polygon, 1, lineType=cv2.LINE_8)
    field[coverage == 0] = 0
    return field


def diffuse_residual(field, steps=4, strength=0.18):
    """Denoise a scalar residual with a few explicit heat-diffusion steps."""
    field = np.asarray(field, dtype=np.float32)
    if field.ndim != 2 or not np.isfinite(field).all() or steps < 0 or not 0 <= strength <= 0.24:
        raise ValueError("Invalid residual diffusion parameters")
    result = field.copy()
    for _ in range(steps):
        neighbors = cv2.filter2D(result, -1, np.array(
            [[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=np.float32) / 4,
            borderType=cv2.BORDER_REFLECT)
        result = result * (1 - strength) + neighbors * strength
    return result


def autoregressive_residual(current, previous, retention=0.72):
    """Smooth lighting state over time without feeding rendered pixels back."""
    current = np.asarray(current, dtype=np.float32)
    if not np.isfinite(current).all() or not 0 <= retention < 1:
        raise ValueError("Invalid autoregressive residual")
    if previous is None:
        return current.copy()
    previous = np.asarray(previous, dtype=np.float32)
    if previous.shape != current.shape or not np.isfinite(previous).all():
        raise ValueError("Previous residual shape or values are invalid")
    return retention * previous + (1 - retention) * current


def apply_residual(image, residual, strength=0.45, protected=None):
    """Apply subtle multiplicative illumination while retaining source texture."""
    image = np.asarray(image)
    residual = np.asarray(residual, dtype=np.float32)
    if image.ndim != 3 or image.shape[2] != 3 or residual.shape != image.shape[:2]:
        raise ValueError("Image and residual dimensions do not match")
    if not np.isfinite(image).all() or not np.isfinite(residual).all() or not 0 <= strength <= 4:
        raise ValueError("Invalid appearance residual")
    alpha = np.ones(residual.shape, dtype=np.float32)
    if protected is not None:
        protected = np.asarray(protected, dtype=np.float32)
        if protected.shape != residual.shape or not np.isfinite(protected).all() or protected.min() < 0 or protected.max() > 1:
            raise ValueError("Protection mask must match the image and lie in [0,1]")
        alpha = 1 - protected
    gain = np.clip(1 + strength * residual, 0.88, 1.12)
    rendered = image.astype(np.float32) * (1 + (gain - 1)[..., None] * alpha[..., None])
    return np.clip(np.round(rendered), 0, 255).astype(np.uint8)


def polygon_protection(annotations_path, portrait_meta_path, shape, names=("left_eye", "right_eye", "nose_bridge", "pearl")):
    """Load the existing provisional feature polygons as hard residual guards."""
    if not annotations_path.exists() or not portrait_meta_path.exists():
        return np.zeros(shape, dtype=np.float32), []
    annotations = json.loads(annotations_path.read_text(encoding="utf-8"))
    meta = json.loads(portrait_meta_path.read_text(encoding="utf-8"))
    affine = np.asarray(meta["source_to_working"], dtype=float)
    if annotations.get("source_hash") != meta.get("source_hash"):
        raise ValueError("Feature annotations and portrait metadata refer to different source images")
    h, w = shape
    mask = np.zeros((h, w), dtype=np.uint8)
    present = []
    for name in names:
        if name not in annotations.get("masks", {}):
            continue
        points = np.asarray(annotations["masks"][name], dtype=float)
        points = (np.c_[points, np.ones(len(points))] @ affine.T)[:, :2]
        cv2.fillPoly(mask, [np.round(points).astype(np.int32)], 255)
        present.append(name)
    mask = cv2.dilate(mask, np.ones((3, 3), dtype=np.uint8))
    return mask.astype(np.float32) / 255, present


def run(motion_run, source_run, output, retention=0.72, strength=0.45, max_frames=None,
        mesh_run="runs/articulation-review-001"):
    motion_run, source_run, output, mesh_run = map(Path, (motion_run, source_run, output, mesh_run))
    output.mkdir(parents=True, exist_ok=False)
    frame_dir = motion_run / "frames"
    mesh_path = mesh_run / "mesh.npz"
    timing_path = motion_run / "timing.json"
    if timing_path.exists():
        expected_hash = json.loads(timing_path.read_text(encoding="utf-8")).get("mesh_sha256")
        if expected_hash and digest(mesh_path) != expected_hash:
            raise ValueError("Mesh topology hash does not match the motion run")
    mesh = np.load(mesh_path)
    reference, triangles = mesh["P"], mesh["T"]
    vertices = np.load(motion_run / "vertices.npy", mmap_mode="r")
    frame_paths = sorted(frame_dir.glob("*.png"))
    frame_count = min(len(frame_paths), len(vertices))
    if max_frames is not None:
        if max_frames < 1:
            raise ValueError("max_frames must be positive")
        frame_count = min(frame_count, max_frames)
    if frame_count == 0 or len(frame_paths) != len(vertices) or vertices.shape[1:] != reference.shape:
        raise ValueError("Motion frames and saved mesh vertices must be nonempty and aligned")
    first = np.asarray(Image.open(frame_paths[0]).convert("RGB"))
    h, w = first.shape[:2]
    protected, protected_names = polygon_protection(
        Path("data/annotations/girl_pearl.json"), source_run / "portrait.json", (h, w))
    previous = None
    metrics = []
    sample_ids = sorted(set([0, frame_count // 4, frame_count // 2, 3 * frame_count // 4, frame_count - 1]))
    samples = []
    start = time.perf_counter()
    for i in range(frame_count):
        image = np.asarray(Image.open(frame_paths[i]).convert("RGB"))
        if image.shape != first.shape:
            raise ValueError(f"Frame {i} has inconsistent dimensions")
        raw = mesh_strain_field(reference, vertices[i], triangles, (h, w))
        denoised = diffuse_residual(raw)
        current = autoregressive_residual(denoised, previous, retention)
        rendered = apply_residual(image, current, strength, protected)
        previous = current
        changed = np.any(rendered != image, axis=2)
        row = dict(frame=i, changed_pixel_fraction=float(changed.mean()),
                   mean_abs_pixel_delta=float(np.abs(rendered.astype(float) - image).mean()),
                   max_abs_pixel_delta=int(np.abs(rendered.astype(int) - image.astype(int)).max()),
                   residual_rms=float(np.sqrt(np.mean(current ** 2))),
                   protected_feature_delta_max=int(np.abs(rendered.astype(int) - image.astype(int))[protected >= 1, :].max()) if np.any(protected >= 1) else 0)
        metrics.append(row)
        if i in sample_ids:
            panel = Image.new("RGB", (w * 2, h + 34), "white")
            panel.paste(Image.fromarray(image), (0, 0))
            panel.paste(Image.fromarray(rendered), (w, 0))
            draw = ImageDraw.Draw(panel)
            draw.text((8, h + 10), f"Mesh only | frame {i}", fill="black")
            draw.text((w + 8, h + 10), "Mesh + AR appearance residual", fill="black")
            samples.append(panel)
            Image.fromarray(rendered).save(output / f"frame_{i:04d}_hybrid.png")
        if i % 50 == 0:
            print(f"processed {i + 1}/{frame_count}", flush=True)
    if samples:
        contact = Image.new("RGB", (w * 2, sum(s.height for s in samples)), "#ddd")
        y = 0
        for panel in samples:
            contact.paste(panel, (0, y)); y += panel.height
        contact.save(output / "comparison_contact_sheet.png")
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics[0])); writer.writeheader(); writer.writerows(metrics)
    report = dict(status="REVIEW_REQUIRED", frames=frame_count, source_run=str(source_run),
        mesh_run=str(mesh_run), motion_run=str(motion_run),
        method="2-D ARAP log-area residual; four spatial heat-diffusion steps; autoregressive residual state; multiplicative low-amplitude shading",
        learned_diffusion_model=False, geometry_source="existing ARAP vertices; no geometry changes in appearance stage",
        autoregressive_state="illumination residual only; rendered pixels are never fed back",
        residual_strength=strength, temporal_retention=retention, spatial_diffusion_steps=4,
        protected_feature_masks=protected_names, protected_feature_max_delta=max(r["protected_feature_delta_max"] for r in metrics),
        mean_abs_pixel_delta=float(np.mean([r["mean_abs_pixel_delta"] for r in metrics])),
        max_abs_pixel_delta=max(r["max_abs_pixel_delta"] for r in metrics),
        changed_pixel_fraction=float(np.mean([r["changed_pixel_fraction"] for r in metrics])),
        wall_seconds=time.perf_counter() - start,
        limitation="Mesh is 2-D and current speech rig drives mouth/jaw/cheek controls only. This tests texture-safe residual lighting, not full-head/eye motion, learned diffusion, or Hallo2 quality.",
        visual_review="PENDING; inspect comparison_contact_sheet.png")
    save_json(output / "experiment.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion-run", type=Path, default=Path("runs/m2-female-smooth-001"))
    parser.add_argument("--source-run", type=Path, default=Path("runs/m1-vermeer-static-001"),
                        help="Run with matching neutral image and portrait metadata")
    parser.add_argument("--mesh-run", type=Path, default=Path("runs/articulation-review-001"),
                        help="Run whose topology generated the motion vertices")
    parser.add_argument("--output", type=Path, default=Path("runs/hybrid-appearance-001"))
    parser.add_argument("--retention", type=float, default=0.72)
    parser.add_argument("--strength", type=float, default=0.45)
    parser.add_argument("--max-frames", type=int)
    args = parser.parse_args()
    print(json.dumps(run(args.motion_run, args.source_run, args.output, args.retention,
                         args.strength, args.max_frames, args.mesh_run), indent=2))


if __name__ == "__main__":
    main()
