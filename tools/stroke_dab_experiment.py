"""Stroke-dab rigidity as an arm of the matched-motion ablation (successor of stroke_unit_experiment.py).

Arms: uniform, automatic isotropic, directional, and stroke dabs: the directional
metric, plus stiff interiors for the dabs found by portraits.brushstroke.stroke_dabs
on a full-resolution copy of the painting, and soft seams around them. Everything
else is as in stroke_unit_experiment.py: one mesh, targets, anchors, control weight
and area-weighted rigidity budget on moving triangles for all arms, the Phase 1
stroke measures with the same evaluation weights for every arm, and the split of
strain between dab-interior triangles, seam triangles and the rest.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from portraits.arap import Solver
from portraits.brushstroke import triangle_stiffness
from portraits import styles
from portraits.gallery import build_rig, motion, portrait_controls, targets_from_motion
from portraits.mesh import edge_matrices
from portraits.stroke_metrics import best_fit_rotation, stroke_measures, weighted_quantile
from portraits.validation import geometry_metrics, passes_geometry
from portraits.warp import inverse_warp

ARMS = ("uniform", "auto", "anisotropic", "stroke_dabs")
MEASURES = ("tangential_stretch", "shear_deg", "angle_change_deg")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("portrait")
    parser.add_argument("--output", type=Path, default=Path("runs/stroke-dab-arm-001"))
    parser.add_argument("--spacing-scale", type=float, default=.5)
    parser.add_argument("--frame-step", type=int, default=1)
    args = parser.parse_args()
    name = args.portrait
    out = args.output / name
    out.mkdir(parents=True, exist_ok=False)
    entry = styles.PAINTINGS[name]
    detail = styles.detail_image(name)
    root = Path("data/gallery/portraits_crop")
    source = np.asarray(Image.open(root / f"{name}.png").convert("RGB"))
    landmarks = np.load(root / f"{name}_landmarks.npy")
    p, t, c, a, stationary, _ = build_rig(source, landmarks, portrait_controls(name, landmarks), spacing_scale=args.spacing_scale)
    times, y, _, _ = motion(name)
    targets, width, normal = targets_from_motion(y, p[c[:32]], p[c[32:]])
    targets = targets[::args.frame_step]
    gates = json.loads(Path("runs/m1-vermeer-static-001/config.json").read_text())["gates"]
    area = np.linalg.det(edge_matrices(p, t)) / 2
    active = ~stationary
    configs = {}
    for arm in ARMS:
        weights, metric, meta = triangle_stiffness(source, p, t, arm, detail=detail, stroke_width=entry["stroke_width"])
        configs[arm] = (weights / np.average(weights[active], weights=area[active]), metric, meta)
    units = configs["stroke_dabs"][2]
    direction = configs["auto"][2]["direction"]
    centers = p[t].mean(1)
    poly = np.concatenate([p[c[:7]], p[c[7:14]][::-1]]).astype("float32")
    outside = np.array([cv2.pointPolygonTest(poly, tuple(map(float, q)), True) < -1 for q in centers])
    evaluation = area * active * outside * configs["auto"][2]["score"]
    interior, seam = units["interior"], units["seam"]
    subsets = {"all": evaluation, "interior": evaluation * interior, "seam": evaluation * seam, "unresolved": evaluation * ~(interior | seam)}
    peak = int(np.argmax(np.mean((targets[:, 9:12] - targets[:, 2:5]) @ normal, axis=1)))
    rows, peak_images = [], {}
    for arm in ARMS:
        weights, metric, _ = configs[arm]
        solver = Solver(p, t, c, a, width, 100, weights=weights, metrics=metric)
        previous = p.copy()
        for index, target in enumerate(targets):
            v, log = solver.solve(target, initial=previous)
            previous = v
            geometry = geometry_metrics(p, t, v, c, a, target, width, normal, log)
            f = solver.jacobians((v - solver.origin) / width)
            m = stroke_measures(f, direction, rotation=best_fit_rotation(centers, v[t].mean(1), evaluation))
            row = dict(portrait=name, arm=arm, frame=index * args.frame_step, accepted=bool(passes_geometry(geometry, gates)),
                       tracking_rmse=float(geometry["tracking_rmse"]), min_determinant=float(geometry["min_determinant"]))
            for subset, w in subsets.items():
                for key in MEASURES:
                    values = np.abs(m[key])
                    row[f"{subset}_{key}_median"] = weighted_quantile(values, w, .5)
                    row[f"{subset}_{key}_p95"] = weighted_quantile(values, w, .95)
            rows.append(row)
            if index == peak:
                peak_images[arm] = inverse_warp(source, p, v, t)[0]
        print(name, arm, "done", flush=True)
    with (out / "per_frame.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    keys = [k for k in rows[0] if k.endswith(("_median", "_p95")) or k in ("tracking_rmse",)]
    summary = {arm: dict(frames=sum(r["arm"] == arm for r in rows), failed_frames=sum(r["arm"] == arm and not r["accepted"] for r in rows),
                         min_determinant=min(r["min_determinant"] for r in rows if r["arm"] == arm),
                         **{k: float(np.mean([r[k] for r in rows if r["arm"] == arm])) for k in keys}) for arm in ARMS}
    meta = dict(portrait=name, spacing_scale=args.spacing_scale, frame_step=args.frame_step, vertices=len(p), triangles=len(t),
                moving_triangles=int(active.sum()), stroke_dabs=int(units["unit_labels"].max()),
                resolved_dabs=int(units["unit_stats"]["resolved"].sum()),
                resolved_area_fraction=units["unit_stats"]["resolved_area_fraction"],
                detail_scale=entry["detail_scale"], stroke_width_detail_px=entry["stroke_width"],
                interior_fraction_of_moving_triangles=float(interior[active].mean()),
                seam_fraction_of_moving_triangles=float(seam[active].mean()),
                evaluation_weight_share_interior=float(subsets["interior"].sum() / evaluation.sum()),
                evaluation_weight_share_seam=float(subsets["seam"].sum() / evaluation.sum()),
                gain=4, anisotropy=.8, arms=summary)
    (out / "summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    moving = p[t[active]].reshape(-1, 2)
    x0, y0 = np.maximum(np.floor(moving.min(0)).astype(int), 0)
    x1, y1 = np.ceil(moving.max(0)).astype(int)
    tiles = [source[y0:y1, x0:x1]] + [peak_images[arm][y0:y1, x0:x1] for arm in ARMS]
    Image.fromarray(cv2.resize(np.concatenate(tiles, 1), None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)).save(out / "peak_closeups.png")
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
