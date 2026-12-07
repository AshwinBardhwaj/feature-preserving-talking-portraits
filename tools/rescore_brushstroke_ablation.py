"""Phase 1: re-solve the 2026-11-18 brushstroke ablation and score it with
stroke stretch, cross-axis shear, and stroke angle change (rigid motion removed).

The solves use brushstroke_review.setup unchanged (same mesh, targets, anchors,
stiffness budget, gain 4, anisotropy 0.8, warm starts) without rendering. The
original along-stroke strain RMS is recomputed per frame and compared with the
saved metrics.csv to confirm the re-solve reproduces the earlier run.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from portraits.arap import Solver
from portraits.brushstroke_review import MODES, setup
from portraits.mesh import edge_matrices
from portraits.stroke_metrics import best_fit_rotation, rotation_degrees, stroke_measures, weighted_quantile
from portraits.validation import geometry_metrics, passes_geometry

OUT = Path("runs/brushstroke_review/phase1")
MEASURES = ("tangential_stretch", "shear_deg", "angle_change_deg")


def score(name: str) -> list[dict]:
    source, p, t, c, a, stationary, times, targets, width, normal, audio, provenance, mask, configs = setup(name)
    gates = json.loads(Path("runs/m1-vermeer-static-001/config.json").read_text())["gates"]
    area = np.linalg.det(edge_matrices(p, t)) / 2
    direction = configs["auto"][2]["direction"]
    centers = p[t].mean(1)
    poly = np.concatenate([p[c[:7]], p[c[7:14]][::-1]]).astype("float32")
    outside = np.array([cv2.pointPolygonTest(poly, tuple(map(float, q)), True) < -1 for q in centers])
    evaluation = area * (~stationary) * outside * configs["auto"][2]["score"]
    rows = []
    for mode in MODES:
        weights, metric, _ = configs[mode]
        solver = Solver(p, t, c, a, width, 100, weights=weights, metrics=metric)
        previous = p.copy()
        for index, target in enumerate(targets):
            v, log = solver.solve(target, initial=previous)
            previous = v
            geometry = geometry_metrics(p, t, v, c, a, target, width, normal, log)
            f = solver.jacobians((v - solver.origin) / width)
            r = best_fit_rotation(centers, v[t].mean(1), evaluation)
            m = stroke_measures(f, direction, rotation=r)
            along = np.linalg.norm(np.einsum("tij,tj->ti", f, direction), axis=1) - 1
            row = dict(portrait=name, variant=mode, frame=index, accepted=bool(passes_geometry(geometry, gates)),
                       rigid_rotation_deg=rotation_degrees(r),
                       legacy_stroke_strain_rmse=float(np.sqrt(np.average(along ** 2, weights=evaluation))),
                       tracking_rmse=float(geometry["tracking_rmse"]))
            for key in MEASURES:
                values = np.abs(m[key])
                row[f"{key}_median"] = weighted_quantile(values, evaluation, .5)
                row[f"{key}_p95"] = weighted_quantile(values, evaluation, .95)
            rows.append(row)
        print(name, mode, "done", flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("portrait")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = score(args.portrait)
    with (OUT / f"{args.portrait}_per_frame.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
