"""Stroke distortion over time for a portraits.expressive_render run (speech-coupled motion).

The same measures, turban region and file formats as tools/analyze_long_run_drift.py, but the rig is read
from the run's own rig.npz (the expressive rig has extra points around the eyes), so the figure can be
drawn with tools/plot_long_run_drift.py. Writes drift_per_frame.csv and drift_report.json into the run.

  PYTHONPATH=src .venv-animation/Scripts/python tools/analyze_expressive_drift.py runs/m2-female-long-expressive-001
  PYTHONPATH=src .venv-animation/Scripts/python tools/plot_long_run_drift.py runs/m2-female-long-expressive-001
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from analyze_long_run_drift import IMAGE, MEASURES, TURBAN
from portraits.brushstroke import triangle_stiffness
from portraits.mesh import edge_matrices
from portraits.stroke_metrics import best_fit_rotation, rotation_degrees, stroke_measures, weighted_quantile

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--window-seconds", type=float, default=10.)
    args = parser.parse_args()
    summary = json.loads((args.run / "summary.json").read_text())
    brush = summary["brushstroke_aware_arap"]
    rig = np.load(args.run / "rig.npz")
    points, triangles, falloff = rig["points"], rig["triangles"], rig["falloff"]
    image = np.asarray(Image.open(IMAGE).convert("RGB"))
    _, _, meta = triangle_stiffness(image, points, triangles, mode="anisotropic", gain=brush["gain"], anisotropy=brush["anisotropy"])
    direction, score = meta["direction"], meta["score"]
    vertices = np.load(args.run / "vertices.npy", mmap_mode="r")
    rows = list(csv.DictReader((args.run / "metrics.csv").open()))
    if vertices.shape[1] != len(points) or len(rows) != len(vertices):
        raise ValueError("Run does not match its rig")
    times = np.array([float(r["time_seconds"]) for r in rows])
    inverse_rest = np.linalg.inv(edge_matrices(points, triangles))
    area = np.linalg.det(edge_matrices(points, triangles)) / 2
    centers = points[triangles].mean(1)
    in_turban = np.array([cv2.pointPolygonTest(TURBAN.astype(np.float32), tuple(map(float, q)), False) >= 0 for q in centers])
    weight = area * score * in_turban * np.all(falloff[triangles] >= 1, axis=1)
    keep = weight > 0
    series = {key: np.empty(len(vertices)) for key, _ in MEASURES}
    medians = {key: np.empty(len(vertices)) for key, _ in MEASURES}
    rigid = np.empty(len(vertices))
    for i in range(len(vertices)):
        v = np.asarray(vertices[i])
        jac = (edge_matrices(v, triangles) @ inverse_rest)[keep]
        rotation = best_fit_rotation(centers[keep], v[triangles].mean(1)[keep], weight[keep])
        rigid[i] = rotation_degrees(rotation)
        m = stroke_measures(jac, direction[keep], rotation=rotation)
        for key, _ in MEASURES:
            values = np.abs(m[key])
            series[key][i] = weighted_quantile(values, weight[keep], .95)
            medians[key][i] = weighted_quantile(values, weight[keep], .5)
    edges = np.arange(0, times[-1] + args.window_seconds, args.window_seconds)
    windows = []
    for a, b in zip(edges[:-1], edges[1:]):
        sel = (times >= a) & (times < b)
        if sel.sum() >= 10:
            windows.append(dict(start=float(a), end=float(min(b, times[-1])), frames=int(sel.sum()),
                                **{f"{key}_p95_mean": float(series[key][sel].mean()) for key, _ in MEASURES},
                                **{f"{key}_p95_max": float(series[key][sel].max()) for key, _ in MEASURES}))
    report = dict(
        run=str(args.run), frames=len(vertices), fps=summary["fps"], duration_seconds=summary["duration_seconds"],
        region="blue-turban polygon of the comparison triptych, textured triangles inside the moving head",
        triangles_scored=int(keep.sum()), correspondence="exact mesh vertices; no optical flow",
        rigid_rotation_range_degrees=[float(rigid.min()), float(rigid.max())],
        foldovers=int(sum(int(r["foldovers"]) for r in rows)), min_determinant=float(min(float(r["min_determinant"]) for r in rows)),
        max_boundary_strain=float(max(float(r["max_boundary_strain"]) for r in rows)),
        frames_failing_gates=int(sum(r["geometry_pass"] != "True" for r in rows)),
        overall={key: dict(p95_mean=float(series[key].mean()), p95_max=float(series[key].max()), median_mean=float(medians[key].mean())) for key, _ in MEASURES},
        windows=windows, linear_trend_per_minute={key: float(np.polyfit(times / 60, series[key], 1)[0]) for key, _ in MEASURES},
        interpretation="Geometric proxies from the mesh deformation. They show whether stroke distortion stays bounded over the clip; "
                       "they are not perceptual scores and say nothing about any diffusion model.")
    (args.run / "drift_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (args.run / "drift_per_frame.csv").open("w", newline="", encoding="utf-8") as file:
        out = csv.writer(file)
        out.writerow(["frame", "time_seconds", "rigid_rotation_deg", *[f"{k}_p95" for k, _ in MEASURES], *[f"{k}_median" for k, _ in MEASURES]])
        out.writerows([i, times[i], rigid[i], *[series[k][i] for k, _ in MEASURES], *[medians[k][i] for k, _ in MEASURES]] for i in range(len(vertices)))
    print(json.dumps({k: v for k, v in report.items() if k != "windows"}, indent=2))
