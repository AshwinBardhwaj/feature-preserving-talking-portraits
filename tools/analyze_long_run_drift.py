"""Stroke distortion over time for a long mesh render, from exact mesh correspondences.

Reads vertices.npy and metrics.csv from a speech_head_render run, rebuilds the
same rig, and scores every frame with the Phase 1 stroke measures (best-fit
rigid rotation of the region removed). Reports per-frame curves, 10-second
window means, a linear trend, and a strip of turban crops through time.

Each mesh frame is solved from the unchanged source painting plus that frame's
targets; no pixels are carried from one frame to the next. The curves therefore
test whether distortion stays bounded as the clip gets longer.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from portraits.brushstroke import triangle_stiffness
from portraits.head_motion_sequence import build_rig
from portraits.mesh import edge_matrices
from portraits.stroke_metrics import best_fit_rotation, rotation_degrees, stroke_measures, weighted_quantile

MESH = Path("runs/articulation-review-001/mesh.npz")
IMAGE = Path("runs/m1-vermeer-static-001/neutral.png")
CROP = (105, 75, 325, 295)  # mesh-frame crop shown in the comparison triptychs
# Blue-turban polygon of the triptych tools, mapped from the 512 px panel to mesh-frame pixels.
TURBAN = np.array([[150, 176], [174, 117], [235, 83], [310, 91], [380, 132], [433, 185], [438, 248],
                   [402, 296], [355, 314], [304, 286], [257, 245], [206, 218], [167, 201]], float)
TURBAN = TURBAN / 512 * (CROP[2] - CROP[0]) + np.array(CROP[:2])
MEASURES = (("tangential_stretch", "Stroke stretch, 95th pct  (|ratio − 1|)"),
            ("shear_deg", "Cross-axis shear, 95th pct  (degrees)"),
            ("angle_change_deg", "Stroke angle change, 95th pct  (degrees)"))
INK, MUTED, GRID, BLUE = "#191f26", "#5f666d", "#e3e2dd", "#3481b4"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--window-seconds", type=float, default=10.)
    args = parser.parse_args()
    summary = json.loads((args.run / "summary.json").read_text())
    brush = summary["brushstroke_aware_arap"]
    image = np.asarray(Image.open(IMAGE).convert("RGB"))
    points, triangles, falloff, controls, anchors, _, _, _ = build_rig(
        MESH, texture_image=image, brushstroke_gain=brush["gain"], brushstroke_anisotropy=brush["anisotropy"])
    _, _, meta = triangle_stiffness(image, points, triangles, mode="anisotropic",
                                    gain=brush["gain"], anisotropy=brush["anisotropy"])
    direction, score = meta["direction"], meta["score"]
    vertices = np.load(args.run / "vertices.npy", mmap_mode="r")
    rows = list(csv.DictReader((args.run / "metrics.csv").open()))
    if vertices.shape[1] != len(points) or len(rows) != len(vertices):
        raise ValueError("Run does not match the rebuilt rig")
    times = np.array([float(r["time_seconds"]) for r in rows])
    inverse_rest = np.linalg.inv(edge_matrices(points, triangles))
    area = np.linalg.det(edge_matrices(points, triangles)) / 2
    centers = points[triangles].mean(1)
    in_turban = np.array([cv2.pointPolygonTest(TURBAN.astype(np.float32), tuple(map(float, q)), False) >= 0 for q in centers])
    moving = np.all(falloff[triangles] >= 1, axis=1)
    weight = area * score * in_turban * moving
    if weight.sum() <= 0:
        raise ValueError("No textured turban triangles in the moving head")
    keep = weight > 0

    series = {key: np.empty(len(vertices)) for key, _ in MEASURES}
    medians = {key: np.empty(len(vertices)) for key, _ in MEASURES}
    rigid = np.empty(len(vertices))
    anchor_error = 0.
    for i in range(len(vertices)):
        v = np.asarray(vertices[i])
        anchor_error = max(anchor_error, float(np.abs(v[anchors] - points[anchors]).max()))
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
        if sel.sum() < 10:
            continue
        windows.append(dict(start=float(a), end=float(min(b, times[-1])), frames=int(sel.sum()),
                            **{f"{key}_p95_mean": float(series[key][sel].mean()) for key, _ in MEASURES},
                            **{f"{key}_p95_max": float(series[key][sel].max()) for key, _ in MEASURES}))
    trend = {key: float(np.polyfit(times / 60, series[key], 1)[0]) for key, _ in MEASURES}
    report = dict(
        run=str(args.run), frames=len(vertices), fps=summary["fps"], duration_seconds=summary["duration_seconds"],
        region="blue-turban polygon of the comparison triptych, textured triangles inside the moving head",
        triangles_scored=int(keep.sum()), correspondence="exact mesh vertices; no optical flow",
        rigid_rotation_range_degrees=[float(rigid.min()), float(rigid.max())],
        foldovers=int(sum(int(r["foldovers"]) for r in rows)),
        min_determinant=float(min(float(r["min_determinant"]) for r in rows)),
        max_boundary_strain=float(max(float(r["max_boundary_strain"]) for r in rows)),
        non_converged_frames=int(sum(r["motion_solver_status"] != rows[0]["motion_solver_status"] for r in rows)),
        first_frame_solver_status=rows[0]["motion_solver_status"],
        max_anchor_displacement_px=anchor_error,
        overall={key: dict(p95_mean=float(series[key].mean()), p95_max=float(series[key].max()),
                           median_mean=float(medians[key].mean())) for key, _ in MEASURES},
        windows=windows, linear_trend_per_minute=trend,
        interpretation="Geometric proxies from the mesh deformation. They show whether stroke distortion stays bounded "
                       "over the clip; they are not perceptual scores and say nothing yet about any diffusion model.")
    (args.run / "drift_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (args.run / "drift_per_frame.csv").open("w", newline="", encoding="utf-8") as file:
        out = csv.writer(file)
        out.writerow(["frame", "time_seconds", "rigid_rotation_deg",
                      *[f"{k}_p95" for k, _ in MEASURES], *[f"{k}_median" for k, _ in MEASURES]])
        out.writerows([i, times[i], rigid[i], *[series[k][i] for k, _ in MEASURES], *[medians[k][i] for k, _ in MEASURES]]
                      for i in range(len(vertices)))

    plt.rcParams.update({"font.family": "Arial", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    fig, axes = plt.subplots(4, 1, figsize=(11, 8.6), sharex=True, gridspec_kw=dict(hspace=.42))
    fig.suptitle(f"Stroke distortion stays bounded over {times[-1]:.0f} seconds of speech  (mesh ARAP, blue-turban patch)",
                 x=.06, ha="left", fontsize=14, fontweight="bold", color=INK)
    panels = [(series[k], label) for k, label in MEASURES] + [
        (np.array([float(r["min_determinant"]) for r in rows]), "Smallest triangle area ratio in the whole mesh  (0 = fold)")]
    for ax, (values, label) in zip(axes, panels):
        ax.plot(times, values, color=BLUE, lw=.9, alpha=.45)
        for w in windows:
            sel = (times >= w["start"]) & (times < w["start"] + args.window_seconds)
            ax.hlines(values[sel].mean(), w["start"], w["end"], color=INK, lw=2)
        ax.set_title(label, loc="left", fontsize=10.5, color=INK, pad=4)
        ax.set_ylim(0, max(values.max() * 1.18, 1e-6))
        ax.grid(axis="y", color=GRID, lw=.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0)
    axes[0].annotate("thin line: every frame", xy=(times[len(times) // 12], series[MEASURES[0][0]][len(times) // 12]),
                     xytext=(8, 14), textcoords="offset points", fontsize=9, color=MUTED)
    axes[0].annotate(f"dark bar: {args.window_seconds:.0f}-second mean", xy=(windows[1]["start"] + 2, windows[1][f"{MEASURES[0][0]}_p95_mean"]),
                     xytext=(0, -16), textcoords="offset points", fontsize=9, color=INK)
    axes[-1].set_xlabel("Time (seconds)")
    axes[-1].set_xlim(0, times[-1])
    fig.text(.06, .012, "Exact mesh correspondences; each region's best-fit rigid rotation removed. Geometric proxy, not a perceptual score.",
             fontsize=8.5, color=MUTED)
    fig.savefig(args.run / "drift_over_time.png", dpi=160, bbox_inches="tight", facecolor="white")

    capture = cv2.VideoCapture(str(args.run / "portrait_silent.mp4"))
    x0, y0, x1, y1 = CROP
    tiles = [cv2.resize(cv2.cvtColor(image, cv2.COLOR_RGB2BGR)[y0:y1, x0:x1], (330, 330), interpolation=cv2.INTER_CUBIC)]
    labels = ["source painting"]
    for second in np.linspace(5, times[-1] - 2, 5):
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(second * summary["fps"]))
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError("Could not read strip frame")
        tiles.append(cv2.resize(frame[y0:y1, x0:x1], (330, 330), interpolation=cv2.INTER_CUBIC))
        labels.append(f"{second:.0f} s")
    capture.release()
    strip = np.full((330 + 34, 330 * len(tiles) + 6 * (len(tiles) - 1), 3), 255, np.uint8)
    for i, (tile, label) in enumerate(zip(tiles, labels)):
        x = i * 336
        strip[34:, x:x + 330] = tile
        cv2.putText(strip, label, (x + 4, 23), cv2.FONT_HERSHEY_SIMPLEX, .62, (38, 31, 25), 1, cv2.LINE_AA)
    cv2.imwrite(str(args.run / "time_strip.png"), strip)
    print(json.dumps({k: report[k] for k in ("frames", "foldovers", "min_determinant", "max_boundary_strain",
                                              "max_anchor_displacement_px", "overall", "linear_trend_per_minute", "windows")}, indent=1))


if __name__ == "__main__":
    main()
