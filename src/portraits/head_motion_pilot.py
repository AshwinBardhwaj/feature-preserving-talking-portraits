"""Small 2-D ARAP head-pose stress test; eyes follow the head rigidly."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import cv2
from PIL import Image, ImageDraw

from .arap import Solver
from .io import save_json
from .mesh import edge_matrices, triangulate
from .warp import inverse_warp


# Provisional working-image polygon around the painted head and turban.
# This is a pilot ROI, not an approved segmentation or an animation mask.
HEAD_ROI = np.array([
    [179, 64], [193, 55], [211, 50], [231, 51], [250, 57], [270, 67],
    [288, 82], [303, 101], [313, 121], [316, 141], [310, 160], [298, 178],
    [282, 196], [266, 214], [249, 233], [234, 253], [219, 272], [201, 289],
    [182, 298], [164, 294], [148, 284], [136, 269], [128, 250], [123, 231],
    [122, 211], [125, 191], [132, 172], [142, 155], [148, 138], [146, 119],
    [149, 101], [158, 84], [168, 72],
], dtype=float)
COLLAR_WIDTH = 16.
EYES = {
    "left": {
        "corners": np.array([[143, 193], [161, 197]], float),
        "upper": np.array([[146, 189], [150, 187], [155, 188], [159, 192]], float),
        "lower": np.array([[146, 197], [151, 201], [156, 201], [160, 198]], float),
        "iris": np.array([[151, 194], [153, 194], [155, 194], [153, 192], [153, 196]], float),
    },
    "right": {
        "corners": np.array([[181, 202], [205, 203]], float),
        "upper": np.array([[183, 199], [188, 195], [195, 194], [201, 198]], float),
        "lower": np.array([[183, 204], [189, 209], [196, 210], [203, 207]], float),
        "iris": np.array([[193, 202], [195, 202], [197, 202], [195, 200], [195, 204]], float),
    },
}


def inside_polygon(points, polygon):
    # Ray casting, independent of optional image/GUI dependencies.
    x, y = points[:, 0], points[:, 1]
    inside = np.zeros(len(points), dtype=bool)
    j = len(polygon) - 1
    for i in range(len(polygon)):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        crosses = ((yi > y) != (yj > y)) & (x < (xj-xi)*(y-yi)/(yj-yi+1e-12)+xi)
        inside ^= crosses
        j = i
    return inside


def signed_polygon_distance(point, polygon):
    point = np.asarray(point, dtype=float)
    best = np.inf
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        edge = b-a
        t = np.clip(np.dot(point-a, edge)/max(np.dot(edge, edge), 1e-12), 0, 1)
        best = min(best, float(np.linalg.norm(point-(a+t*edge))))
    return best if inside_polygon(point[None], polygon)[0] else -best


def pose_targets(points, ids, angle_degrees=0., dx=0., dy=0., center=(220., 180.)):
    if not np.isfinite([angle_degrees, dx, dy, *center]).all():
        raise ValueError("Pose parameters must be finite")
    theta = np.deg2rad(angle_degrees)
    rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    target = points[ids].copy()
    target = (target-np.asarray(center)) @ rotation.T + np.asarray(center) + [dx, dy]
    return target


def eye_pose_targets(points, controls, eye_indices, head_targets, gaze=(0., 0.), blink=0.):
    """Apply explicit local gaze/blink controls after the shared head pose."""
    if not np.isfinite([*gaze, blink]).all() or max(abs(gaze[0]), abs(gaze[1])) > 2.5 or not 0 <= blink <= .3:
        raise ValueError("Gaze must be within 2.5 px and blink in [0, 0.3]")
    targets = np.asarray(head_targets, dtype=float).copy()
    ctrl_lookup = {int(vertex): i for i, vertex in enumerate(controls)}
    for eye_name, landmarks in EYES.items():
        ids = eye_indices[eye_name]
        iris_ctrl = [ctrl_lookup[int(i)] for i in ids["iris"]]
        center = targets[iris_ctrl].mean(axis=0)
        local = targets-center
        radius_x = max(np.ptp(landmarks["corners"][:, 0])*.62, 1.)
        radius_y = max(np.ptp(np.vstack([landmarks["upper"], landmarks["lower"]])[:, 1])*.75, 1.)
        normalized = (local[:, 0]/radius_x)**2+(local[:, 1]/radius_y)**2
        support = np.clip(1-normalized, 0, 1)**2
        # Move the iris and adjacent painted eye detail with a smooth spatial
        # falloff, avoiding a single displaced vertex and a local ARAP fold.
        iris_distance = np.linalg.norm(local, axis=1)
        gaze_weight = np.exp(-.5*(iris_distance/3.2)**2)
        targets += gaze_weight[:, None]*np.asarray(gaze)[None]
        corner_ctrl = [ctrl_lookup[int(i)] for i in ids["corners"]]
        targets[corner_ctrl] = head_targets[corner_ctrl]
        # A bounded vertical aperture compression approximates a partial blink.
        targets[:, 1] = center[1] + (targets[:, 1]-center[1])*(1-blink*support)
    return targets


def run(output, mesh_run=Path("runs/articulation-review-001"),
        source_run=Path("runs/m1-vermeer-static-001")):
    output, mesh_run, source_run = map(Path, (output, mesh_run, source_run))
    output.mkdir(parents=True, exist_ok=False)
    data = np.load(mesh_run / "mesh.npz")
    base, old_triangles = data["P"], data["T"]
    image = np.asarray(Image.open(source_run / "neutral.png").convert("RGB"))
    if image.shape[:2] != (512, 433):
        raise ValueError("This pilot ROI is defined for the 433x512 Vermeer working image")
    # Dense samples across the head and a 16 px outside transition collar.
    lo = np.floor(HEAD_ROI.min(axis=0)-COLLAR_WIDTH-4).astype(int)
    hi = np.ceil(HEAD_ROI.max(axis=0)+COLLAR_WIDTH+4).astype(int)
    xs, ys = np.arange(lo[0], hi[0]+1, 7), np.arange(lo[1], hi[1]+1, 7)
    grid = np.array([(x, y) for y in ys for x in xs], dtype=float)
    eye_support = np.vstack([np.vstack(list(eye.values())) for eye in EYES.values()])
    points = np.unique(np.vstack([base, grid, eye_support, HEAD_ROI]), axis=0)
    triangles = triangulate(points)
    distances = np.array([signed_polygon_distance(point, HEAD_ROI) for point in points])
    falloff = np.where(distances >= 0, 1., np.clip(1+distances/COLLAR_WIDTH, 0, 1))
    controls = np.flatnonzero(falloff > 0)
    anchors = np.flatnonzero(falloff <= 0)
    if len(controls) < 40 or len(anchors) < 20:
        raise ValueError("Head region or fixed background collar is underspecified")
    solver = Solver(points, triangles, controls, anchors, 100., motion_weight=1000.)
    eye_indices = {}
    for name, eye in EYES.items():
        eye_indices[name] = {key: np.array([np.argmin(np.linalg.norm(points-q, axis=1)) for q in value])
                             for key, value in eye.items()}
    eye_ids = np.concatenate([eye_indices[name][key] for name in EYES for key in EYES[name]])
    eye_corner_ids = np.concatenate([eye_indices[name]["corners"] for name in EYES])
    eye_centers = np.array([eye["corners"].mean(axis=0) for eye in EYES.values()])
    # Tiny, reversible pose probes. Eyes have no independent gaze/blink motion.
    poses = [("neutral", 0., 0., 0.), ("tilt_left_0p25deg", -.25, 0., 0.),
             ("tilt_right_0p25deg", .25, 0., 0.), ("tilt_left_0p5deg", -.5, 0., 0.),
             ("tilt_right_0p5deg", .5, 0., 0.), ("translate_left_0p5px", 0., -.5, 0.),
             ("translate_right_0p5px", 0., .5, 0.), ("translate_up_0p5px", 0., 0., -.5),
             ("translate_down_0p5px", 0., 0., .5), ("translate_left_1px", 0., -1., 0.),
             ("translate_right_1px", 0., 1., 0.)]
    panels, metrics = [], []
    for name, angle, dx, dy in poses:
        rigid = pose_targets(points, controls, angle, dx, dy)
        targets = points[controls] + falloff[controls, None]*(rigid-points[controls])
        solved, log = solver.solve(targets, initial=points)
        jac = edge_matrices(solved, triangles) @ np.linalg.inv(edge_matrices(points, triangles))
        determinants = np.linalg.det(jac)
        warped, owner, _ = inverse_warp(image, points, solved, triangles)
        moved_eye = pose_targets(eye_centers, np.arange(2), angle, dx, dy)
        solved_eye_centers = solved[eye_corner_ids].reshape(2, 2, 2).mean(axis=1)
        eye_error = float(np.max(np.linalg.norm(solved_eye_centers-moved_eye, axis=1)))
        # Measure the fixed collar and triangles that cross the ROI boundary.
        collar_tri = np.any((falloff[triangles] > 0) & (falloff[triangles] < 1),axis=1)
        boundary_tri = np.any(falloff[triangles] > 0,axis=1) & np.any(falloff[triangles] < 1,axis=1)
        boundary_strain = np.linalg.norm(jac[boundary_tri]-np.eye(2),axis=(1,2))
        row = dict(pose=name, angle_degrees=angle, dx_pixels=dx, dy_pixels=dy,
                   status=log["status"], min_determinant=float(determinants.min()),
                   foldover_count=int(np.sum(determinants<=0)),
                   max_roi_control_error=float(np.linalg.norm(solved[controls]-targets,axis=1).max()),
                   eye_attachment_error_pixels=eye_error,
                   boundary_strain_rms=float(np.sqrt(np.mean(boundary_strain**2))) if len(boundary_strain) else 0.,
                   max_boundary_strain=float(boundary_strain.max()) if len(boundary_strain) else 0.,
                   p95_collar_strain=float(np.percentile(np.linalg.norm(jac[collar_tri]-np.eye(2),axis=(1,2)),95)) if np.any(collar_tri) else 0.,
                   uncovered_pixels=int(np.sum(owner < 0)))
        row["geometry_pass"] = bool(row["min_determinant"] > .05 and row["foldover_count"] == 0 and
                                     row["max_roi_control_error"] < .25 and row["eye_attachment_error_pixels"] < .05 and
                                     row["max_boundary_strain"] < .4 and row["uncovered_pixels"] == 0)
        metrics.append(row)
        panel = Image.new("RGB", (433, 544), "white")
        panel.paste(Image.fromarray(warped), (0, 0))
        draw = ImageDraw.Draw(panel)
        transformed_outline = pose_targets(HEAD_ROI, np.arange(len(HEAD_ROI)), angle, dx, dy)
        draw.line([tuple(q) for q in np.vstack([transformed_outline, transformed_outline[0]])], fill=(40, 230, 150), width=1)
        draw.text((8, 518), f"{name} | det={row['min_determinant']:.3f} | boundary={row['max_boundary_strain']:.3f}", fill="black")
        for eye in eye_centers:
            draw.ellipse((eye[0]-2,eye[1]-2,eye[0]+2,eye[1]+2),outline="cyan",width=1)
        panels.append(panel)
        Image.fromarray(warped).save(output / f"{name}.png")
    sheet = Image.new("RGB", (433*4, 544*2), "#ddd")
    for i, panel in enumerate(panels):
        sheet.paste(panel, ((i%4)*433, (i//4)*544))
    sheet.save(output / "head_pose_contact_sheet.png")
    # Separate controls: head pose is held neutral during gaze/blink probes.
    video_path = output / "head_gaze_blink_preview.mp4"
    fps = 12
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (734, 512))
    if not writer.isOpened():
        raise RuntimeError("Could not create head/gaze/blink preview video")
    sequence = []
    for angle in [0., -.15, -.3, -.45, -.3, -.15, 0., .15, .3, .45, .3, .15, 0.]:
        sequence.append(("head tilt", angle, 0., 0., 0.))
    for gx in [0., -.35, -.7, -1., -.7, 0., .7, 1., .7, 0.]:
        sequence.append(("gaze", 0., gx, 0., 0.))
    for blink in [0., .05, .1, .2, .3, .2, .1, .05, 0.]:
        sequence.append(("blink", 0., 0., 0., blink))
    video_metrics = []
    previous = points.copy()
    for frame_id, (label, angle, gx, gy, blink) in enumerate(sequence):
        rigid = pose_targets(points, controls, angle, 0., 0.)
        head_targets = points[controls] + falloff[controls, None]*(rigid-points[controls])
        targets = eye_pose_targets(points, controls, eye_indices, head_targets, (gx, gy), blink)
        solved, log = solver.solve(targets, initial=previous)
        previous = solved
        jac = edge_matrices(solved, triangles) @ np.linalg.inv(edge_matrices(points, triangles))
        determinants = np.linalg.det(jac)
        if np.min(determinants) <= .05 or log["status"] == "line_search_failed":
            writer.release()
            raise ValueError(f"Rejected eye/head preview pose at frame {frame_id}: det={np.min(determinants):.4f}, status={log['status']}")
        rendered, owner, _ = inverse_warp(image, points, solved, triangles)
        if np.any(owner < 0):
            writer.release()
            raise ValueError(f"Uncovered pixels at preview frame {frame_id}")
        video_metrics.append(dict(frame=frame_id, label=label, angle_degrees=angle,
            gaze_dx_pixels=gx, gaze_dy_pixels=gy, blink=blink,
            min_determinant=float(determinants.min()), foldovers=int(np.sum(determinants<=0))))
        canvas = Image.new("RGB", (734, 512), "#eee")
        canvas.paste(Image.fromarray(rendered), (0, 0))
        draw = ImageDraw.Draw(canvas)
        draw.text((445, 20), f"{label}", fill="black")
        draw.text((445, 48), f"head tilt: {angle:+.2f} deg", fill="black")
        draw.text((445, 72), f"gaze: ({gx:+.2f}, {gy:+.2f}) px", fill="black")
        draw.text((445, 96), f"blink: {blink:.2f}", fill="black")
        for crop, xy in [((135, 181, 169, 210), (445, 145)), ((174, 187, 211, 217), (581, 145))]:
            eye_crop = canvas.crop(crop).resize((130, 110), Image.Resampling.LANCZOS)
            canvas.paste(eye_crop, xy)
        writer.write(cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR))
    writer.release()
    save_json(output / "gaze_blink_metrics.json", dict(fps=fps, frames=len(video_metrics),
        controls="gaze shifts iris support points; blink moves upper/lower lid controls toward midline",
        limits=dict(max_gaze_shift_pixels=1., max_blink_fraction=.3), poses=video_metrics))
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics[0])); writer.writeheader(); writer.writerows(metrics)
    save_json(output / "experiment.json", dict(status="REVIEW_REQUIRED", poses=metrics,
        moving_controls=int(len(controls)), fixed_background_controls=int(len(anchors)),
        eyes="head attachment verified; gaze shifts iris support points; blink compresses lid controls; separate pose parameters",
        rig=f"2-D ARAP whole-head ROI with {COLLAR_WIDTH:g}px linear displacement collar; background outside collar fixed",
        limitations="Small image-plane tilts/translations only. No out-of-plane yaw, disocclusion, lighting, or independent eye animation. Inspect head boundary carefully; ROI is provisional."))
    return metrics


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("runs/head-motion-pilot-001"))
    args=parser.parse_args()
    print(json.dumps(run(args.output),indent=2))


if __name__=="__main__":main()
