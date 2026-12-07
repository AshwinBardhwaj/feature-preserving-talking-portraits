"""Longer smooth ARAP head/eye motion plus a constrained shading ablation."""
import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .arap import Solver
from .head_motion_pilot import (COLLAR_WIDTH, EYES, HEAD_ROI, eye_pose_targets,
                                pose_targets, signed_polygon_distance)
from .hybrid_appearance import apply_residual
from .io import save_json
from .mesh import edge_matrices, triangulate
from .warp import inverse_warp


FACE_ROI = np.array([[143, 151], [162, 140], [184, 142], [205, 151], [221, 174],
                     [229, 201], [226, 230], [215, 258], [197, 282], [176, 291],
                     [155, 282], [138, 262], [126, 237], [124, 210], [130, 180]], float)
SEQUENCE_COLLAR_WIDTH = 40.


def build_rig(mesh_path, texture_image=None, brushstroke_gain=4., brushstroke_anisotropy=.97):
    base = np.load(mesh_path)["P"]
    lo = np.floor(HEAD_ROI.min(axis=0)-SEQUENCE_COLLAR_WIDTH-4).astype(int)
    hi = np.ceil(HEAD_ROI.max(axis=0)+SEQUENCE_COLLAR_WIDTH+4).astype(int)
    grid = np.array([(x, y) for y in np.arange(lo[1], hi[1]+1, 7)
                     for x in np.arange(lo[0], hi[0]+1, 7)], float)
    eye_points = np.vstack([np.vstack(list(eye.values())) for eye in EYES.values()])
    points = np.unique(np.vstack([base, grid, eye_points, HEAD_ROI]), axis=0)
    triangles = triangulate(points)
    distance = np.array([signed_polygon_distance(p, HEAD_ROI) for p in points])
    falloff = np.where(distance >= 0, 1., np.clip(1+distance/SEQUENCE_COLLAR_WIDTH, 0, 1))
    controls = np.flatnonzero(falloff > 0)
    anchors = np.flatnonzero(falloff <= 0)
    eye_indices = {name: {key: np.array([np.argmin(np.linalg.norm(points-q, axis=1)) for q in values])
                          for key, values in eye.items()} for name, eye in EYES.items()}
    eye_corners = np.concatenate([eye_indices[n]["corners"] for n in EYES])
    if texture_image is None:
        solver = Solver(points, triangles, controls, anchors, 100., motion_weight=10000.)
    else:
        from .brushstroke import triangle_stiffness
        weights, metric, _ = triangle_stiffness(
            texture_image, points, triangles, mode="anisotropic",
            gain=brushstroke_gain, anisotropy=brushstroke_anisotropy,
        )
        solver = Solver(points, triangles, controls, anchors, 100., motion_weight=10000.,
                        weights=weights, metrics=metric)
    return points, triangles, falloff, controls, anchors, eye_indices, eye_corners, solver


def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x*x*(3-2*x)


def trajectory(t, duration=6.):
    """Smooth -5 to +5 degree roll plus independent eye and translation cues."""
    angle = -5.*np.cos(np.pi*t/duration)
    dx = 1.5*np.sin(2*np.pi*t/duration)
    dy = .75*np.sin(2*np.pi*t/duration)
    gaze_x = 2.0*np.sin(2*np.pi*t/2.8)
    gaze_y = .65*np.sin(2*np.pi*t/3.6)
    blink = 0.
    for center in (2.0, 4.8):
        phase = abs(t-center)
        if phase < .28:
            blink = max(blink, .30*(1-smoothstep(phase/.28)))
    return angle, dx, dy, gaze_x, gaze_y, blink


def pose_conditioned_shading(image, angle_degrees):
    """Apply a low-frequency pseudo-normal shading residual from in-plane roll.

    The ellipsoid is a constrained 2-D cue for feasibility, not recovered 3-D
    geometry. Original image detail stays in the warped image.
    """
    h, w = image.shape[:2]
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    cx, cy, rx, ry = 177., 218., 55., 77.
    x, y = (xx-cx)/rx, (yy-cy)/ry
    inside = x*x+y*y < .96
    z = np.sqrt(np.maximum(1-x*x-y*y, .04))
    normals = np.stack([x*.75, y*.9, z], axis=-1)
    normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-8)
    light = np.array([-.45, -.35, .82]); light /= np.linalg.norm(light)
    theta = np.deg2rad(angle_degrees)
    rotate = np.array([[np.cos(theta), -np.sin(theta), 0],
                       [np.sin(theta), np.cos(theta), 0], [0, 0, 1]])
    changed = normals @ rotate.T
    residual = 20.*(changed @ light - normals @ light)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [np.round(FACE_ROI).astype(np.int32)], 255)
    mask = cv2.GaussianBlur(mask.astype(np.float32)/255, (0, 0), 8)
    mask *= inside.astype(np.float32)
    return (residual*mask).astype(np.float32)


def run(output, mesh_run=Path("runs/articulation-review-001"),
        source_run=Path("runs/m1-vermeer-static-001"), duration=6., fps=12):
    output, mesh_run, source_run = map(Path, (output, mesh_run, source_run))
    output.mkdir(parents=True, exist_ok=False)
    image = np.asarray(Image.open(source_run/"neutral.png").convert("RGB"))
    points, triangles, falloff, controls, anchors, eye_indices, eye_corners, solver = build_rig(mesh_run/"mesh.npz")
    count = int(round(duration*fps))
    if count < 2: raise ValueError("Sequence must include at least two frames")
    writer = cv2.VideoWriter(str(output/"head_eye_lighting_ablation.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (866,512))
    if not writer.isOpened(): raise RuntimeError("Could not create comparison video")
    previous = points.copy(); rows=[]; peak_frames=[]; started=time.perf_counter()
    cv2.setNumThreads(1)
    for i in range(count):
        t=i/fps
        angle,dx,dy,gx,gy,blink=trajectory(t,duration)
        rigid=pose_targets(points,controls,angle,dx,dy)
        head_targets=points[controls]+falloff[controls,None]*(rigid-points[controls])
        targets=eye_pose_targets(points,controls,eye_indices,head_targets,(gx,gy),blink)
        solved,log=solver.solve(targets,initial=previous);previous=solved
        jac=edge_matrices(solved,triangles)@np.linalg.inv(edge_matrices(points,triangles));det=np.linalg.det(jac)
        if np.min(det)<=.05 or log["status"]=="line_search_failed":
            writer.release();raise ValueError(f"Geometry failed at frame {i}: min determinant {np.min(det):.4f}")
        base,owner,_=inverse_warp(image,points,solved,triangles)
        if np.any(owner<0): writer.release();raise ValueError(f"Uncovered pixels at frame {i}")
        residual=pose_conditioned_shading(base,angle)
        lit=apply_residual(base,residual,strength=1.)
        boundary_tri=np.any(falloff[triangles]>0,axis=1)&np.any(falloff[triangles]<1,axis=1)
        strain=np.linalg.norm(jac[boundary_tri]-np.eye(2),axis=(1,2))
        eye_tri=np.any(np.isin(triangles,eye_corners),axis=1)
        eye_det=det[eye_tri]
        corner_target=pose_targets(points,eye_corners,angle,dx,dy)
        corner_error=float(np.max(np.linalg.norm(solved[eye_corners]-corner_target,axis=1)))
        velocity=float(np.max(np.linalg.norm(solved-previous,axis=1))) if i==0 else float(np.max(np.linalg.norm(solved-prev,axis=1)))
        prev=solved.copy()
        row=dict(frame=i,time_seconds=t,angle_degrees=angle,dx=dx,dy=dy,gaze_x=gx,gaze_y=gy,blink=blink,
            min_determinant=float(det.min()),foldovers=int(np.sum(det<=0)),
            max_boundary_strain=float(strain.max()) if len(strain) else 0.,
            p95_boundary_strain=float(np.percentile(strain,95)) if len(strain) else 0.,
            min_eye_triangle_determinant=float(eye_det.min()) if len(eye_det) else None,
            eye_head_attachment_error=float(corner_error),max_vertex_step_pixels=velocity,
            mean_abs_lighting_delta=float(np.abs(lit.astype(float)-base).mean()),
            max_lighting_delta=int(np.abs(lit.astype(int)-base.astype(int)).max()))
        row["geometry_pass"]=bool(row["min_determinant"]>.05 and row["foldovers"]==0 and row["max_boundary_strain"]<.4 and row["eye_head_attachment_error"]<.2)
        rows.append(row)
        canvas=np.concatenate([base,lit],axis=1)
        cv2.putText(canvas,f"mesh only | tilt {angle:+.2f} deg | gaze {gx:+.1f}px | blink {blink:.2f}",(8,22),cv2.FONT_HERSHEY_SIMPLEX,.43,(250,250,250),1,cv2.LINE_AA)
        cv2.putText(canvas,"pose-conditioned shading residual",(442,22),cv2.FONT_HERSHEY_SIMPLEX,.43,(250,250,250),1,cv2.LINE_AA)
        writer.write(cv2.cvtColor(canvas,cv2.COLOR_RGB2BGR))
        if i in (0,count//4,count//2,3*count//4,count-1):
            Image.fromarray(canvas).save(output/f"comparison_{i:04d}.png")
        if i%12==0: print(f"rendered {i+1}/{count}",flush=True)
    writer.release()
    with (output/"metrics.csv").open("w",newline="",encoding="utf-8") as f:
        writer_csv=csv.DictWriter(f,fieldnames=list(rows[0]));writer_csv.writeheader();writer_csv.writerows(rows)
    summary=dict(status="REVIEW_REQUIRED",frames=count,fps=fps,duration_seconds=duration,
        geometry_pass_frames=sum(r["geometry_pass"] for r in rows),foldovers=sum(r["foldovers"] for r in rows),
        max_boundary_strain=max(r["max_boundary_strain"] for r in rows),
        p95_boundary_strain=float(np.percentile([r["p95_boundary_strain"] for r in rows],95)),
        max_eye_head_attachment_error=max(r["eye_head_attachment_error"] for r in rows),
        max_vertex_step_pixels=max(r["max_vertex_step_pixels"] for r in rows),
        avg_shading_delta=float(np.mean([r["mean_abs_lighting_delta"] for r in rows])),
        total_wall_seconds=time.perf_counter()-started,
        lighting_model="pose-conditioned ellipsoid pseudo-normal proxy; constrained luminance residual; not learned or physically validated",
        motion="smooth analytic image-plane head tilt/translation plus independent gaze and partial blink controls",
        caveats="No out-of-plane pose, disocclusion, or measured 3-D normals. Visual review required for eye and silhouette artifacts.")
    save_json(output/"summary.json",summary)
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,default=Path("runs/head-motion-sequence-001"));p.add_argument("--duration",type=float,default=6.);p.add_argument("--fps",type=int,default=12);a=p.parse_args()
    print(json.dumps(run(a.output,duration=a.duration,fps=a.fps),indent=2))


if __name__=="__main__":main()
