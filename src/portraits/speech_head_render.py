"""Render approved speech-driven mesh motion with ARAP head pose, no lighting pass."""
import argparse
import csv
import json
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf
from PIL import Image
from scipy.spatial import Delaunay

from .composite import make_interior_patch, textured_interior, compressed_lip_contact
from .head_motion_sequence import build_rig
from .head_motion_pilot import eye_pose_targets, pose_targets
from .io import digest, save_json
from .mesh import edge_matrices
from .validation import geometry_metrics, passes_geometry
from .warp import inverse_warp


def interpolate_mesh_motion(rest, triangles, vertices, query_points):
    """Transfer a saved speech deformation onto the denser head/eye rig."""
    triangulation = Delaunay(rest)
    simplex = triangulation.find_simplex(query_points)
    if np.any(simplex < 0):
        raise ValueError("Head rig query points fall outside the speech mesh")
    transform = triangulation.transform[simplex]
    bary = np.einsum("nij,nj->ni", transform[:, :2], query_points-transform[:, 2])
    weights = np.column_stack([bary, 1-bary.sum(axis=1)])
    vertex_ids = triangulation.simplices[simplex]
    def transfer(frame):
        displacement = frame-rest
        return query_points + np.einsum("ni,nij->nj", weights, displacement[vertex_ids])
    return transfer


def run(output, motion_run=Path("runs/m2-female-smooth-001"),
        mesh_run=Path("runs/articulation-review-001"),
        source_run=Path("runs/m1-vermeer-static-001"),
        audio=Path("data/audio/female_clip/corpus/clip02.wav"), fps=25,
        brushstroke_gain=4., brushstroke_anisotropy=.97,
        head_period_seconds=None, blink_period_seconds=None):
    output, motion_run, mesh_run, source_run, audio = map(Path, (output, motion_run, mesh_run, source_run, audio))
    output.mkdir(parents=True, exist_ok=False)
    meshfile = np.load(mesh_run/"mesh.npz")
    rest, old_triangles, old_controls = meshfile["P"], meshfile["T"], meshfile["control_ids"]
    timing = json.loads((motion_run/"timing.json").read_text(encoding="utf-8"))
    if digest(mesh_run/"mesh.npz") != timing["mesh_sha256"]:
        raise ValueError("Speech vertices do not belong to the selected source mesh")
    speech = np.load(motion_run/"vertices.npy", mmap_mode="r")
    source_targets = np.load(motion_run/"targets.npz")
    image = np.asarray(Image.open(source_run/"neutral.png").convert("RGB"))
    points, triangles, falloff, controls, anchors, eye_indices, eye_corners, solver = build_rig(
        mesh_run/"mesh.npz", texture_image=image, brushstroke_gain=brushstroke_gain,
        brushstroke_anisotropy=brushstroke_anisotropy)
    transfer = interpolate_mesh_motion(rest, old_triangles, speech, points)
    mouth_ids = np.array([np.argmin(np.linalg.norm(points-q, axis=1)) for q in rest[old_controls]])
    patch = make_interior_patch(image, rest[old_controls])
    duration = float(timing["duration_seconds"])
    info = sf.info(audio)
    if abs(info.duration-duration) > .01 or digest(audio) != timing["audio_sha256"]:
        raise ValueError("Audio must exactly match the speech alignment source")
    frame_count = int(np.ceil(duration*fps-1e-9))
    source_times = np.asarray(source_targets["timestamps"])
    times = (np.arange(frame_count)+.5)/fps
    if times[-1] > source_times[-1]+.02:
        raise ValueError("Speech mesh motion does not cover the requested video duration")
    interpolated = np.empty((frame_count, *speech.shape[1:]), dtype=np.float64)
    for v in range(speech.shape[1]):
        for axis in range(2):
            interpolated[:,v,axis] = np.interp(times, source_times, speech[:,v,axis])
    pose_lookup = {str(name):i for i,name in enumerate(source_targets["pose_names"])}
    closed_id = pose_lookup["closed"]
    close_weights = np.interp(times, source_times, source_targets["weights"][:,closed_id])
    writer = cv2.VideoWriter(str(output/"portrait_silent.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (434,512))
    if not writer.isOpened(): raise RuntimeError("Video writer unavailable")
    # Defaults keep the original one-cycle-per-clip pose. For long clips a
    # fixed period repeats the same bounded cue instead of slowing it down.
    head_period = duration if head_period_seconds is None else float(head_period_seconds)
    blink_centers = (2.,4.8) if blink_period_seconds is None else tuple(np.arange(2., duration, float(blink_period_seconds)))
    previous = points.copy(); rows=[]; saved_vertices=[]; started=time.perf_counter()
    # Use a mild, back-and-forth pose cue instead of a one-way full-range sweep.
    # The two harmonics keep the head moving through the clip while limiting
    # roll to roughly 2.6 degrees; gaze remains an independent control below.
    for i, (timestamp, speech_frame) in enumerate(zip(times, interpolated)):
        phase = 2*np.pi*timestamp/head_period
        angle = 2.4*np.sin(phase) + .4*np.sin(2*phase)
        dx = 1.5*np.sin(phase)
        dy = .75*np.sin(phase)
        gaze = (.45*np.sin(2*np.pi*timestamp/2.8), .18*np.sin(2*np.pi*timestamp/3.6))
        # Preserve the earlier partial blink amplitude, now spaced over the clip.
        blink = max([.30*(1-min(abs(timestamp-c)/.28,1))**2*(3-2*(1-min(abs(timestamp-c)/.28,1)))
                     for c in blink_centers] + [0.])
        speech_points = transfer(speech_frame)
        rigid = pose_targets(speech_points, controls, angle, dx, dy)
        head_targets = speech_points[controls]+falloff[controls,None]*(rigid-speech_points[controls])
        targets = eye_pose_targets(points, controls, eye_indices, head_targets, gaze, blink)
        solved, log = solver.solve(targets, initial=previous)
        previous=solved
        warped, owner, _ = inverse_warp(image, points, solved, triangles)
        if np.any(owner<0): raise ValueError(f"Uncovered pixels at frame {i}")
        rendered, alpha = textured_interior(warped, rest[old_controls], solved[mouth_ids], patch)
        rendered = np.round(warped.astype(float)+(rendered.astype(float)-warped)*(1-close_weights[i])).astype(np.uint8)
        rendered, contact = compressed_lip_contact(rendered, solved[mouth_ids], float(close_weights[i]))
        jac = edge_matrices(solved,triangles) @ np.linalg.inv(edge_matrices(points,triangles))
        det = np.linalg.det(jac)
        collar_tri=np.any(falloff[triangles]>0,axis=1)&np.any(falloff[triangles]<1,axis=1)
        collar_strain=np.linalg.norm(jac[collar_tri]-np.eye(2),axis=(1,2))
        eye_tri=np.any(np.isin(triangles,eye_corners),axis=1)
        row=dict(frame=i,time_seconds=float(timestamp),head_angle_degrees=float(angle),gaze_x=float(gaze[0]),gaze_y=float(gaze[1]),blink=float(blink),
            min_determinant=float(det.min()),foldovers=int(np.sum(det<=0)),
            min_eye_triangle_determinant=float(det[eye_tri].min()),
            max_boundary_strain=float(collar_strain.max()) if len(collar_strain) else 0.,
            eye_head_attachment_error=float(np.max(np.linalg.norm(solved[eye_corners]-pose_targets(speech_points,eye_corners,angle,dx,dy),axis=1))),
            motion_solver_status=log["status"],uncovered_pixels=int((owner<0).sum()),mouth_alpha_area=float(alpha.sum()),contact_alpha_area=float(contact.sum()))
        rows.append(row);saved_vertices.append(solved)
        canvas=np.zeros((512,434,3),dtype=np.uint8);canvas[:,:433]=rendered
        writer.write(cv2.cvtColor(canvas,cv2.COLOR_RGB2BGR))
        if i%25==0: print(f"rendered {i+1}/{frame_count}",flush=True)
    writer.release()
    ffmpeg=Path(".tools/aligner/Library/bin/ffmpeg.exe").resolve()
    if not ffmpeg.exists(): raise FileNotFoundError(ffmpeg)
    result=subprocess.run([str(ffmpeg),"-nostdin","-y","-i",str(output/"portrait_silent.mp4"),"-i",str(audio),
        "-map","0:v:0","-map","1:a:0","-c:v","libx264","-crf","18","-pix_fmt","yuv420p",
        "-c:a","aac","-b:a","192k","-movflags","+faststart",str(output/"vermeer_speech_head.mp4")],capture_output=True,text=True)
    (output/"encode.log").write_text(result.stderr,encoding="utf-8")
    if result.returncode: raise RuntimeError("Audio mux failed: "+result.stderr[-1200:])
    np.save(output/"vertices.npy",np.asarray(saved_vertices))
    with (output/"metrics.csv").open("w",newline="",encoding="utf-8") as f:
        writer_csv=csv.DictWriter(f,fieldnames=list(rows[0]));writer_csv.writeheader();writer_csv.writerows(rows)
    summary=dict(status="REVIEW_REQUIRED",frames=frame_count,fps=fps,duration_seconds=duration,
        audio_sha256=digest(audio),input_speech_run=str(motion_run),head_pose_range_degrees=[min(r["head_angle_degrees"] for r in rows),max(r["head_angle_degrees"] for r in rows)],
        max_eye_head_attachment_error=max(r["eye_head_attachment_error"] for r in rows),
        min_eye_triangle_determinant=min(r["min_eye_triangle_determinant"] for r in rows),
        min_mesh_determinant=min(r["min_determinant"] for r in rows),foldovers=sum(r["foldovers"] for r in rows),
        max_head_collar_strain=max(r["max_boundary_strain"] for r in rows),
        head_pose_pattern="smooth oscillation, approximately -2.6 to +2.6 degrees; no monotonic sweep",
        brushstroke_aware_arap=dict(mode="directional", gain=brushstroke_gain,
                                    anisotropy=brushstroke_anisotropy,
                                    direction_source="Vermeer source-image structure tensor"),
        head_period_seconds=head_period,blink_centers_seconds=[float(c) for c in blink_centers],
        max_eye_gaze_pixels=.45,blink_max=.30,lighting="disabled",
        interpretation="Mesh-only speech plus image-plane head pose; eye gaze is reduced to limit deformation."
    )
    save_json(output/"summary.json",summary)
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=Path("runs/m2-female-head-001"))
    p.add_argument("--fps",type=int,default=25)
    p.add_argument("--brushstroke-gain",type=float,default=4.)
    p.add_argument("--brushstroke-anisotropy",type=float,default=.97)
    p.add_argument("--motion-run",type=Path,default=Path("runs/m2-female-smooth-001"))
    p.add_argument("--audio",type=Path,default=Path("data/audio/female_clip/corpus/clip02.wav"))
    p.add_argument("--head-period-seconds",type=float)
    p.add_argument("--blink-period-seconds",type=float)
    a=p.parse_args()
    print(json.dumps(run(a.output,motion_run=a.motion_run,audio=a.audio,fps=a.fps,brushstroke_gain=a.brushstroke_gain,
                         brushstroke_anisotropy=a.brushstroke_anisotropy,head_period_seconds=a.head_period_seconds,
                         blink_period_seconds=a.blink_period_seconds),indent=2))


if __name__=="__main__":main()
