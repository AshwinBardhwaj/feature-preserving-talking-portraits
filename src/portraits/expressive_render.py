"""Vermeer speech render with speech-coupled head, brow, blink, gaze and cheek motion.

The mouth is the approved phoneme-driven mesh motion (as in speech_head_render). What changes is the
rest of the face: every channel comes from portraits.speech_motion, a deterministic function of the
driving audio and its alignment, instead of fixed-period sinusoids. Local face motion is a set of small
displacement fields (FaceFields) added in the painting's rest coordinates; the head pose is then applied
on top, and the brush-aware ARAP solve and all geometry gates of speech_head_render are kept.
"""
import argparse
import csv
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf
from PIL import Image

from .arap import Solver
from .brushstroke import triangle_stiffness
from .composite import compressed_lip_contact, make_interior_patch, textured_interior
from .head_motion_pilot import EYES, HEAD_ROI, pose_targets, signed_polygon_distance
from .head_motion_sequence import SEQUENCE_COLLAR_WIDTH
from .io import digest, save_json
from .mesh import edge_matrices, triangulate
from .speech_head_render import interpolate_mesh_motion
from .speech_motion import follow_mouth, motion_controls, save_controls
from .warp import inverse_warp

# Largest excursions, reached only when a control curve is at 1. Lengths are in eye widths so the same
# numbers suit any portrait; on the Vermeer canvas one eye width is about 21 px.
AMPLITUDE = dict(head_roll_degrees=2.2, head_dx_eye_widths=.10, head_dy_eye_widths=.12, brow_eye_widths=.075,
                 gaze_eye_widths=.055, blink_closure=.72, cheek_eye_widths=.045)
GATES = dict(min_determinant=.05, max_boundary_strain=.4, max_eye_attachment_error=.2)


class FaceFields:
    """Per-vertex displacement fields for brow, eyelid, gaze and cheek motion, in rest coordinates.

    ``eyes`` maps an eye name to its landmarks: ``corners`` (2), ``upper`` and ``lower`` lid points and
    ``iris`` points. ``brows`` and ``cheeks`` map the same names to points on the brow line and to one
    cheek centre; when omitted they are placed from the eye geometry. Each field is zero at the eye
    corners, so the eyes stay attached to the head, and the iris moves as one piece under gaze.
    """

    def __init__(self, points, eyes, brows=None, cheeks=None):
        points = np.asarray(points, float)
        self.eye_width = float(np.mean([np.linalg.norm(e["corners"][1] - e["corners"][0]) for e in eyes.values()]))
        zero = np.zeros_like(points)
        self.brow, self.blink, self.gaze_x, self.gaze_y, self.cheek = zero.copy(), zero.copy(), zero.copy(), zero.copy(), zero.copy()
        self.frames = {}
        face_centre = np.mean([np.mean(e["corners"], axis=0) for e in eyes.values()], axis=0)
        for name, eye in eyes.items():
            corners = np.asarray(eye["corners"], float)
            width = float(np.linalg.norm(corners[1] - corners[0]))
            u = (corners[1] - corners[0]) / width
            n = np.array([-u[1], u[0]])
            n = n if n[1] > 0 else -n                       # n points down the face
            centre = np.mean(eye["iris"], axis=0)
            aperture = float(np.mean((np.asarray(eye["lower"]) - centre) @ n) - np.mean((np.asarray(eye["upper"]) - centre) @ n))
            x, y = (points - corners.mean(0)) @ u, (points - centre) @ n
            reach = .75 * aperture + .10 * width
            support = np.clip(1 - (x / (.5 * width)) ** 2 - (y / reach) ** 2, 0, 1) ** 1.5
            # Blink: the opening closes onto a line nearer the lower lid, so the upper lid does most of the travel.
            self.blink += -(support * (y - .30 * aperture))[:, None] * n
            # Gaze: the iris and pupil translate together; the shift fades out before the lids and corners.
            distance = np.linalg.norm(points - centre, axis=1)
            iris_radius = max(float(np.max(np.linalg.norm(np.asarray(eye["iris"]) - centre, axis=1))), .12 * width)
            flat = np.exp(-.5 * (np.maximum(distance - iris_radius, 0) / (.16 * width)) ** 2)
            inside = np.clip(1 - (x / (.5 * width)) ** 2 - (y / (.5 * aperture + .14 * width)) ** 2, 0, 1) ** .5
            weight = flat * np.minimum(1, 2.5 * inside)
            self.gaze_x += weight[:, None] * u
            self.gaze_y += weight[:, None] * n
            # Brow: skin above the eye lifts; the eye opening itself is left alone.
            line = np.asarray(brows[name], float) if brows else np.asarray(eye["upper"], float) - .52 * width * n
            nearest = np.min(np.linalg.norm(points[:, None] - line[None], axis=2), axis=1)
            guard = 1 - np.clip(1 - (x / (.62 * width)) ** 2 - (y / (.5 * aperture + .22 * width)) ** 2, 0, 1) ** .5
            self.brow += -(np.exp(-.5 * (nearest / (.42 * width)) ** 2) * guard)[:, None] * n
            # Cheek: a soft lift below the eye, slightly outward from the middle of the face.
            centre_cheek = np.asarray(cheeks[name], float) if cheeks else corners.mean(0) + 1.25 * width * n
            outward = np.sign((centre_cheek - face_centre) @ u) * u
            direction = -n + .35 * outward
            self.cheek += np.exp(-.5 * (np.linalg.norm(points - centre_cheek, axis=1) / (.6 * width)) ** 2)[:, None] * direction / np.linalg.norm(direction)
            self.frames[name] = dict(centre=centre, u=u, n=n, width=width, aperture=aperture, corners=corners)
        # The eye corners are where the eyes are attached to the head: no field may move them.
        for frame in self.frames.values():
            for corner in frame["corners"]:
                nearest = int(np.argmin(np.linalg.norm(points - corner, axis=1)))
                bump = np.exp(-.5 * (np.linalg.norm(points - corner, axis=1) / (.14 * frame["width"])) ** 2)[:, None]
                for field in (self.brow, self.blink, self.gaze_x, self.gaze_y, self.cheek):
                    field -= bump * field[nearest]

    def displacement(self, brow=0., blink=0., gaze=(0., 0.), cheek=0., amplitude=AMPLITUDE):
        """Displacement of every vertex for control values in 0..1 (gaze and cheek in -1..1)."""
        if not np.isfinite([brow, blink, *gaze, cheek]).all() or not (0 <= brow <= 1 and 0 <= blink <= 1 and max(map(abs, gaze)) <= 1 and abs(cheek) <= 1):
            raise ValueError("Face controls must be finite and within their unit ranges")
        w = self.eye_width
        return (brow * amplitude["brow_eye_widths"] * w * self.brow + blink * amplitude["blink_closure"] * self.blink
                + amplitude["gaze_eye_widths"] * w * (gaze[0] * self.gaze_x + gaze[1] * self.gaze_y)
                + cheek * amplitude["cheek_eye_widths"] * w * self.cheek)


def build_rig(mesh_path, image, brushstroke_gain=4., brushstroke_anisotropy=.97):
    """The head/eye rig of head_motion_sequence.build_rig with a finer grid around the eyes and brows."""
    base = np.load(mesh_path)["P"]
    lo = np.floor(HEAD_ROI.min(axis=0) - SEQUENCE_COLLAR_WIDTH - 4).astype(int)
    hi = np.ceil(HEAD_ROI.max(axis=0) + SEQUENCE_COLLAR_WIDTH + 4).astype(int)
    grid = [(x, y) for y in np.arange(lo[1], hi[1] + 1, 7) for x in np.arange(lo[0], hi[0] + 1, 7)]
    eye_points = np.vstack([np.vstack(list(eye.values())) for eye in EYES.values()])
    for eye in EYES.values():       # 3.5 px grid over each eye, its brow and the top of its cheek
        a, b = np.vstack(list(eye.values())).min(0), np.vstack(list(eye.values())).max(0)
        grid += [(x, y) for y in np.arange(a[1] - 21, b[1] + 14.1, 3.5) for x in np.arange(a[0] - 7, b[0] + 7.1, 3.5)]
    grid = np.array(grid, float)
    grid = grid[np.min(np.linalg.norm(grid[:, None] - eye_points[None], axis=2), axis=1) > 1.6]
    points = np.unique(np.vstack([base, grid, eye_points, HEAD_ROI]), axis=0)
    # Drop grid points that crowd a base-mesh vertex (they would make sliver triangles).
    keep = np.ones(len(points), bool)
    base_set = {tuple(p) for p in np.vstack([base, eye_points, HEAD_ROI])}
    for i, p in enumerate(points):
        if tuple(p) not in base_set and np.min(np.linalg.norm(np.vstack([base, HEAD_ROI]) - p, axis=1)) < 1.2:
            keep[i] = False
    points = points[keep]
    triangles = triangulate(points)
    distance = np.array([signed_polygon_distance(p, HEAD_ROI) for p in points])
    falloff = np.where(distance >= 0, 1., np.clip(1 + distance / SEQUENCE_COLLAR_WIDTH, 0, 1))
    controls, anchors = np.flatnonzero(falloff > 0), np.flatnonzero(falloff <= 0)
    eye_indices = {name: {key: np.array([np.argmin(np.linalg.norm(points - q, axis=1)) for q in values])
                          for key, values in eye.items()} for name, eye in EYES.items()}
    eye_corners = np.concatenate([eye_indices[n]["corners"] for n in EYES])
    weights, metric, _ = triangle_stiffness(image, points, triangles, mode="anisotropic", gain=brushstroke_gain, anisotropy=brushstroke_anisotropy)
    solver = Solver(points, triangles, controls, anchors, 100., motion_weight=10000., weights=weights, metrics=metric)
    return points, triangles, falloff, controls, anchors, eye_indices, eye_corners, solver


def geometry_row(points, triangles, solved, falloff, eye_corners, attached_corners, log):
    """The geometry gates of speech_head_render, for one frame."""
    jac = edge_matrices(solved, triangles) @ np.linalg.inv(edge_matrices(points, triangles))
    det = np.linalg.det(jac)
    collar = np.any(falloff[triangles] > 0, axis=1) & np.any(falloff[triangles] < 1, axis=1)
    strain = np.linalg.norm(jac[collar] - np.eye(2), axis=(1, 2))
    eye_triangles = np.any(np.isin(triangles, eye_corners), axis=1)
    row = dict(min_determinant=float(det.min()), foldovers=int(np.sum(det <= 0)),
               min_eye_triangle_determinant=float(det[eye_triangles].min()),
               max_boundary_strain=float(strain.max()) if len(strain) else 0.,
               eye_head_attachment_error=float(np.max(np.linalg.norm(solved[eye_corners] - attached_corners, axis=1))),
               motion_solver_status=log["status"])
    row["geometry_pass"] = bool(row["foldovers"] == 0 and row["min_determinant"] > GATES["min_determinant"]
                                and row["max_boundary_strain"] < GATES["max_boundary_strain"]
                                and row["eye_head_attachment_error"] < GATES["max_eye_attachment_error"]
                                and log["status"] != "line_search_failed")
    return row


def run(output, motion_run=Path("runs/m2-female-smooth-001"), mesh_run=Path("runs/articulation-review-001"),
        source_run=Path("runs/m1-vermeer-static-001"), audio=Path("data/audio/female_clip/corpus/clip02.wav"),
        fps=25, seed=7, amplitude=None, stills=None, ffmpeg=Path(".tools/ffmpeg-bin/ffmpeg.exe")):
    output, motion_run, mesh_run, source_run, audio = map(Path, (output, motion_run, mesh_run, source_run, audio))
    amplitude = dict(AMPLITUDE, **(amplitude or {}))
    output.mkdir(parents=True, exist_ok=stills is not None)
    meshfile = np.load(mesh_run / "mesh.npz")
    rest, old_controls = meshfile["P"], meshfile["control_ids"]
    timing = json.loads((motion_run / "timing.json").read_text(encoding="utf-8"))
    if digest(mesh_run / "mesh.npz") != timing["mesh_sha256"]:
        raise ValueError("Speech vertices do not belong to the selected source mesh")
    speech = np.load(motion_run / "vertices.npy", mmap_mode="r")
    source_targets = np.load(motion_run / "targets.npz")
    image = np.asarray(Image.open(source_run / "neutral.png").convert("RGB"))
    points, triangles, falloff, controls, anchors, eye_indices, eye_corners, solver = build_rig(mesh_run / "mesh.npz", image)
    fields = FaceFields(points, EYES)
    transfer = interpolate_mesh_motion(rest, meshfile["T"], speech, points)
    mouth_ids = np.array([np.argmin(np.linalg.norm(points - q, axis=1)) for q in rest[old_controls]])
    patch = make_interior_patch(image, rest[old_controls])
    duration = float(timing["duration_seconds"])
    samples, rate = sf.read(audio)
    if abs(len(samples) / rate - duration) > .01 or digest(audio) != timing["audio_sha256"]:
        raise ValueError("Audio must exactly match the speech alignment source")
    curves = motion_controls(samples, rate, fps, timing["phones"], timing["words"], duration=duration, seed=seed)
    times = curves["time_seconds"]
    frame_count = len(times)
    source_times = np.asarray(source_targets["timestamps"])
    interpolated = np.empty((frame_count, *speech.shape[1:]))
    for v in range(speech.shape[1]):
        for axis in range(2):
            interpolated[:, v, axis] = np.interp(times, source_times, speech[:, v, axis])
    names = [str(n) for n in source_targets["pose_names"]]
    pose_weights = np.stack([np.interp(times, source_times, source_targets["weights"][:, i]) for i in range(len(names))], axis=1)
    close_weights = pose_weights[:, names.index("closed")]
    # Cheeks and jaw follow the mouth: opening from the lip controls, widening from the wide-pose weight.
    lips = interpolated[:, old_controls]
    gap = np.linalg.norm(lips[:, 7:14] - lips[:, 0:7], axis=2).mean(1)
    opening = np.clip((gap - gap.min()) / max(np.ptp(gap), 1e-9), 0, 1)
    jaw, cheek = follow_mouth(opening, pose_weights[:, names.index("wide")], fps)
    curves["mouth_opening"], curves["jaw"], curves["cheek"] = opening, jaw, cheek
    eye_width = fields.eye_width
    angle = amplitude["head_roll_degrees"] * curves["head_roll"]
    dx = amplitude["head_dx_eye_widths"] * eye_width * curves["head_dx"]
    dy = amplitude["head_dy_eye_widths"] * eye_width * curves["head_dy"]

    def frame(i, previous):
        speech_points = transfer(interpolated[i])
        local = speech_points + fields.displacement(curves["brow"][i], curves["blink"][i], (curves["gaze_x"][i], curves["gaze_y"][i]),
                                                    float(np.clip(cheek[i], -1, 1)), amplitude)
        rigid = pose_targets(local, controls, angle[i], dx[i], dy[i])
        targets = local[controls] + falloff[controls, None] * (rigid - local[controls])
        solved, log = solver.solve(targets, initial=previous)
        warped, owner, _ = inverse_warp(image, points, solved, triangles)
        if np.any(owner < 0):
            raise ValueError(f"Uncovered pixels at frame {i}")
        rendered, alpha = textured_interior(warped, rest[old_controls], solved[mouth_ids], patch)
        rendered = np.round(warped.astype(float) + (rendered.astype(float) - warped) * (1 - close_weights[i])).astype(np.uint8)
        rendered, contact = compressed_lip_contact(rendered, solved[mouth_ids], float(close_weights[i]))
        row = dict(frame=i, time_seconds=float(times[i]), head_angle_degrees=float(angle[i]), head_dx_px=float(dx[i]), head_dy_px=float(dy[i]),
                   brow=float(curves["brow"][i]), blink=float(curves["blink"][i]), gaze_x=float(curves["gaze_x"][i]), gaze_y=float(curves["gaze_y"][i]),
                   cheek=float(cheek[i]), loudness=float(curves["loudness"][i]),
                   **geometry_row(points, triangles, solved, falloff, eye_corners, pose_targets(speech_points, eye_corners, angle[i], dx[i], dy[i]), log),
                   uncovered_pixels=int((owner < 0).sum()), mouth_alpha_area=float(alpha.sum()), contact_alpha_area=float(contact.sum()))
        return rendered, solved, row

    cv2.setNumThreads(1)
    if stills is not None:
        for i in stills:
            rendered, _, row = frame(i, points.copy())
            Image.fromarray(rendered).save(output / f"still_{i:04d}.png")
            print(row, flush=True)
        return None
    writer = cv2.VideoWriter(str(output / "portrait_silent.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (434, 512))
    if not writer.isOpened():
        raise RuntimeError("Video writer unavailable")
    (output / "frames").mkdir()
    previous, rows, saved = points.copy(), [], []
    for i in range(frame_count):
        rendered, previous, row = frame(i, previous)
        rows.append(row); saved.append(previous)
        Image.fromarray(rendered).save(output / "frames" / f"{i:04d}.png")
        canvas = np.zeros((512, 434, 3), np.uint8); canvas[:, :433] = rendered
        writer.write(cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
        if i % 25 == 0:
            print(f"rendered {i + 1}/{frame_count}", flush=True)
    writer.release()
    result = subprocess.run([str(Path(ffmpeg).resolve()), "-nostdin", "-y", "-i", str(output / "portrait_silent.mp4"), "-i", str(audio),
                             "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
                             "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(output / "vermeer_speech_expressive.mp4")],
                            capture_output=True, text=True)
    (output / "encode.log").write_text(result.stderr, encoding="utf-8")
    if result.returncode:
        raise RuntimeError("Audio mux failed: " + result.stderr[-1200:])
    np.save(output / "vertices.npy", np.asarray(saved))
    np.savez(output / "rig.npz", points=points, triangles=triangles, falloff=falloff)
    save_controls(output / "controls", curves)
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        table = csv.DictWriter(f, fieldnames=list(rows[0])); table.writeheader(); table.writerows(rows)
    peak = lambda key: max(abs(r[key]) for r in rows)
    summary = dict(
        status="REVIEW_REQUIRED", frames=frame_count, fps=fps, duration_seconds=duration, seed=seed,
        audio_sha256=digest(audio), input_speech_run=str(motion_run),
        geometry_pass_frames=sum(r["geometry_pass"] for r in rows), foldovers=sum(r["foldovers"] for r in rows),
        min_mesh_determinant=min(r["min_determinant"] for r in rows),
        min_eye_triangle_determinant=min(r["min_eye_triangle_determinant"] for r in rows),
        max_head_collar_strain=max(r["max_boundary_strain"] for r in rows),
        max_eye_head_attachment_error=max(r["eye_head_attachment_error"] for r in rows),
        solver_failures=sum(r["motion_solver_status"] == "line_search_failed" for r in rows), gates=GATES,
        head_pose_range_degrees=[min(r["head_angle_degrees"] for r in rows), max(r["head_angle_degrees"] for r in rows)],
        max_head_shift_px=[peak("head_dx_px"), peak("head_dy_px")],
        max_brow_raise_px=amplitude["brow_eye_widths"] * eye_width * peak("brow"),
        max_gaze_px=amplitude["gaze_eye_widths"] * eye_width * max(peak("gaze_x"), peak("gaze_y")),
        max_blink_closure=amplitude["blink_closure"] * peak("blink"), eye_width_px=eye_width, amplitude=amplitude,
        events=curves["events"],
        motion="Mouth: approved phoneme-driven mesh motion. Head, brows, blinks, gaze and cheeks: authored rules driven by the audio "
               "(loudness, pitch) and its alignment (pauses, stressed syllables), seeded; see portraits.speech_motion. Not measured from a speaker.",
        brushstroke_aware_arap=dict(mode="directional", gain=4., anisotropy=.97), lighting="disabled")
    save_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--motion-run", type=Path, default=Path("runs/m2-female-smooth-001"))
    parser.add_argument("--audio", type=Path, default=Path("data/audio/female_clip/corpus/clip02.wav"))
    parser.add_argument("--stills", type=int, nargs="*")
    args = parser.parse_args()
    summary = run(args.output, motion_run=args.motion_run, audio=args.audio, fps=args.fps, seed=args.seed, stills=args.stills)
    if summary:
        print(json.dumps({k: v for k, v in summary.items() if k != "events"}, indent=2))


if __name__ == "__main__":
    main()
