"""Render the 1889 Browning cylinder with this project's phone-to-viseme mesh."""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf
from scipy.ndimage import gaussian_filter1d
from PIL import Image, ImageDraw, ImageFont

from portraits.align import generate_targets, read_textgrid, speech_poses, validate_intervals
from portraits.arap import Solver
from portraits.brushstroke import triangle_stiffness
from portraits.composite import compressed_lip_contact, make_interior_patch, textured_interior
from portraits.dental import fit_dental_model, render_dental_interior
from portraits.gallery import build_rig, map_controls
from portraits.io import digest, save_json
from portraits.validation import geometry_metrics, passes_geometry, validate_mask
from portraits.warp import inverse_warp


ROOT = Path("runs/browning_1889")
CONFIG_PATH = Path("configs/browning_1889.json")


def load_phones(alignment: Path, duration: float) -> tuple[list[dict], list[dict]]:
    specs = [(alignment / "poem.TextGrid", 0.0, 15.0),
             (alignment / "apology.TextGrid", 15.0, 19.0)]
    all_phones: list[dict] = []
    all_words: list[dict] = []
    for grid, offset, segment_duration in specs:
        tiers = read_textgrid(grid)
        phones = next((v for k, v in tiers.items() if k.endswith("phones")), None)
        words = next((v for k, v in tiers.items() if k.endswith("words")), None)
        if phones is None or words is None:
            raise ValueError(f"Missing word/phone tiers in {grid}")
        for interval in validate_intervals(phones, segment_duration, fill_gaps=True):
            label = interval["label"]
            # MFA's unknown-word token is not a verified viseme; render it as rest.
            if label in {"spn", "<unk>", "<eps>"}:
                label = "sil"
            all_phones.append({"start": interval["start"] + offset,
                               "end": interval["end"] + offset, "label": label})
        for interval in validate_intervals(words, segment_duration, fill_gaps=True):
            all_words.append({"start": interval["start"] + offset,
                              "end": interval["end"] + offset,
                              "label": "" if interval["label"] in {"<unk>", "<eps>"} else interval["label"]})
    all_phones.append({"start": 34.0, "end": duration, "label": "sil"})
    all_phones = validate_intervals(sorted(all_phones, key=lambda x: (x["start"], x["end"])), duration, fill_gaps=True)
    all_words = sorted(all_words, key=lambda x: (x["start"], x["end"]))
    return all_phones, all_words


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--alignment", type=Path, default=ROOT / "alignment")
    parser.add_argument("--output", type=Path, default=ROOT / "speaking-001")
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    image = np.asarray(Image.open(ROOT / "painting_crop.png").convert("RGB"))
    landmarks = np.load(ROOT / "landmarks_detected.npy")
    controls = map_controls(landmarks)
    mouth = config["mouth_annotation"]
    controls[:7] = mouth["inner_upper"]
    controls[7:14] = mouth["inner_lower"]
    controls[18:25] = mouth["outer_upper"]
    controls[25:32] = mouth["outer_lower"]
    p, t, c, anchors, stationary, _ = build_rig(image, landmarks, controls=controls)
    duration = sf.info(ROOT / "browning_restored.wav").duration
    phones, words = load_phones(args.alignment, duration)
    generated, _ = generate_targets(phones, p[c[:32]], duration, fps=30, preserve_closures=False)
    raw_weights = generated["weights"].copy()
    raw_mouth_targets = generated["requested"].copy()
    # Noise-robust phone timing can still contain 10-30 ms intervals. Smooth
    # viseme weights (not RGB frames) over 67 ms to remove one-frame pose flips.
    pose_weights = gaussian_filter1d(raw_weights, sigma=2.0, axis=0, mode="nearest")
    pose_weights = np.maximum(pose_weights, 0.)
    pose_weights /= np.maximum(pose_weights.sum(axis=1, keepdims=True), 1e-12)
    pose_table, _, _ = speech_poses(p[c[:32]])
    pose_names = generated["pose_names"].tolist()
    # Keep B/P/M articulations legible without the old one-frame hard snap:
    # use a short closed plateau with cosine ramps on both sides.
    closure_envelope = np.zeros(len(timestamps := generated["timestamps"]), dtype=float)
    closed_index = pose_names.index("closed")
    for phone in phones:
        if phone["label"] not in {"B", "P", "M"}:
            continue
        hold = max(phone["end"] - phone["start"], 0.04)
        ramp = 0.045
        distance = np.abs(timestamps - (phone["start"] + phone["end"]) / 2)
        outside_hold = distance - hold / 2
        pulse = np.where(outside_hold <= 0, 0.8,
                         np.where(outside_hold < ramp,
                                  0.4 * (1 + np.cos(np.pi * np.maximum(outside_hold, 0) / ramp)), 0.))
        closure_envelope = np.maximum(closure_envelope, pulse)
    closed_weight = np.maximum(pose_weights[:, closed_index], closure_envelope)
    other_weights = pose_weights.copy()
    other_weights[:, closed_index] = 0.
    other_sum = other_weights.sum(axis=1, keepdims=True)
    pose_weights = other_weights * ((1. - closed_weight) / np.maximum(other_sum[:, 0], 1e-12))[:, None]
    pose_weights[:, closed_index] = closed_weight
    mouth_targets = np.einsum("fp,pcd->fcd", pose_weights,
                              np.array([pose_table[name] for name in pose_names]))
    generated["weights"] = pose_weights
    generated["requested"] = mouth_targets
    jaw_motion = np.mean(mouth_targets[:, 15:17] - p[c[:32]][None, 15:17], axis=1)
    edge_profile = np.array([0.3, 0.8, 1.0, 1.0, 0.8, 0.3])
    edge_targets = p[c[32:]][None] + jaw_motion[:, None] * edge_profile[None, :, None]
    requested = np.concatenate([mouth_targets, edge_targets], axis=1)
    timestamps = generated["timestamps"]
    phone_ids = generated["phone_ids"]
    phone_names = pose_names
    phone_weights = generated["weights"]
    def target_motion_stats(targets: np.ndarray) -> dict[str, float]:
        track = targets[:, :32].reshape(len(targets), -1)
        velocity = np.linalg.norm(np.diff(track, axis=0), axis=1)
        acceleration = np.linalg.norm(np.diff(track, n=2, axis=0), axis=1)
        return {"max_frame_displacement_px": float(velocity.max()),
                "p95_frame_acceleration_px": float(np.percentile(acceleration, 95)),
                "max_frame_acceleration_px": float(acceleration.max())}
    motion_before = target_motion_stats(raw_mouth_targets)
    motion_after = target_motion_stats(mouth_targets)
    if len(requested) != int(np.ceil(duration * 30 - 1e-9)):
        raise RuntimeError("Target sequence does not cover the restored audio duration")

    stiffness, metric, field = triangle_stiffness(image, p, t, mode="anisotropic")
    area = np.linalg.det(__import__("portraits.mesh", fromlist=["edge_matrices"]).edge_matrices(p, t)) / 2
    active = ~stationary
    stiffness /= np.average(stiffness[active], weights=area[active])
    control_points = p[c[:32]]
    tangent = control_points[6] - control_points[0]
    length = float(np.linalg.norm(tangent))
    tangent /= length
    normal = np.array([-tangent[1], tangent[0]])
    solver = Solver(p, t, c, anchors, length, 100, weights=stiffness, metrics=metric)
    patch = make_interior_patch(image, p[c])
    dental = fit_dental_model(image, p[c], envelope=requested)

    gates = json.loads(Path("runs/m1-vermeer-static-001/config.json").read_text())["gates"]
    cv2.setNumThreads(1)
    silent = out / "portrait_silent.mp4"
    diagnostic_silent = out / "diagnostic_silent.mp4"
    portrait_writer = cv2.VideoWriter(str(silent), cv2.VideoWriter_fourcc(*"mp4v"), 30, (448, 560))
    diagnostic_writer = cv2.VideoWriter(str(diagnostic_silent), cv2.VideoWriter_fourcc(*"mp4v"), 30, (1000, 600))
    if not portrait_writer.isOpened() or not diagnostic_writer.isOpened():
        raise RuntimeError("Could not open video writers")

    previous = p.copy()
    rows: list[dict] = []
    vertices: list[np.ndarray] = []
    preview_peak = None
    peak_index = int(np.argmax(np.max(phone_weights[:, phone_names.index("open"):phone_names.index("open") + 1], axis=1)))
    # Browning's speech ends around 34 s; the remaining source audio is crowd
    # noise/applause. Solve the final rest pose once, then hold it for the tail.
    # This preserves the full cylinder duration without spending ARAP passes
    # solving the identical stationary face hundreds of times.
    solve_count = int(np.searchsorted(timestamps, 34.0, side="right"))
    start_all = time.perf_counter()
    try:
        for frame_index, target in enumerate(requested[:solve_count]):
            started = time.perf_counter()
            v, log = solver.solve(target, initial=previous)
            previous = v
            warped, owner, _ = inverse_warp(image, p, v, t)
            gap = float(np.mean((target[9:12] - target[2:5]) @ normal) / length)
            closure = float(np.clip(1 - gap / 0.06, 0, 1))
            rendered, alpha = textured_interior(warped, p[c], v[c], patch)
            rendered = np.round(warped.astype(float) + (rendered.astype(float) - warped) * (1 - closure)).astype(np.uint8)
            rendered, contact = compressed_lip_contact(rendered, v[c], closure)
            rendered, tooth_alpha, _ = render_dental_interior(rendered, v[c], dental, closure)
            rendered, _ = compressed_lip_contact(rendered, v[c], closure)

            row = geometry_metrics(p, t, v, c, anchors, target, length, normal, log)
            row.update(validate_mask(np.maximum(alpha * (1 - closure), tooth_alpha), v[c]))
            jacobians = solver.jacobians((v - solver.origin) / length)
            stroke_direction = field["direction"]
            across_direction = np.stack([-stroke_direction[:, 1], stroke_direction[:, 0]], axis=1)
            along_strain = np.linalg.norm(np.einsum("tij,tj->ti", jacobians, stroke_direction), axis=1) - 1
            across_strain = np.linalg.norm(np.einsum("tij,tj->ti", jacobians, across_direction), axis=1) - 1
            score = np.clip(field["score"], 0, 1)
            measurement_weights = area * active * score
            if measurement_weights.sum() > 0:
                row["stroke_strain_rmse"] = float(np.sqrt(np.average(along_strain ** 2, weights=measurement_weights)))
                row["cross_stroke_strain_rmse"] = float(np.sqrt(np.average(across_strain ** 2, weights=measurement_weights)))
            row.update(contact_mask_pass=validate_mask(contact, v[c])["mask_pass"],
                       frame=frame_index, time_seconds=float(timestamps[frame_index]),
                       phone=phones[int(phone_ids[frame_index])]["label"],
                       pose=phone_names[int(np.argmax(phone_weights[frame_index]))],
                       closure_weight=closure, render_seconds=time.perf_counter() - started,
                       uncovered_pixels=int(np.sum(owner < 0)))
            row["accepted"] = (passes_geometry(row, gates) and row["mask_pass"] and
                               row["contact_mask_pass"] and row["uncovered_pixels"] == 0)
            rows.append(row)
            vertices.append(v.astype(np.float32))

            portrait_writer.write(cv2.cvtColor(rendered, cv2.COLOR_RGB2BGR))
            canvas = Image.new("RGB", (1000, 600), (246, 245, 240))
            canvas.paste(Image.fromarray(rendered), (0, 28))
            mouth_crop = Image.fromarray(rendered).crop((294, 300, 397, 361)).resize((515, 305), Image.Resampling.NEAREST)
            canvas.paste(mouth_crop, (475, 84))
            draw = ImageDraw.Draw(canvas)
            draw.text((10, 7), f"Robert Browning - 1889 cylinder - {timestamps[frame_index]:.2f}s", fill=(20, 24, 29))
            draw.text((475, 48), "Mouth crop (5x nearest-neighbor)", fill=(20, 24, 29))
            word = next((w["label"] for w in words if w["start"] <= timestamps[frame_index] < w["end"]), "")
            draw.text((475, 415), f"Pose: {phone_names[int(np.argmax(phone_weights[frame_index]))]}   Word: {word or '--'}", fill=(20, 24, 29))
            draw.text((475, 446), "ARAP geometry/mask: " + ("PASS" if row["accepted"] else "CHECK"), fill=(20, 24, 29))
            draw.text((475, 478), "Phone timing is machine-aligned and needs human review.", fill=(20, 24, 29))
            draw.text((475, 510), "Cyan strokes are shown in the separate Van Gogh triptych.", fill=(20, 24, 29))
            diagnostic_writer.write(cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR))
            if frame_index == peak_index:
                preview_peak = canvas.copy()
            if frame_index % 150 == 0:
                print(f"rendered {frame_index}/{len(requested)} frames", flush=True)
        for frame_index in range(solve_count, len(requested)):
            # The final solved pose is the static rest pose. Keep the complete
            # 50.26 s source audio and update diagnostic time labels cheaply.
            portrait_writer.write(cv2.cvtColor(rendered, cv2.COLOR_RGB2BGR))
            canvas = Image.new("RGB", (1000, 600), (246, 245, 240))
            canvas.paste(Image.fromarray(rendered), (0, 28))
            mouth_crop = Image.fromarray(rendered).crop((294, 300, 397, 361)).resize((515, 305), Image.Resampling.NEAREST)
            canvas.paste(mouth_crop, (475, 84))
            draw = ImageDraw.Draw(canvas)
            draw.text((10, 7), f"Robert Browning - 1889 cylinder - {timestamps[frame_index]:.2f}s", fill=(20, 24, 29))
            draw.text((475, 48), "Mouth crop (5x nearest-neighbor)", fill=(20, 24, 29))
            phone = phones[int(phone_ids[frame_index])]["label"] or "silence"
            pose = phone_names[int(np.argmax(phone_weights[frame_index]))]
            word = next((w["label"] for w in words if w["start"] <= timestamps[frame_index] < w["end"]), "")
            draw.text((475, 415), f"Pose: {pose}   Word: {word or '--'}", fill=(20, 24, 29))
            draw.text((475, 446), "ARAP geometry/mask: PASS (held rest pose)", fill=(20, 24, 29))
            draw.text((475, 478), "Phone timing is machine-aligned and needs human review.", fill=(20, 24, 29))
            draw.text((475, 510), "Crowd/applause tail; Browning held at rest.", fill=(20, 24, 29))
            diagnostic_writer.write(cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR))
            row = rows[-1].copy()
            row.update(frame=frame_index, time_seconds=float(timestamps[frame_index]),
                       phone=phone, pose="rest", render_seconds=0.0)
            rows.append(row)
            vertices.append(previous.astype(np.float32))
        print(f"solved {solve_count} moving/rest frames; held static pose for {len(requested) - solve_count} crowd-tail frames", flush=True)
    finally:
        portrait_writer.release()
        diagnostic_writer.release()

    np.save(out / "vertices.npy", np.stack(vertices))
    with (out / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if preview_peak is not None:
        preview_peak.save(out / "diagnostic_peak.png")
        preview_peak.crop((0, 28, 448, 588)).save(out / "speaking_peak.png")

    ffmpeg = Path(".tools/aligner/Library/bin/ffmpeg.exe").resolve()
    ffprobe = ffmpeg.with_name("ffprobe.exe")
    outputs = []
    for source, name in [(silent, "browning_speaking.mp4"),
                         (diagnostic_silent, "browning_diagnostic.mp4")]:
        destination = out / name
        result = subprocess.run([str(ffmpeg), "-v", "error", "-nostdin", "-y", "-i", str(source),
                                 "-i", str((ROOT / "browning_restored.wav").resolve()),
                                 "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-crf", "19",
                                 "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
                                 "-movflags", "+faststart", str(destination)], capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(result.stderr)
        outputs.append(destination)

    summary = {
        "portrait": "Robert Browning by Rudolf Lehmann, 1884 oil on canvas (NPG 839)",
        "duration_seconds": duration,
        "fps": 30,
        "frames": len(rows),
        "source_image_sha256": digest(ROOT / "painting.jpg"),
        "cropped_image_sha256": digest(ROOT / "painting_crop.png"),
        "original_audio_sha256": digest(ROOT / "browning_original.mp3"),
        "restored_audio_sha256": digest(ROOT / "browning_restored.wav"),
        "mfa_transcript": "Public Domain Review listening transcript; the uncertain word was rendered as 'sensation produced'. Segment times: 0-15s poem, 15-34s apology, 34s-end silence/rest for Browning.",
        "phoneme_mapping": "MFA English US ARPA phones aligned on denoised audio and mapped to project-authored visemes; 67 ms Gaussian smoothing, then B/P/M closures receive an 80% closed-pose envelope with a 40 ms minimum plateau and 45 ms cosine ramps. One-frame forced closures disabled; no voice generation.",
        "target_motion_before_smoothing": motion_before,
        "target_motion_after_smoothing": motion_after,
        "deformation": "Image-derived anisotropic ARAP, one static source texture, fixed exterior collar, procedural 3D dental scene fitted once to mouth controls.",
        "failed_frames": [r["frame"] for r in rows if not r["accepted"]],
        "mean_along_stroke_strain_rmse": float(np.mean([r["stroke_strain_rmse"] for r in rows])),
        "p95_render_seconds": float(np.percentile([r["render_seconds"] for r in rows], 95)),
        "human_review": "Transcript, speaker segmentation, alignment, and visual mouth fit remain provisional, especially under the moustache. Review the paired audio and diagnostic before treating sync as validated.",
        "audio_processing": config["audio"]["restoration"],
        "audio_source": config["audio"]["source"],
        "painting_source": config["painting"]["record"],
    }
    save_json(out / "summary.json", summary)
    (out / "README.txt").write_text(
        "Open browning_diagnostic.mp4 first: it shows the 50-second portrait and a magnified mouth crop. "
        "browning_speaking.mp4 is the full painting crop with the denoised archival audio. "
        "Original cylinder audio and the denoised WAV are in the parent runs/browning_1889 folder.\n\n"
        "This is an experimental animation. Word/speaker segmentation comes from a published listening transcript and two forced-alignment segments; unknown and crowd intervals are held at rest. The original recording is preserved separately. "
        "The painting record confirms this is an 1884 oil painting, not a photograph.\n\n"
        "See summary.json, metrics.csv, and the project report for limitations and source credits.\n",
        encoding="utf-8",
    )
    print(json.dumps({"outputs": [str(p) for p in outputs], "frames": len(rows),
                      "failed_frames": len(summary["failed_frames"]),
                      "wall_seconds": time.perf_counter() - start_all,
                      "summary": str(out / "summary.json")}, indent=2))


if __name__ == "__main__":
    main()
