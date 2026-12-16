"""Single-purpose slide images for presentation/build_deck.js.

Each image shows one idea at slide size, drawn from the same project data as
tools/plot_methods_figure.py. Run from the project root:
  PYTHONPATH=src .venv-animation/Scripts/python presentation/make_assets.py <ffmpeg.exe>
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import soundfile as sf
from matplotlib import pyplot as plt
from matplotlib.collections import EllipseCollection, LineCollection
from matplotlib.patches import Rectangle
from PIL import Image

from portraits.align import generate_targets
from portraits.brushstroke import structure_field, triangle_stiffness

OUT = Path("presentation/assets")
ALIGN = Path("data/audio/female_clip/alignment-smooth-001")
POSES = Path("runs/articulation-review-001")
T0, T1 = .40, 1.95
INK, SOFT, BLUE, PINK, RED, GOLD = "#14181F", "#6B7280", "#0F4D92", "#E9A6A1", "#B64342", "#FFD700"
POSE_COLOR = {"closed": RED, "open": BLUE, "wide": "#3775BA", "rounded": "#42949E", "labiodental": "#9A4D8E",
              "rest": "#CFCECE", "consonant": "#8BCF8B"}
CROP = (165, 62, 325, 192)  # x0, y0, x1, y1 in painting pixels: the blue turban


def bare(width, height):
    """A figure whose single axis fills it, so the saved image is only the picture."""
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off()
    return fig, ax


def save(fig, name):
    fig.savefig(OUT / name, dpi=220)
    plt.close(fig)


def speech(timing, smooth, points, controls):
    phones, words = timing["phones"], timing["words"]
    audio, rate = sf.read("data/audio/female_clip/corpus/clip02.wav")
    t = np.arange(len(audio)) / rate
    keep = (t >= T0) & (t <= T1)

    # Waveform with the transcript above and the aligned phonemes below.
    fig, (wave, strip) = plt.subplots(2, 1, figsize=(12.33, 3.5), gridspec_kw=dict(height_ratios=[2.3, 1], hspace=.12, left=.004, right=.996, top=.99, bottom=.02))
    peak = np.abs(audio[keep]).max()
    wave.fill_between(t[keep], audio[keep], -audio[keep], color=INK, linewidth=0)
    for w in words:
        if w["label"] and w["end"] > T0 and w["start"] < T1:
            if min(w["end"], T1) - max(w["start"], T0) < .06:  # a word cut off by the window edge
                continue
            wave.text((max(w["start"], T0) + min(w["end"], T1)) / 2, peak * 1.25, w["label"], ha="center", va="bottom", fontsize=20, style="italic", color=INK)
            wave.axvline(w["start"], color=SOFT, linewidth=1, linestyle=(0, (4, 4)))
    wave.set_ylim(-peak * 1.05, peak * 1.95)
    for p in phones:
        if p["end"] <= T0 or p["start"] >= T1:
            continue
        a, b = max(p["start"], T0), min(p["end"], T1)
        strip.add_patch(Rectangle((a, 0), b - a, 1, facecolor=POSE_COLOR[p["pose"]], edgecolor="white", linewidth=2))
        if b - a > .03:
            strip.text((a + b) / 2, .5, p["label"].rstrip("012"), ha="center", va="center", fontsize=15, fontweight="bold",
                       color=INK if p["pose"] in ("rest", "consonant") else "white")
    strip.set_ylim(0, 1)
    for ax in (wave, strip):
        ax.set_xlim(T0, T1); ax.set_axis_off()
    save(fig, "speech_alignment.png")

    # Lip opening: one pose per phoneme against the blended targets.
    stepped, _ = generate_targets(phones, points[controls], timing["duration_seconds"], 60)
    aperture = lambda req: np.linalg.norm(req[:, 7:14] - req[:, 0:7], axis=2).mean(1)
    fig, ax = plt.subplots(figsize=(8.4, 4.5))
    ax.plot(stepped["timestamps"], aperture(stepped["requested"]), color=PINK, linewidth=3, drawstyle="steps-mid")
    ax.plot(smooth["timestamps"], aperture(smooth["requested"]), color=BLUE, linewidth=4.5)
    ax.set_xlim(T0, T1); ax.set_xlabel("Time (s)", fontsize=16, color=INK); ax.set_ylabel("Lip opening (px)", fontsize=16, color=INK)
    ax.tick_params(labelsize=14, colors=INK, width=1.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(1.5); ax.spines[side].set_color(INK)
    fig.tight_layout(pad=.3)
    save(fig, "lip_opening.png")


def painting(points, triangles, controls, anchors):
    source = np.asarray(Image.open("runs/m1-vermeer-static-001/neutral.png").convert("RGB"))
    x0, y0, x1, y1 = CROP
    extent = (x0, x1, y1, y0)
    height = 3.6
    crop_width = height * (x1 - x0) / (y1 - y0)

    fig, ax = bare(height * source.shape[1] / source.shape[0], height)
    ax.imshow(source)
    ax.add_collection(LineCollection(points[triangles][:, [0, 1, 2, 0]], colors="white", linewidths=.45, alpha=.55))
    ax.scatter(*points[anchors].T, s=9, color=GOLD, edgecolor="black", linewidth=.4, zorder=3)
    ax.scatter(*points[controls].T, s=11, color=RED, edgecolor="white", linewidth=.4, zorder=4)
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=GOLD, linewidth=2.5))
    ax.set_xlim(0, source.shape[1]); ax.set_ylim(source.shape[0], 0)
    save(fig, "mesh_on_painting.png")

    field = structure_field(source)
    fig, ax = bare(crop_width, height)
    ax.imshow(source[y0:y1, x0:x1], extent=extent, interpolation="bicubic")
    ys, xs = np.mgrid[y0 + 4:y1:7, x0 + 4:x1:7]
    d = field["direction"][ys, xs]; conf = field["confidence"][ys, xs]
    half = 3. * d * np.clip(conf / np.percentile(conf, 90), .25, 1)[..., None]
    centers = np.stack([xs, ys], -1).astype(float)
    segments = np.stack([centers - half, centers + half], -2).reshape(-1, 2, 2)
    ax.add_collection(LineCollection(segments, colors="white", linewidths=3.4, capstyle="round"))
    ax.add_collection(LineCollection(segments, colors=BLUE, linewidths=1.7, capstyle="round"))
    ax.set_xlim(x0, x1); ax.set_ylim(y1, y0)
    save(fig, "stroke_field.png")

    scalar, metric, _ = triangle_stiffness(source, points, triangles, "anisotropic", gain=4., anisotropy=.97)
    fig, ax = bare(crop_width, height)
    ax.imshow(source[y0:y1, x0:x1], extent=extent, interpolation="bicubic", alpha=.55)
    center = points[triangles].mean(1)
    inside = (center[:, 0] > x0) & (center[:, 0] < x1) & (center[:, 1] > y0) & (center[:, 1] < y1)
    corners = points[triangles[inside]]
    ax.add_collection(LineCollection(corners[:, [0, 1, 2, 0]], colors=INK, linewidths=.6, alpha=.5))
    values, vectors = np.linalg.eigh(metric[inside])
    major = vectors[:, :, 1]
    size = np.sqrt(np.abs(np.linalg.det(np.stack([corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]], 1))) / 2)
    ax.add_collection(EllipseCollection(.62 * size * values[:, 1], .62 * size * np.maximum(values[:, 0], .12), np.degrees(np.arctan2(major[:, 1], major[:, 0])),
                                        units="xy", offsets=center[inside], offset_transform=ax.transData, array=scalar[inside], cmap="Blues",
                                        edgecolor="black", linewidth=.8, clim=(1 - .35 * (scalar.max() - 1), scalar.max())))
    ax.set_xlim(x0, x1); ax.set_ylim(y1, y0)
    save(fig, "stiffness.png")


STYLE_TILES = ("van_gogh_1887", "renoir_samary", "rembrandt", "modigliani_hebuterne", "mona_lisa", "sharaku_oniji")
STYLE_CLIPS = ("van_gogh", "van_gogh_1887", "renoir_samary", "rembrandt", "mona_lisa", "young_woman")
DABS = Path("runs/stroke-dabs-001")              # tools/stroke_dab_study.py
STYLE_RUNS = Path("runs/expressive-styles-001")  # tools/render_expressive_portrait.py
COMPARISON = Path("runs/feature_preserving_review/triptych_hallo2")
WOOLF = Path("runs/woolf_1937/speaking-004/woolf_speaking.mp4")  # tools/render_woolf_expressive.py


def stroke_unit_tiles():
    """Van Gogh close-up: the full-resolution source, the earlier watershed units and the stroke dabs."""
    for name, target in (("source_full_resolution", "van_gogh_source.png"), ("old_watershed_units_working_canvas", "van_gogh_old_units.png"),
                         ("new_dabs_full_resolution", "van_gogh_stroke_dabs.png")):
        shutil.copy(DABS / "figures" / f"van_gogh_{name}.png", OUT / target)


def style_tiles():
    """Per painting: the working view with the close-up box drawn on it, and the close-up with resolved dabs outlined."""
    from PIL import ImageDraw
    for key in STYLE_TILES:
        record = json.loads((DABS / key / "stats.json").read_text(encoding="utf-8"))
        view = Image.open(DABS / key / "working.png").convert("RGB")
        ImageDraw.Draw(view).rectangle(record["closeup_working_px"], outline=(255, 215, 0), width=4)
        view.save(OUT / f"style_{key}_view.png")
        shutil.copy(DABS / key / "closeup_units.png", OUT / f"style_{key}_units.png")


def first_frame(video, name):
    import cv2
    cv2.imwrite(str(OUT / name), cv2.VideoCapture(str(video)).read()[1])


def style_montage(ffmpeg):
    """Six paintings speaking side by side, silent: each is driven by its own recording and holds its last frame."""
    inputs, chains = [], []
    for i, key in enumerate(STYLE_CLIPS):
        inputs += ["-i", str(STYLE_RUNS / key / f"{key}_speaking.mp4")]
        chains.append(f"[{i}:v]scale=448:560,tpad=stop_mode=clone:stop_duration=8[v{i}]")
    graph = ";".join(chains) + ";" + "".join(f"[v{i}]" for i in range(len(STYLE_CLIPS))) + f"hstack=inputs={len(STYLE_CLIPS)}[out]"
    subprocess.run([str(Path(ffmpeg).resolve()), "-y", "-loglevel", "error", *inputs, "-filter_complex", graph, "-map", "[out]", "-t", "6.5", "-an",
                    "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(OUT / "styles_montage.mp4")], check=True)
    first_frame(OUT / "styles_montage.mp4", "cover_styles_montage.png")


def speech_coupled(ffmpeg):
    """The renders with speech-coupled motion (portraits.speech_motion) and the control-curve figure."""
    short = Path("runs/m2-female-expressive-001")          # python -m portraits.expressive_render
    shutil.copy(short / "vermeer_speech_expressive.mp4", OUT / "short_head.mp4")
    first_frame(OUT / "short_head.mp4", "cover_short.png")
    shutil.copy(short / "review" / "controls.png", OUT / "motion_controls.png")   # tools/review_expressive.py
    Image.open(short / "review" / "eyes_blink_1.png").save(OUT / "eyes_blink.png")
    browning = Path("runs/browning_1889/expressive-001/browning_speaking.mp4")    # tools/render_expressive_portrait.py browning
    shutil.copy(browning, OUT / "browning_speaking.mp4")
    first_frame(browning, "cover_browning.png")
    renoir = STYLE_RUNS / "renoir_samary" / "renoir_samary_speaking.mp4"   # on its own slide, with its audio
    shutil.copy(renoir, OUT / "renoir_speaking.mp4")
    first_frame(renoir, "cover_renoir.png")
    shutil.copy(WOOLF, OUT / "woolf_speaking.mp4")
    first_frame(WOOLF, "cover_woolf.png")
    long = Path("runs/m2-female-long-expressive-001")
    if (long / "vermeer_speech_expressive.mp4").exists() and (long / "drift_over_time.png").exists():
        shutil.copy(long / "vermeer_speech_expressive.mp4", OUT / "long_head.mp4")
        first_frame(OUT / "long_head.mp4", "cover_long.png")
        shutil.copy(long / "drift_over_time.png", OUT / "drift_over_time.png")
    style_montage(ffmpeg)


def comparison_video(ffmpeg):
    """Keep only the four picture panels; the baked-in heading and table become native slide text."""
    crop = (0, 72, 2048, 584)
    # Hallo2 as the diffusion baseline (tools/render_three_model_brushstroke_triptych.py; see that folder's README.txt).
    shutil.copy(COMPARISON / "brushstroke_triptych_three_model.mp4", OUT / "three_model.mp4")
    shutil.copy(COMPARISON / "brushstroke_triptych_three_model_peak.png", OUT / "cover_three_model.png")
    Image.open(OUT / "cover_three_model.png").crop(crop).save(OUT / "cover_three_model_panels.png")
    subprocess.run([str(Path(ffmpeg).resolve()), "-y", "-loglevel", "error", "-i", str(OUT / "three_model.mp4"), "-vf", "crop=2048:512:0:72",
                    "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p", "-c:a", "copy", str(OUT / "three_model_panels.mp4")], check=True)


if __name__ == "__main__":
    plt.rcParams.update({"font.family": ["Calibri", "Arial", "DejaVu Sans"]})
    timing = json.loads((ALIGN / "timing.json").read_text())
    smooth = np.load(ALIGN / "targets.npz", allow_pickle=True)
    mesh = np.load(POSES / "mesh.npz")
    speech(timing, smooth, mesh["P"], mesh["control_ids"])
    painting(mesh["P"], mesh["T"], mesh["control_ids"], mesh["anchor_ids"])
    stroke_unit_tiles()
    for name in ("closed", "open", "wide", "rounded", "labiodental"):
        shutil.copy(POSES / f"{name}_new_crop.png", OUT / f"pose_{name}.png")
    comparison_video(sys.argv[1])
    style_tiles()
    speech_coupled(sys.argv[1])
