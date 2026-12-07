"""Methods overview figure: audio -> phonemes -> pose weights -> smooth mesh
targets -> brushstroke-aware ARAP -> rendered portrait.

Every panel is drawn from the project's own data for the Vermeer clip
(data/audio/female_clip, runs/articulation-review-001, runs/m2-female-head-004).
Style follows github.com/ChenLiu-1996/figures4papers (palette, spines, export).
"""
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import numpy as np
import soundfile as sf
from matplotlib import pyplot as plt
from matplotlib.collections import EllipseCollection, LineCollection
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.patches import FancyArrowPatch, Patch, Rectangle
from PIL import Image

from portraits.align import generate_targets
from portraits.brushstroke import stroke_units, structure_field, triangle_stiffness

OUT = Path("runs/figures")
ALIGN = Path("data/audio/female_clip/alignment-smooth-001")
POSES = Path("runs/articulation-review-001")
VIDEO = Path("runs/m2-female-head-004/vermeer_speech_head.mp4")
T0, T1 = .40, 1.95
P = {"blue_main": "#0F4D92", "blue_secondary": "#3775BA", "green_3": "#8BCF8B", "red_2": "#E9A6A1",
     "red_strong": "#B64342", "neutral": "#CFCECE", "teal": "#42949E", "violet": "#9A4D8E", "gold": "#FFD700",
     "ink": "#272727", "soft": "#767676"}
POSE_COLOR = {"closed": P["red_strong"], "open": P["blue_main"], "wide": P["blue_secondary"], "rounded": P["teal"],
              "labiodental": P["violet"], "rest": P["neutral"], "consonant": P["green_3"]}
POSE_LABEL = {"closed": "Closed  (B, M, P)", "open": "Open  (AA, AH, AY…)", "wide": "Wide  (EH, EY, IY…)",
              "rounded": "Rounded  (OW, UW, W…)", "labiodental": "Lip–teeth  (F, V)", "rest": "Rest  (silence)",
              "consonant": "Tongue consonant"}
CROP = (165, 62, 325, 192)  # x0, y0, x1, y1 in painting pixels: the blue turban


def step_title(ax, number, text, size=27):
    ax.set_title(f"{number}   {text}", fontsize=size, loc="left", pad=14, fontweight="bold", color=P["ink"])


def image_axis(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True); spine.set_linewidth(2)


def main():
    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 20, "axes.spines.right": False,
                         "axes.spines.top": False, "axes.linewidth": 2.5, "legend.frameon": False, "svg.fonttype": "none"})
    timing = json.loads((ALIGN / "timing.json").read_text())
    phones = timing["phones"]; words = timing["words"]
    smooth = np.load(ALIGN / "targets.npz", allow_pickle=True)
    names = [str(n) for n in smooth["pose_names"]]
    mesh = np.load(POSES / "mesh.npz")
    points, triangles, controls = mesh["P"], mesh["T"], mesh["control_ids"]
    stepped, _ = generate_targets(phones, points[controls], timing["duration_seconds"], 60)
    audio, rate = sf.read("data/audio/female_clip/corpus/clip02.wav")
    source = np.asarray(Image.open("runs/m1-vermeer-static-001/neutral.png").convert("RGB"))

    fig = plt.figure(figsize=(34, 21.5))
    outer = GridSpec(2, 1, figure=fig, height_ratios=[1.12, 1], hspace=.36, left=.045, right=.985, top=.962, bottom=.0)
    top = GridSpecFromSubplotSpec(4, 2, outer[0], width_ratios=[2.35, 1], height_ratios=[.8, .42, 1.15, 1.15], hspace=.62, wspace=.07)

    # 1. Audio
    ax = fig.add_subplot(top[0, 0]); axes_time = [ax]
    t = np.arange(len(audio)) / rate
    keep = (t >= T0) & (t <= T1)
    ax.fill_between(t[keep], audio[keep], -audio[keep], color=P["ink"], linewidth=0)
    ax.plot(t[keep], audio[keep], color=P["ink"], linewidth=.6)
    peak = np.abs(audio[keep]).max()
    for w in words:
        if w["label"] and w["end"] > T0 and w["start"] < T1:
            ax.text((max(w["start"], T0) + min(w["end"], T1)) / 2, peak * 1.18, w["label"], ha="center", va="bottom", fontsize=22, style="italic")
            ax.axvline(w["start"], color=P["soft"], linewidth=1.2, linestyle=(0, (4, 4)))
    ax.set_ylim(-peak * 1.05, peak * 1.75); ax.set_yticks([]); ax.spines["left"].set_visible(False)
    step_title(ax, "1", "Speech audio and transcript")

    # 2. Phonemes
    ax = fig.add_subplot(top[1, 0]); axes_time.append(ax)
    for p in phones:
        if p["end"] <= T0 or p["start"] >= T1:
            continue
        a, b = max(p["start"], T0), min(p["end"], T1)
        ax.add_patch(Rectangle((a, 0), b - a, 1, facecolor=POSE_COLOR[p["pose"]], edgecolor="black", linewidth=2))
        if b - a > .028:
            ax.text((a + b) / 2, .5, p["label"].rstrip("012") if p["label"] != "sil" else "sil", ha="center", va="center", fontsize=17,
                    color="black" if p["pose"] in ("rest", "consonant") else "white", fontweight="bold")
    ax.set_ylim(0, 1); ax.set_yticks([]); ax.spines["left"].set_visible(False)
    step_title(ax, "2", "Forced alignment: phoneme intervals (Montreal Forced Aligner), coloured by mouth-pose class")

    # 3. Pose weights
    ax = fig.add_subplot(top[2, 0]); axes_time.append(ax)
    ts = smooth["timestamps"]
    for j, name in enumerate(names):
        if smooth["weights"][(ts >= T0) & (ts <= T1), j].max() < .02:
            continue
        ax.fill_between(ts, smooth["weights"][:, j], color=POSE_COLOR[name], alpha=.22, linewidth=0)
        ax.plot(ts, smooth["weights"][:, j], color=POSE_COLOR[name], linewidth=3.5)
    for c in timing["closures"]:
        if T0 < c["midpoint"] < T1:
            ax.annotate("full lip closure held", (c["midpoint"], 1.0), (c["midpoint"] + .06, 1.22), fontsize=17, color=P["red_strong"],
                        va="center", arrowprops=dict(arrowstyle="-", color=P["red_strong"], linewidth=2))
    ax.set_ylim(0, 1.32); ax.set_yticks([0, .5, 1]); ax.set_ylabel("Pose weight")
    step_title(ax, "3", "Coarticulated pose weights: 45 ms Gaussian blend + smooth closure envelopes")

    # 4. Lip aperture
    ax = fig.add_subplot(top[3, 0]); axes_time.append(ax)
    def aperture(req):
        return np.linalg.norm(req[:, 7:14] - req[:, 0:7], axis=2).mean(1)
    ax.plot(stepped["timestamps"], aperture(stepped["requested"]), color=P["red_2"], linewidth=3.5, drawstyle="steps-mid", label="One pose per phoneme (stepped)")
    ax.plot(ts, aperture(smooth["requested"]), color=P["blue_main"], linewidth=4.5, label="Smoothed mesh targets (ours)")
    comparison = json.loads((ALIGN / "smoothing_comparison.json").read_text())
    ax.text(.995, .92, f"jerk RMS −{100 * comparison['jerk_rms_reduction_fraction']:.0f}%,  acceleration RMS −{100 * comparison['acceleration_rms_reduction_fraction']:.0f}%",
            transform=ax.transAxes, ha="right", va="top", fontsize=20, color=P["blue_main"], fontweight="bold")
    ax.set_ylabel("Lip opening (px)"); ax.set_xlabel("Time (s)")
    ax.legend(loc="upper left", fontsize=18, ncol=2, bbox_to_anchor=(0, 1.08), handlelength=1.6, columnspacing=1.5)
    low, high = ax.get_ylim(); ax.set_ylim(low, high + .28 * (high - low))
    step_title(ax, "4", "Mesh control targets: 32 lip controls, a weighted mix of authored poses")
    for a in axes_time:
        a.set_xlim(T0, T1)
        if a is not axes_time[-1]:
            a.set_xticklabels([])
            a.tick_params(axis="x", length=0)
            a.spines["bottom"].set_visible(a in axes_time[2:])

    # Pose library
    library = GridSpecFromSubplotSpec(3, 3, top[:, 1], hspace=.16, wspace=.06, height_ratios=[1, 1, .52])
    for k, name in enumerate(("closed", "open", "wide", "rounded", "labiodental")):
        ax = fig.add_subplot(library[k // 3, k % 3])
        ax.imshow(Image.open(POSES / f"{name}_new_crop.png").convert("RGB"))
        image_axis(ax)
        for spine in ax.spines.values():
            spine.set_edgecolor(POSE_COLOR[name]); spine.set_linewidth(7)
        ax.set_xlabel(POSE_LABEL[name].split("  ")[0], fontsize=21, labelpad=6, color=POSE_COLOR[name], fontweight="bold")
        if k == 0:
            ax.set_title("Authored mouth-pose library (mesh-warped painting)", fontsize=27, loc="left", pad=14, fontweight="bold", color=P["ink"])
    ax = fig.add_subplot(library[2, :]); ax.set_axis_off()
    ax.legend(handles=[Patch(facecolor=POSE_COLOR[n], edgecolor="black", linewidth=1.5, label=POSE_LABEL[n]) for n in names],
              loc="center", ncol=2, fontsize=18, columnspacing=1.5, handlelength=1.3)
    ax = fig.add_subplot(library[1, 2]); ax.set_axis_off()
    ax.text(.5, .5, "ARPAbet phonemes\nmap to 7 pose classes;\nweights blend the\nposes' control points", ha="center", va="center", fontsize=19, color=P["soft"])

    # Bottom row: painting -> stiffness -> solve
    bottom = GridSpecFromSubplotSpec(1, 5, outer[1], wspace=.07, width_ratios=[.86, 1, 1, 1, 1.02])
    x0, y0, x1, y1 = CROP
    field = structure_field(source)
    scalar, metric, meta = triangle_stiffness(source, points, triangles, "anisotropic", gain=4., anisotropy=.97)
    labels, border = stroke_units(source, field)
    extent = (x0, x1, y1, y0)

    ax = fig.add_subplot(bottom[0])
    ax.imshow(source)
    ax.add_collection(LineCollection(points[triangles][:, [0, 1, 2, 0]], colors="white", linewidths=.7, alpha=.75))
    ax.scatter(*points[mesh["anchor_ids"]].T, s=26, color=P["gold"], edgecolor="black", linewidth=.8, zorder=3, label="Pinned anchors")
    ax.scatter(*points[controls].T, s=30, color=P["red_strong"], edgecolor="white", linewidth=.8, zorder=4, label="Lip controls")
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=P["blue_main"], linewidth=4))
    ax.legend(loc="lower right", fontsize=17, frameon=True, facecolor="white", framealpha=.9, edgecolor="none", handletextpad=.2, borderpad=.4)
    image_axis(ax); step_title(ax, "5", "Triangle mesh on painting"); ax.set_anchor("N")

    ax = fig.add_subplot(bottom[1])
    ax.imshow(source[y0:y1, x0:x1], extent=extent, interpolation="bicubic")
    ys, xs = np.mgrid[y0 + 3:y1:5, x0 + 3:x1:5]
    d = field["direction"][ys, xs]; conf = field["confidence"][ys, xs]
    half = 2.1 * d * np.clip(conf / np.percentile(conf, 90), .25, 1)[..., None]
    centers = np.stack([xs, ys], -1).astype(float)
    segments = np.stack([centers - half, centers + half], -2).reshape(-1, 2, 2)
    ax.add_collection(LineCollection(segments, colors="white", linewidths=2.6, capstyle="round"))
    ax.add_collection(LineCollection(segments, colors=P["blue_main"], linewidths=1.3, capstyle="round"))
    ax.set_xlim(x0, x1); ax.set_ylim(y1, y0)
    image_axis(ax); step_title(ax, "6", "Stroke direction field"); ax.set_anchor("N")
    ax.set_xlabel("Structure tensor of the painting;\nline length = direction confidence", fontsize=19, labelpad=10, color=P["soft"])

    ax = fig.add_subplot(bottom[2])
    ax.imshow(source[y0:y1, x0:x1], extent=extent, interpolation="bicubic", alpha=.55)
    center = points[triangles].mean(1)
    inside = (center[:, 0] > x0) & (center[:, 0] < x1) & (center[:, 1] > y0) & (center[:, 1] < y1)
    ax.add_collection(LineCollection(points[triangles[inside]][:, [0, 1, 2, 0]], colors=P["ink"], linewidths=.8, alpha=.6))
    values, vectors = np.linalg.eigh(metric[inside])
    major = vectors[:, :, 1]
    size = np.sqrt(np.abs(np.linalg.det(np.stack([points[triangles[inside], :][:, 1] - points[triangles[inside], :][:, 0],
                                                  points[triangles[inside], :][:, 2] - points[triangles[inside], :][:, 0]], 1))) / 2)
    ellipses = EllipseCollection(.62 * size * values[:, 1], .62 * size * np.maximum(values[:, 0], .12), np.degrees(np.arctan2(major[:, 1], major[:, 0])),
                                 units="xy", offsets=center[inside], offset_transform=ax.transData, array=scalar[inside], cmap="Blues",
                                 edgecolor="black", linewidth=1.1, clim=(1 - .35 * (scalar.max() - 1), scalar.max()))
    ax.add_collection(ellipses)
    ax.set_xlim(x0, x1); ax.set_ylim(y1, y0)
    image_axis(ax); step_title(ax, "7", "Brush-aware stiffness"); ax.set_anchor("N")
    ax.set_xlabel("Per-triangle ARAP metric: stiff along the stroke\n(long axis), softer across; darker = stiffer", fontsize=19, labelpad=10, color=P["soft"])

    ax = fig.add_subplot(bottom[3])
    crop_labels = labels[y0:y1, x0:x1]
    confidence = field["confidence"]
    unit_conf = np.zeros(labels.max() + 1)
    for u in np.unique(crop_labels):
        unit_conf[u] = np.percentile(confidence[labels == u], 75)
    tint = plt.get_cmap("Blues")(np.clip(unit_conf[crop_labels] / np.percentile(unit_conf[np.unique(crop_labels)], 90), 0, 1) * .85)[..., :3]
    shown = .72 * source[y0:y1, x0:x1] / 255 + .28 * tint
    shown[border[y0:y1, x0:x1]] = np.array([255, 215, 0]) / 255
    ax.imshow(cv2.resize(shown, None, fx=6, fy=6, interpolation=cv2.INTER_CUBIC).clip(0, 1), extent=extent)
    image_axis(ax); step_title(ax, "8", "Stroke-unit variant"); ax.set_anchor("N")
    ax.set_xlabel("Watershed stroke units: interiors stiffened by\nunit confidence (lighter), seams (gold) left soft", fontsize=19, labelpad=10, color=P["soft"])

    result = GridSpecFromSubplotSpec(2, 3, bottom[4], height_ratios=[2.9, 1], hspace=.04, wspace=.05)
    capture = cv2.VideoCapture(str(VIDEO))
    frames = {}
    for index, tag in ((14, "M"), (20, "AH"), (34, "EY")):
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        frames[tag] = cv2.cvtColor(capture.read()[1], cv2.COLOR_BGR2RGB)
    capture.release()
    ax = fig.add_subplot(result[0, :])
    ax.imshow(frames["EY"][24:404, :]); image_axis(ax); ax.set_anchor("N")
    step_title(ax, "9", "ARAP solve and render")
    for k, (tag, frame) in enumerate(frames.items()):
        ax = fig.add_subplot(result[1, k])
        ax.imshow(frame[236:306, 118:232], interpolation="bicubic"); image_axis(ax); ax.set_anchor("N")
        ax.set_xlabel(f"/{tag}/", fontsize=21, labelpad=6, fontweight="bold",
                      color=POSE_COLOR[{"M": "closed", "AH": "open", "EY": "wide"}[tag]])

    # Flow arrows
    def arrow(a, b, text=None, rad=0., xy=None):
        fig.add_artist(FancyArrowPatch(a, b, transform=fig.transFigure, arrowstyle="-|>", mutation_scale=42, linewidth=4.5,
                                       color=P["blue_main"], connectionstyle=f"arc3,rad={rad}", zorder=20))
        if text:
            fig.text(*(xy or ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)), text, fontsize=20, color=P["blue_main"], fontweight="bold", ha="center", va="center",
                     bbox=dict(facecolor="white", edgecolor="none", pad=3), zorder=21)
    from matplotlib.patches import FancyBboxPatch
    fig.add_artist(FancyBboxPatch((.05, .437), .80, .040, transform=fig.transFigure, boxstyle="round,pad=.004,rounding_size=.008",
                                  facecolor="#EEF3FA", edgecolor=P["blue_main"], linewidth=3, zorder=18))
    fig.text(.058, .457, "Per-frame ARAP energy", fontsize=23, fontweight="bold", color=P["blue_main"], va="center", zorder=21)
    fig.text(.215, .457, r"$E(v)=\sum_{t}\ a_t\,w_t\ \mathrm{tr}\left[(J_t-R_t)\,M_t\,(J_t-R_t)^{T}\right]\ +\ \mu\sum_{c}\ \|v_c-y_c\|^2$",
             fontsize=27, color=P["ink"], va="center", zorder=21)
    fig.text(.565, .457, "$w_t$, $M_t$: stroke stiffness and direction (steps 6–8)      $y_c$: lip targets (step 4)",
             fontsize=19, color=P["soft"], va="center", zorder=21)
    arrow((.60, .506), (.60, .481), "smooth control targets  $y_c$", xy=(.685, .4945))
    arrow((.853, .457), (.905, .415), rad=-.35)
    fig.savefig(OUT / "methods_overview.png", dpi=200, bbox_inches="tight", pad_inches=.25)
    fig.savefig(OUT / "methods_overview.pdf", bbox_inches="tight", pad_inches=.25)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    main()
