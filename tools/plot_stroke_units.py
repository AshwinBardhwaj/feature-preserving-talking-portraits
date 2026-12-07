"""Stroke-unit ablation figures, in the figures4papers publication style.

Reads runs/stroke-units-001/<painting>/summary.json and peak_closeups.png.
Style conventions (palette, spines, black bar edges, legend panel, in-place
values, 300 dpi PNG + PDF) follow github.com/ChenLiu-1996/figures4papers,
scientific-figure-making/references.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import Patch
from PIL import Image

ROOT = Path("runs/stroke-units-001")
OUT = ROOT / "figures"
PAINTINGS = (("van_gogh", "Van Gogh"), ("rembrandt", "Rembrandt"), ("mona_lisa", "Mona Lisa"), ("young_woman", "Young\nWoman"))
PALETTE = {"blue_main": "#0F4D92", "blue_secondary": "#3775BA", "red_2": "#E9A6A1", "red_strong": "#B64342",
           "neutral": "#CFCECE", "green_3": "#8BCF8B"}
ARMS = (("auto", "Confidence-weighted isotropic", PALETTE["red_2"]),
        ("anisotropic", "Directional", PALETTE["blue_secondary"]),
        ("stroke_units", "Stroke units (directional + stiff interiors, soft seams)", PALETTE["blue_main"]))
SUBSETS = (("interior", "Stroke interiors"), ("seam", "Seams between strokes"), ("all", "All evaluated paint"))
MEASURES = (("tangential_stretch_p95", "Stroke stretch\n% change vs. uniform"),
            ("shear_deg_p95", "Cross-axis shear\n% change vs. uniform"))


def style(size, width):
    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": size,
                         "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": width,
                         "legend.frameon": False, "svg.fonttype": "none"})


def save(fig, name, **kwargs):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=300, **kwargs)
    fig.savefig(OUT / f"{name}.pdf", **kwargs)
    plt.close(fig)


def bars(data):
    style(24, 3)
    fig, axes = plt.subplots(2, 3, figsize=(30, 13.5), sharey="row")
    width = .26
    for r, (measure, ylabel) in enumerate(MEASURES):
        change = {s: np.array([[100 * (data[p]["arms"][a][f"{s}_{measure}"] / data[p]["arms"]["uniform"][f"{s}_{measure}"] - 1)
                                for p, _ in PAINTINGS] for a, _, _ in ARMS]) for s, _ in SUBSETS}
        low = min(c.min() for c in change.values()); high = max(c.max() for c in change.values())
        pad = .14 * (high - low)
        for c, (subset, title) in enumerate(SUBSETS):
            ax = axes[r, c]
            for i, (arm, _, color) in enumerate(ARMS):
                x = np.arange(len(PAINTINGS)) + (i - 1) * width
                ax.bar(x, change[subset][i], width, color=color, edgecolor="black", linewidth=2, zorder=3)
                for xi, v in zip(x, change[subset][i]):
                    ax.text(xi, v + (.02 if v >= 0 else -.02) * (high - low), f"{v:+.0f}", ha="center",
                            va="bottom" if v >= 0 else "top", fontsize=17, zorder=4)
            ax.axhline(0, color="black", linewidth=3, zorder=5)
            ax.spines["bottom"].set_visible(False)
            ax.set_ylim(low - pad, high + pad)
            ax.set_xticks(np.arange(len(PAINTINGS)))
            ax.set_xticklabels([label for _, label in PAINTINGS] if r == 1 else [])
            ax.tick_params(axis="x", length=0, pad=14)
            if r == 0:
                ax.set_title(title, fontsize=32, pad=22)
            if c == 0:
                ax.set_ylabel(ylabel, fontsize=28)
    fig.legend(handles=[Patch(facecolor=color, edgecolor="black", linewidth=2, label=label) for _, label, color in ARMS],
               loc="lower center", ncol=3, fontsize=26, bbox_to_anchor=(.5, .005), columnspacing=2.5)
    fig.tight_layout(pad=2, rect=(0, .07, 1, 1))
    save(fig, "stroke_units_change_vs_uniform")


def closeups(name, label, data):
    style(22, 2)
    strip = np.asarray(Image.open(ROOT / name / "peak_closeups.png").convert("RGB"))
    tiles = np.split(strip, 6, axis=1)
    titles = ("Source painting", f"Stroke units ({data[name]['stroke_units']})", "Uniform ARAP",
              "Confidence-weighted", "Directional", "Stroke units")
    h, w = tiles[0].shape[:2]
    fig, axes = plt.subplots(1, 6, figsize=(30, 30 / 6 * h / w + 1.1))
    for ax, tile, title in zip(axes, tiles, titles):
        ax.imshow(tile)
        ax.set_title(title, fontsize=24, pad=12, color=PALETTE["blue_main"] if title == "Stroke units" else "black",
                     fontweight="bold" if title == "Stroke units" else "normal")
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(True)
    fig.tight_layout(pad=1)
    save(fig, f"stroke_units_closeups_{name}", bbox_inches="tight", pad_inches=.15)


if __name__ == "__main__":
    data = {p: json.loads((ROOT / p / "summary.json").read_text()) for p, _ in PAINTINGS}
    bars(data)
    for p, label in PAINTINGS:
        closeups(p, label, data)
