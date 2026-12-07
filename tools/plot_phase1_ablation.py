"""Per-painting change versus uniform ARAP for the Phase 1 stroke measures.

Style follows github.com/ChenLiu-1996/figures4papers (palette, black-edged
bars, in-place values, frameless legend, 300 dpi PNG + PDF).
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

OUT = Path("runs/brushstroke_review/phase1")
rows = {(r["portrait"], r["variant"]): r for r in csv.DictReader((OUT / "summary.csv").open())}
PAINTINGS = [("van_gogh", "Van Gogh"), ("rembrandt", "Rembrandt"), ("mona_lisa", "Mona Lisa"), ("young_woman", "Young\nWoman")]
MEASURES = [("tangential_stretch_p95", "Stroke stretch"), ("shear_deg_p95", "Cross-axis shear"),
            ("angle_change_deg_p95", "Stroke angle change")]
ARMS = [("auto", "Confidence-weighted isotropic", "#E9A6A1"), ("anisotropic", "Directional, brush-aware (ours)", "#0F4D92")]
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 24, "axes.spines.right": False,
                     "axes.spines.top": False, "axes.linewidth": 3, "legend.frameon": False, "svg.fonttype": "none"})
change = np.array([[[100 * (float(rows[(p, arm)][key]) / float(rows[(p, "uniform")][key]) - 1) for p, _ in PAINTINGS]
                    for arm, _, _ in ARMS] for key, _ in MEASURES])
low, high = change.min(), change.max()
fig, axes = plt.subplots(1, 3, figsize=(30, 8.6), sharey=True)
width = .36
for ax, (key, title), values in zip(axes, MEASURES, change):
    for i, (arm, _, color) in enumerate(ARMS):
        x = np.arange(len(PAINTINGS)) + (i - .5) * width
        ax.bar(x, values[i], width, color=color, edgecolor="black", linewidth=2.5, zorder=3)
        for xi, v in zip(x, values[i]):
            ax.text(xi, v + (.25 if v >= 0 else -.25), f"{v:+.1f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=20)
    ax.axhline(0, color="black", linewidth=3, zorder=5)
    ax.spines["bottom"].set_visible(False)
    ax.set_ylim(low - 1.6, high + 1.6)
    ax.set_xticks(np.arange(len(PAINTINGS)))
    ax.set_xticklabels([label for _, label in PAINTINGS])
    ax.tick_params(axis="x", length=0, pad=14)
    ax.set_title(title, fontsize=32, pad=22)
axes[0].set_ylabel("95th-percentile distortion\n% change vs. uniform ARAP", fontsize=28)
fig.legend(handles=[Patch(facecolor=color, edgecolor="black", linewidth=2.5, label=label) for _, label, color in ARMS],
           loc="lower center", ncol=2, fontsize=26, bbox_to_anchor=(.5, .0), columnspacing=3)
fig.tight_layout(pad=2, rect=(0, .09, 1, 1))
fig.savefig(OUT / "phase1_change_vs_uniform.png", dpi=300)
fig.savefig(OUT / "phase1_change_vs_uniform.pdf")
