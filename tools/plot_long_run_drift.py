"""Publication-style plot of stroke distortion over a long mesh render.

Reads drift_per_frame.csv, drift_report.json and metrics.csv written by
tools/analyze_long_run_drift.py / portraits.speech_head_render. Style follows
github.com/ChenLiu-1996/figures4papers.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
from matplotlib import pyplot as plt

BLUE, LIGHT, RED, SOFT = "#0F4D92", "#3775BA", "#B64342", "#767676"
PANELS = (("rigid_rotation_deg", "Head roll (degrees)", None),
          ("tangential_stretch_p95", "Stroke stretch\n95th pct. (%)", 100.),
          ("shear_deg_p95", "Cross-axis shear\n95th pct. (degrees)", 1.),
          ("angle_change_deg_p95", "Stroke angle change\n95th pct. (degrees)", 1.),
          ("min_determinant", "Smallest triangle\narea ratio (0 = fold)", 1.))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    frames = list(csv.DictReader((args.run / "drift_per_frame.csv").open()))
    solver = list(csv.DictReader((args.run / "metrics.csv").open()))
    report = json.loads((args.run / "drift_report.json").read_text())
    t = np.array([float(r["time_seconds"]) for r in frames])
    data = {k: np.array([float(r[k]) for r in frames]) for k in frames[0] if k not in ("frame", "time_seconds")}
    data["min_determinant"] = np.array([float(r["min_determinant"]) for r in solver])
    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 20, "axes.spines.right": False,
                         "axes.spines.top": False, "axes.linewidth": 2.5, "legend.frameon": False, "svg.fonttype": "none"})
    fig, axes = plt.subplots(len(PANELS), 1, figsize=(24, 17), sharex=True, gridspec_kw=dict(height_ratios=[.7, 1, 1, 1, 1]))
    for ax, (key, label, scale) in zip(axes, PANELS):
        if scale is None:
            ax.plot(t, data[key], color=SOFT, linewidth=2.5)
            ax.axhline(0, color="black", linewidth=1)
        else:
            values = data[key] * scale
            ax.plot(t, values, color=LIGHT, linewidth=1.6, alpha=.55, label="Every frame")
            for i, w in enumerate(report["windows"]):
                sel = (t >= w["start"]) & (t < w["end"])
                ax.hlines(values[sel].mean(), w["start"], min(w["end"], t[-1]), color=BLUE, linewidth=6,
                          label="10-second mean" if i == 0 else None)
            ax.set_ylim(0, values.max() * 1.3)
        ax.set_ylabel(label, fontsize=22)
        ax.yaxis.set_label_coords(-.062, .5)
        ax.locator_params(axis="y", nbins=4)
    axes[1].legend(loc="upper right", ncol=2, fontsize=20, bbox_to_anchor=(1, 1.28), columnspacing=2)
    axes[-1].axhline(0, color=RED, linewidth=2.5, linestyle=(0, (5, 3)))
    axes[-1].set_xlabel("Time (seconds)", fontsize=24)
    axes[-1].set_xlim(0, t[-1])
    fig.suptitle(f"{t[-1]:.0f} s of speech, {len(t)} frames: {report['foldovers']} foldovers, stroke distortion flat over time",
                 fontsize=28, fontweight="bold", x=.5, y=.985)
    fig.tight_layout(pad=2, rect=(0, 0, 1, .975))
    fig.savefig(args.run / "drift_over_time.png", dpi=200)
    fig.savefig(args.run / "drift_over_time.pdf")


if __name__ == "__main__":
    main()
