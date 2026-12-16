"""Publication-style still of the three-model brushstroke comparison.

Reads the peak-frame poster and metrics.json written by
tools/render_three_model_brushstroke_triptych.py and lays them out as frames,
enlarged turban brushwork, and bar charts. Style follows
github.com/ChenLiu-1996/figures4papers.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle
from PIL import Image

PANEL, TOP = 512, 72
ZOOM = (196, 96, 420, 264)  # x0, y0, x1, y1 inside a panel: blue turban
BLUE, RED, VIOLET, INK, SOFT = "#0F4D92", "#B64342", "#9A4D8E", "#272727", "#767676"
MEASURES = (("turban_tangential_stretch_p95", "Stroke stretch", "95th pct., |ratio − 1|", "{:.3f}"),
            ("turban_shear_deg_p95", "Cross-axis shear", "95th pct., degrees", "{:.1f}"),
            ("turban_angle_change_deg_p95", "Stroke angle change", "95th pct., degrees", "{:.1f}"),
            ("turban_flow_residual_levels", "Appearance residual", "gray levels after alignment", "{:.1f}"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("runs/feature_preserving_review/triptych_three_model"))
    parser.add_argument("--echomimic-label", default="EchoMimic V1 (diffusion)")
    parser.add_argument("--third-short", default="EchoMimic", help="Bar-chart tick label for the third model")
    parser.add_argument("--third-note", help="Footnote about the third model; may contain {agreement}. "
                        "Default is the EchoMimic V1 note.")
    args = parser.parse_args()
    poster = np.asarray(Image.open(args.folder / "brushstroke_triptych_three_model_peak.png").convert("RGB"))
    metrics = json.loads((args.folder / "metrics.json").read_text())
    means = metrics["mean_over_frames"]
    models = (("mesh", "Brush-aware mesh ARAP (ours)", BLUE), ("sadtalker", "SadTalker", RED), ("echomimic", args.echomimic_label, VIOLET))
    panels = [poster[TOP:TOP + PANEL, i * PANEL:(i + 1) * PANEL] for i in range(4)]
    titles = [("Source painting", INK)] + [(label, color) for _, label, color in models]

    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 24, "axes.spines.right": False,
                         "axes.spines.top": False, "axes.linewidth": 3, "legend.frameon": False, "svg.fonttype": "none"})
    x0, y0, x1, y1 = ZOOM
    fig = plt.figure(figsize=(30, 21.2))
    grid = GridSpec(2, 4, figure=fig, height_ratios=[1, (y1 - y0) / (x1 - x0)], hspace=.025, wspace=.045,
                    left=.035, right=.99, top=.962, bottom=.33)
    bars = GridSpec(1, 4, figure=fig, wspace=.30, left=.06, right=.985, top=.25, bottom=.085)
    for i, (panel, (title, color)) in enumerate(zip(panels, titles)):
        ax = fig.add_subplot(grid[0, i])
        ax.imshow(panel)
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="white", linewidth=3.5, linestyle=(0, (5, 3))))
        ax.set_title(title, fontsize=31, pad=16, color=color, fontweight="bold")
        zoom = fig.add_subplot(grid[1, i])
        zoom.imshow(panel[y0:y1, x0:x1], interpolation="bicubic")
        for a in (ax, zoom):
            a.set_xticks([]); a.set_yticks([])
            for spine in a.spines.values():
                spine.set_visible(True); spine.set_edgecolor(color); spine.set_linewidth(5 if i else 3)
        if i == 0:
            ax.set_ylabel("Frame at peak motion", fontsize=28, labelpad=14)
            zoom.set_ylabel("Turban brushwork", fontsize=28, labelpad=14)
    for i, (key, title, unit, fmt) in enumerate(MEASURES):
        ax = fig.add_subplot(bars[0, i])
        values = [means[m][key] for m, _, _ in models]
        ax.bar(range(3), values, .68, color=[c for _, _, c in models], edgecolor="black", linewidth=2.5)
        for x, v in enumerate(values):
            ax.text(x, v + .025 * max(values), fmt.format(v), ha="center", va="bottom", fontsize=25)
        ax.set_ylim(0, max(values) * 1.2)
        ax.set_xticks(range(3)); ax.set_xticklabels(["Ours", "SadTalker", args.third_short], fontsize=23)
        ax.tick_params(axis="x", length=0, pad=10)
        ax.set_title(title, fontsize=29, pad=40, fontweight="bold")
        ax.text(.5, 1.05, unit, transform=ax.transAxes, ha="center", va="bottom", fontsize=20, color=SOFT)
        ax.locator_params(axis="y", nbins=4)
    agreement = means["echomimic"]["turban_flow_consistent_fraction"]
    fig.text(.035, .030, "Arrows: stroke tangents detected in the source, carried into each frame by dense optical flow.  Bars: mean over all frames in the turban patch, "
             "rigid head rotation removed; lower is better.  Same source, audio and timing.", fontsize=19, color=SOFT)
    note = args.third_note or ("EchoMimic re-synthesises and re-poses the head, so flow can follow only {agreement} of the patch (100% for the other two): "
                               "its bars show that the original brushwork is not retained, not a precise strain value.")
    fig.text(.035, .008, note.format(agreement=f"{agreement:.0%}"), fontsize=19, color=SOFT)
    out = args.folder / "three_model_comparison"
    fig.savefig(out.with_suffix(".png"), dpi=200)
    fig.savefig(out.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
