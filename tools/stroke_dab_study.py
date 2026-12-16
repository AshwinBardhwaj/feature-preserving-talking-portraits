"""Stroke dabs across painting styles: segment every painting in portraits.styles and draw what was found.

For each painting this runs portraits.brushstroke.stroke_dabs on the full-resolution copy of the working
view and writes, under runs/stroke-dabs-001/<painting>/:
  closeup_source.png   the close-up region, enlarged
  closeup_units.png    the same with outlines of the resolved dabs only. When the verdict for the painting
                       is "no individual strokes to find", nothing is outlined.
  closeup_all_passing.png  diagnostic: every unit that passed the per-unit test, whatever the verdict
  overview_units.jpg   the whole working view with resolved dabs outlined
  stats.json           counts, resolved area share, verdict, sizes
and figures/ with the cross-style sheet and the resolution comparison on Van Gogh (old watershed units on
the working canvas, the new method on the working canvas, the new method on the full-resolution copy).

Run from the project root:  PYTHONPATH=src .venv-animation/Scripts/python tools/stroke_dab_study.py
"""
import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import numpy as np
from matplotlib import pyplot as plt
from PIL import Image

from portraits import styles
from portraits.brushstroke import stroke_dabs, stroke_units, stroke_verdict

OUT = Path("runs/stroke-dabs-001")
ORDER = ("van_gogh", "van_gogh_1887", "renoir_samary", "rembrandt", "modigliani_hebuterne", "mona_lisa", "girl_pearl", "young_woman", "browning", "sharaku_oniji")
YELLOW, INK, BLUE, SOFT = (255, 225, 40), "#14181F", "#0F4D92", "#6B7280"
TILE = 1120     # close-up tiles are this wide


def outlined(image, labels, keep, zoom, thickness=2):
    """``image`` enlarged ``zoom`` times with the borders of the kept units drawn on it."""
    size = (image.shape[1] * zoom, image.shape[0] * zoom)
    big = cv2.resize(image, size, interpolation=cv2.INTER_CUBIC)
    big_labels = cv2.resize(labels.astype(np.int32), size, interpolation=cv2.INTER_NEAREST)
    border = np.zeros(big_labels.shape, bool)
    border[:, :-1] |= big_labels[:, :-1] != big_labels[:, 1:]
    border[:-1] |= big_labels[:-1] != big_labels[1:]
    border &= keep[big_labels] | np.roll(keep[big_labels], -1, 0) | np.roll(keep[big_labels], -1, 1)
    line = cv2.dilate(border.astype(np.uint8), np.ones((thickness, thickness), np.uint8)).astype(bool)
    halo = cv2.dilate(border.astype(np.uint8), np.ones((thickness + 2, thickness + 2), np.uint8)).astype(bool) & ~line
    big[halo] = (big[halo] * .45).astype(np.uint8)
    big[line] = YELLOW
    return big


def study(key):
    entry = styles.PAINTINGS[key]
    scale, width = entry["detail_scale"], entry["stroke_width"]
    detail = styles.detail_image(key)
    labels, border, stats = stroke_dabs(detail, stroke_width=width)
    resolved = stats["resolved"]
    fraction = stats["resolved_area_fraction"]
    verdict = stroke_verdict(fraction)
    shown = resolved if fraction >= .2 else np.zeros_like(resolved)
    x0, y0, x1, y1 = [int(v * scale) for v in entry["closeup"]]
    zoom = max(1, round(TILE / (x1 - x0)))
    folder = OUT / key
    folder.mkdir(parents=True, exist_ok=True)
    crop, crop_labels = detail[y0:y1, x0:x1], labels[y0:y1, x0:x1]
    none = np.zeros_like(resolved)
    Image.fromarray(outlined(crop, crop_labels, none, zoom)).save(folder / "closeup_source.png")
    Image.fromarray(outlined(crop, crop_labels, shown, zoom)).save(folder / "closeup_units.png")
    Image.fromarray(outlined(crop, crop_labels, resolved, zoom)).save(folder / "closeup_all_passing.png")
    Image.fromarray(outlined(detail, labels, shown, 1, thickness=1)).save(folder / "overview_units.jpg", quality=90)
    Image.fromarray(styles.working_image(key)).save(folder / "working.png")
    inside = np.unique(crop_labels)
    record = dict(painting=key, title=entry["title"], style=entry["style"], detail_scale=scale, scan_pixels_per_working_pixel=styles.native_scale(key),
                  stroke_width_detail_px=width, stroke_width_working_px=width / scale, units=int(labels.max()), resolved_units=int(resolved.sum()),
                  resolved_area_fraction=fraction, verdict=verdict, outlines_drawn=bool(fraction >= .2),
                  median_resolved_length_working_px=float(np.median(stats["length"][resolved]) / scale) if resolved.any() else None,
                  median_resolved_width_working_px=float(np.median(stats["width"][resolved]) / scale) if resolved.any() else None,
                  median_resolved_elongation=float(np.median(stats["elongation"][resolved])) if resolved.any() else None,
                  median_contrast_all_units=float(np.median(stats["contrast"][1:])), closeup_working_px=list(entry["closeup"]),
                  closeup_units_resolved=int(resolved[inside].sum()), closeup_units=int(len(inside)))
    (folder / "stats.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(key, round(fraction, 3), verdict, flush=True)
    return record


def across_styles(records):
    plt.rcParams.update({"font.family": ["Calibri", "Arial", "DejaVu Sans"]})
    fig, axes = plt.subplots(len(records), 3, figsize=(13, 3.25 * len(records)), gridspec_kw=dict(width_ratios=[.6, 1, 1]))
    for row, record in zip(axes, records):
        folder = OUT / record["painting"]
        for ax, name in zip(row, ("working.png", "closeup_source.png", "closeup_units.png")):
            ax.imshow(Image.open(folder / name)); ax.set_xticks([]); ax.set_yticks([])
        x0, y0, x1, y1 = record["closeup_working_px"]
        row[0].add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="#FFD700", linewidth=2))
        row[0].set_ylabel(f"{record['title']}\n{record['style']}", fontsize=13, color=INK)
        row[2].set_xlabel(f"{record['verdict']} ({100 * record['resolved_area_fraction']:.0f}% of the view in resolved dabs)", fontsize=13,
                          color=BLUE if record["outlines_drawn"] else SOFT)
    axes[0, 0].set_title("Working view", fontsize=15); axes[0, 1].set_title("Close-up, full-resolution scan", fontsize=15)
    axes[0, 2].set_title("Resolved dabs outlined", fontsize=15)
    fig.tight_layout(pad=.6)
    (OUT / "figures").mkdir(exist_ok=True)
    fig.savefig(OUT / "figures" / "stroke_dabs_across_styles.png", dpi=110)
    plt.close(fig)


def resolution_comparison(key="van_gogh"):
    """Old units and new dabs on the same patch, on the working canvas and on the full-resolution copy."""
    entry = styles.PAINTINGS[key]
    work = styles.working_image(key)
    x0, y0, x1, y1 = entry["closeup"]
    tiles = {}
    old, _ = stroke_units(work)
    zoom = round(TILE / (x1 - x0))
    tiles["old_watershed_units_working_canvas"] = outlined(work[y0:y1, x0:x1], old[y0:y1, x0:x1], np.ones(old.max() + 1, bool), zoom, thickness=3)
    try:      # strokes are under 3 px wide on the working canvas; the method needs at least 3
        labels, _, stats = stroke_dabs(work, stroke_width=max(3., entry["stroke_width"] / entry["detail_scale"]))
        tiles["new_dabs_working_canvas"] = outlined(work[y0:y1, x0:x1], labels[y0:y1, x0:x1], stats["resolved"], zoom, thickness=3)
        low = stats["resolved_area_fraction"]
    except ValueError:
        low = None
    tiles["new_dabs_full_resolution"] = np.asarray(Image.open(OUT / key / "closeup_units.png"))
    tiles["source_full_resolution"] = np.asarray(Image.open(OUT / key / "closeup_source.png"))
    for name, tile in tiles.items():
        Image.fromarray(tile).save(OUT / "figures" / f"{key}_{name}.png")
    return low


if __name__ == "__main__":
    keys = sys.argv[1:] or ORDER
    records = [study(key) for key in keys]
    if not sys.argv[1:]:
        (OUT / "summary.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
        across_styles(records)
        low = resolution_comparison()
        print("Van Gogh on the working canvas: resolved area share", low)
