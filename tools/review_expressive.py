"""Review images for a speech-coupled render: contact sheet, eye/brow strips and the control-curve figure.

Reads <run>/frames/*.png or *.jpg, <run>/controls.csv and <run>/controls_events.json (written by
portraits.expressive_render or tools/render_expressive_portrait.py) and writes into <run>/review/:
  contact_sheet.jpg        every --step-th frame, whole picture
  eyes_blink_<n>.png       consecutive frames across each blink, cropped to the eyes and brows, enlarged
  eyes_glance_<n>.png      frames across each glance
  eyes_over_time.png       the eye region at regular intervals
  controls.png             audio loudness and pitch with every motion channel on one time axis

Run from the project root:
  PYTHONPATH=src .venv-animation/Scripts/python tools/review_expressive.py runs/m2-female-expressive-001 --eyes 125 160 220 235
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
from matplotlib import pyplot as plt
from PIL import Image, ImageDraw

INK, SOFT, BLUE, PINK, RED, GOLD, TEAL, PURPLE = "#14181F", "#6B7280", "#0F4D92", "#E9A6A1", "#B64342", "#D9A441", "#42949E", "#9A4D8E"


def strip(frames, indices, box, zoom, fps, columns=None):
    x0, y0, x1, y1 = box
    tiles = []
    for i in indices:
        tile = frames[i].crop(box).resize(((x1 - x0) * zoom, (y1 - y0) * zoom), Image.BICUBIC)
        ImageDraw.Draw(tile).text((5, 4), f"{(i + .5) / fps:.2f} s", fill=(255, 255, 0))
        tiles.append(tile)
    columns = columns or len(tiles)
    rows = -(-len(tiles) // columns)
    sheet = Image.new("RGB", (columns * tiles[0].width, rows * tiles[0].height), "black")
    for k, tile in enumerate(tiles):
        sheet.paste(tile, ((k % columns) * tile.width, (k // columns) * tile.height))
    return sheet


def controls_figure(rows, events, path, title):
    t = np.array([float(r["time_seconds"]) for r in rows])
    column = lambda name: np.array([float(r[name]) for r in rows])
    plt.rcParams.update({"font.family": ["Calibri", "Arial", "DejaVu Sans"], "font.size": 15})
    panels = [("Voice", [("loudness", "Loudness", INK)], (0, 1.05)),
              ("Pitch (st)", [("pitch_semitones", "Pitch about the speaker's median", PURPLE)], None),
              ("Head", [("head_roll", "Roll", BLUE), ("head_dy", "Nod", RED), ("head_dx", "Shift", GOLD)], (-1, 1)),
              ("Brows", [("brow", "Brow raise", TEAL)], (0, 1.05)),
              ("Eyes", [("blink", "Blink", INK), ("gaze_x", "Glance", RED)], (-1.05, 1.05))]
    if "jaw" in rows[0]:
        panels.append(("Jaw, cheeks", [("jaw", "Jaw", BLUE), ("cheek", "Cheek", PINK)], (-.6, 1.05)))
    fig, axes = plt.subplots(len(panels), 1, figsize=(12.3, 1.25 * len(panels) + .9), sharex=True)
    for ax, (label, series, limits) in zip(axes, panels):
        for start, end in events["pauses"]:
            ax.axvspan(start, end, color="#F1F4F8", zorder=0)
        for name, legend, color in series:
            values = column(name)
            if name == "loudness":
                ax.fill_between(t, values, color=color, linewidth=0, alpha=.85, label=legend)
            else:
                ax.plot(t, values, color=color, linewidth=2.4, label=legend)
        if label == "Voice":
            for time, strength in events.get("head_accents", []):
                ax.plot([time], [1.0], marker="v", color=RED, markersize=9, clip_on=False)
        if limits:
            ax.set_ylim(*limits)
        ax.set_ylabel(label, color=INK)
        ax.set_yticks([])
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(SOFT)
        if len(series) > 1 or label != "Voice":
            ax.legend(loc="upper left", bbox_to_anchor=(.0, 1.02), ncol=len(series), frameon=False, fontsize=12, handlelength=1.4, borderaxespad=0)
    axes[-1].set_xlabel("Time (s)", color=INK)
    axes[-1].set_xlim(t[0], t[-1])
    fig.suptitle(title, x=.01, ha="left", fontsize=15, color=SOFT)
    fig.tight_layout(pad=.4, h_pad=.25)
    fig.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--eyes", type=int, nargs=4, required=True, help="x0 y0 x1 y1 of the eye and brow region, frame pixels")
    parser.add_argument("--step", type=int, default=10)
    parser.add_argument("--zoom", type=int, default=3)
    parser.add_argument("--title", default="Shaded bands are pauses; red marks are the stressed syllables the head nods on")
    args = parser.parse_args()
    out = args.run / "review"
    out.mkdir(exist_ok=True)
    frames = [Image.open(p).convert("RGB") for p in sorted(p for p in (args.run / "frames").iterdir() if p.suffix in (".png", ".jpg"))]
    rows = list(csv.DictReader((args.run / "controls.csv").open(encoding="utf-8")))
    events = json.loads((args.run / "controls_events.json").read_text(encoding="utf-8"))
    fps = round(1 / (float(rows[1]["time_seconds"]) - float(rows[0]["time_seconds"])))
    sheet_scale = min(1., 300 / frames[0].height)
    small = [f.resize((round(f.width * sheet_scale), round(f.height * sheet_scale)), Image.LANCZOS) for f in frames[::args.step]]
    columns = min(len(small), 10)
    sheet = Image.new("RGB", (columns * small[0].width, -(-len(small) // columns) * small[0].height), "black")
    for k, tile in enumerate(small):
        ImageDraw.Draw(tile).text((5, 4), f"{(k * args.step + .5) / fps:.2f} s", fill=(255, 255, 0))
        sheet.paste(tile, ((k % columns) * tile.width, (k // columns) * tile.height))
    sheet.save(out / "contact_sheet.jpg", quality=92)
    box = tuple(args.eyes)
    last = len(frames) / fps      # events past the rendered clip are skipped; at most eight strips of each kind
    for n, onset in enumerate([o for o in events["blink_onsets"] if o < last - .4][:8]):
        first = max(int(onset * fps) - 2, 0)
        strip(frames, range(first, min(first + 12, len(frames))), box, args.zoom, fps, columns=6).save(out / f"eyes_blink_{n + 1}.png")
    for n, glance in enumerate([g for g in events["glances"] if g["back"] < last - .3][:8]):
        indices = sorted({min(max(int(round(v * fps)), 0), len(frames) - 1) for v in
                          [glance["leave"] - .12, glance["leave"], glance["leave"] + .04, glance["leave"] + .08, glance["leave"] + .2,
                           (glance["leave"] + glance["back"]) / 2, glance["back"] - .04, glance["back"] + .04, glance["back"] + .12, glance["back"] + .3]})
        strip(frames, indices, box, args.zoom, fps, columns=5).save(out / f"eyes_glance_{n + 1}.png")
    strip(frames, range(0, len(frames), max(len(frames) // 18, 1)), box, args.zoom, fps, columns=6).save(out / "eyes_over_time.png")
    controls_figure(rows, events, out / "controls.png", args.title)
    print("wrote", out)
