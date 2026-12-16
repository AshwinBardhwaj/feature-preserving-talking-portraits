"""Review sheets for a Woolf render: 12 whole frames, mouth close-ups on every B/P/M, and a frame-by-frame mouth run.

Run from the project root:
  .venv-animation/Scripts/python tools/make_woolf_contact_sheets.py runs/woolf_1937/speaking-001
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

# (word, phone) pairs to show, in order of the excerpt; the frame is the middle of that phone.
CHOSEN = [(None, "sil"), ("where", "EH1"), ("blame", "B"), ("blame", "EY1"), ("professors", "F"), ("words", "ER1"),
          ("wildest", "AY1"), ("most", "M"), ("course", "AO1"), ("mind", "AY1"), ("proof", "UW1"), ("none", "AH1")]
MOUTH_BOX = (300, 440, 540, 620)      # render pixels around the painted mouth
RUN = (3.40, 4.35)                    # seconds: "to lay the blame"


def label(draw, text, width):
    draw.rectangle((0, 0, width, 15), fill=(0, 0, 0))
    draw.text((3, 2), text, fill=(255, 255, 255))


def main():
    out = Path(sys.argv[1])
    rows = list(csv.DictReader((out / "metrics.csv").open(encoding="utf-8")))
    video = cv2.VideoCapture(str(out / "portrait_silent.mp4"))
    frames = []
    while True:
        ok, picture = video.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(picture, cv2.COLOR_BGR2RGB))
    if len(frames) != len(rows):
        raise RuntimeError(f"{len(frames)} video frames but {len(rows)} metric rows")

    def middle_of(word, phone, after=0):
        run = [i for i, r in enumerate(rows) if i >= after and r["phone"] == phone and (word is None or r["word"] == word)]
        run = [i for i in run if i - run[0] == run.index(i)]     # the first unbroken run of that phone
        return run[len(run) // 2]

    chosen, after = [], 0
    for word, phone in CHOSEN:
        index = middle_of(word, phone, after); chosen.append(index); after = index
    sheet = Image.new("RGB", (4 * 448, 3 * 560))
    for k, index in enumerate(chosen):
        tile = Image.fromarray(frames[index]).resize((448, 560), Image.Resampling.LANCZOS)
        r = rows[index]
        label(ImageDraw.Draw(tile), f"{float(r['time_seconds']):.2f}s  {r['word'] or '(pause)'} / {r['phone']}  pose {r['pose']}  gap {float(r['lip_gap_px']):.1f}px", 448)
        sheet.paste(tile, (k % 4 * 448, k // 4 * 560))
    sheet.save(out / "contact_sheet.png")

    def mouth(index, text):
        tile = Image.fromarray(frames[index]).crop(MOUTH_BOX)
        tile = tile.resize((tile.width, tile.height), Image.Resampling.LANCZOS)
        label(ImageDraw.Draw(tile), text, tile.width)
        return tile

    # Every B/P/M: the frame at the middle of the phone.
    starts = [i for i, r in enumerate(rows) if r["phone"] in {"B", "P", "M"} and (i == 0 or rows[i - 1]["phone"] != r["phone"])]
    tiles = []
    for start in starts:
        end = start
        while end + 1 < len(rows) and rows[end + 1]["phone"] == rows[start]["phone"]:
            end += 1
        index = (start + end) // 2
        tiles.append(mouth(index, f"{rows[index]['phone']} in {rows[index]['word']}  {float(rows[index]['time_seconds']):.2f}s  gap {float(rows[index]['lip_gap_px']):.1f}"))
    width, height = tiles[0].size
    strip = Image.new("RGB", (6 * width, -(-len(tiles) // 6) * height))
    for k, tile in enumerate(tiles):
        strip.paste(tile, (k % 6 * width, k // 6 * height))
    strip.save(out / "mouth_strip_bilabials.png")

    # A run of consecutive frames, to see the mouth close into the B and open out of it.
    run = [i for i, r in enumerate(rows) if RUN[0] <= float(r["time_seconds"]) <= RUN[1]]
    tiles = [mouth(i, f"{float(rows[i]['time_seconds']):.2f}s {rows[i]['word']}/{rows[i]['phone']} gap {float(rows[i]['lip_gap_px']):.1f}") for i in run]
    strip = Image.new("RGB", (7 * width, -(-len(tiles) // 7) * height))
    for k, tile in enumerate(tiles):
        strip.paste(tile, (k % 7 * width, k // 7 * height))
    strip.save(out / "mouth_strip_to_lay_the_blame.png")
    print(dict(frames=len(frames), contact_sheet_frames=chosen, bilabials=len(starts), run_frames=len(run)))


if __name__ == "__main__":
    main()
