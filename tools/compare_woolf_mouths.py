"""Side-by-side mouth close-ups of two Woolf renders at the same frames.

Run from the project root:
  .venv-animation/Scripts/python tools/compare_woolf_mouths.py runs/woolf_1937/speaking-001 runs/woolf_1937/speaking-002 runs/woolf_1937/speaking-003 OUTPUT.png
Any number of render folders, one row each, then the output file. A folder may also be a folder of stills written by render_woolf_head.py --stills (still_0115.png, ...).
"""
import csv
import sys
from pathlib import Path

import cv2
from PIL import Image, ImageDraw

FRAMES = [(16, "rest (pause)"), (115, "closed: B in blame"), (507, "closed: M in most"), (344, "slightly open: ER in words"),
          (83, "wide: EH in where"), (121, "wide: EY in blame"), (469, "open: AY in wildest"), (908, "open: AY in mind"),
          (641, "rounded: AO in course"), (970, "rounded: UW in proof"), (188, "F in professors"), (845, "V in live")]
BOX = (290, 430, 550, 630)   # render pixels around the mouth
ZOOM = 2


def frames_from(folder, wanted):
    folder = Path(folder)
    if (folder / "portrait_silent.mp4").exists():
        video, found = cv2.VideoCapture(str(folder / "portrait_silent.mp4")), {}
        for index in range(max(wanted) + 1):
            ok, picture = video.read()
            if ok and index in wanted:
                found[index] = Image.fromarray(cv2.cvtColor(picture, cv2.COLOR_BGR2RGB))
        return found
    return {i: Image.open(folder / f"still_{i:04d}.png").convert("RGB") for i in wanted if (folder / f"still_{i:04d}.png").exists()}


def main():
    *folders, output = sys.argv[1:]
    wanted = [i for i, _ in FRAMES]
    sources = [frames_from(folder, wanted) for folder in folders]
    shown = [(i, text) for i, text in FRAMES if all(i in source for source in sources)]
    tile_w, tile_h = (BOX[2] - BOX[0]) * ZOOM, (BOX[3] - BOX[1]) * ZOOM
    columns = 4
    block = len(sources) * tile_h + 18
    sheet = Image.new("RGB", (columns * tile_w, -(-len(shown) // columns) * block), (0, 0, 0))
    draw = ImageDraw.Draw(sheet)
    names = " / ".join(Path(folder).name.replace("speaking-", "") for folder in folders)
    for k, (index, text) in enumerate(shown):
        x, y = k % columns * tile_w, k // columns * block
        draw.text((x + 3, y + 3), f"frame {index}: {text}   top to bottom: {names}", fill=(255, 255, 255))
        for row, source in enumerate(sources):
            sheet.paste(source[index].crop(BOX).resize((tile_w, tile_h), Image.Resampling.BICUBIC), (x, y + 18 + row * tile_h))
    sheet.save(output)
    print(output, len(shown), "frames,", len(sources), "rows")


if __name__ == "__main__":
    main()
