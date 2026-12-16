"""Video of a painting appearing on a blank canvas in large overlapping strokes.

Three passes, each stroke laid over what is already there (later strokes cover earlier ones):
  A  very wide strokes that follow the paint direction, one flat colour each (blocking in);
  B  medium strokes, only where pass A is still far from the painting;
  C  the stroke units from portraits.brushstroke.stroke_dabs (merged as large as the method allows). Each
     unit is laid larger than its own region: inside its region it shows the painting itself, and it spills
     over its neighbours in its mean colour until those neighbours are laid on top. The units tile the
     picture, so the last frame is the painting.
Strokes of passes A and B are generated (in the manner of Hertzmann 1998), not found in the painting, and
the ORDER of every pass is invented: colour groups from dark to light, nearest stroke next.

Run from the project root:
  PYTHONPATH=src .venv-animation/Scripts/python tools/render_painting_buildup.py [key] [seconds] [run]
Writes runs/<key>-buildup-<run>/buildup.mp4, a contact sheet and buildup.json.
"""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from portraits import styles
from portraits.brushstroke import smooth_along_strokes, stroke_dabs, structure_field

KEY = sys.argv[1] if len(sys.argv) > 1 else "van_gogh"
SECONDS = float(sys.argv[2]) if len(sys.argv) > 2 else 10.
RUN = sys.argv[3] if len(sys.argv) > 3 else "002"
FPS, HOLD_START, HOLD_END, HEIGHT = 30, .3, 1.2, 1080
CANVAS = np.array([233, 226, 208], np.float32)       # primed linen
OUT = Path(f"runs/{KEY.replace('_', '-')}-buildup-{RUN}")
FFMPEG = Path(".tools/aligner/Library/bin/ffmpeg.exe").resolve()
rng = np.random.default_rng(0)


def lay_order(colours, centres, groups):
    """Invented order: colour groups dark to light, inside a group the nearest stroke not yet laid."""
    lab = cv2.cvtColor(np.clip(colours, 0, 255).astype(np.uint8)[None], cv2.COLOR_RGB2LAB)[0].astype(np.float32)
    k = min(groups, len(lab))
    _, group, means = cv2.kmeans(lab, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, .1), 4, cv2.KMEANS_PP_CENTERS)
    group, order, here = group.ravel(), [], None
    for g in np.argsort(means[:, 0]):
        left = np.flatnonzero(group == g)
        if not len(left):
            continue
        points = centres[left].astype(float)
        alive = np.ones(len(left), bool)
        i = int(np.argmin(points.sum(1))) if here is None else int(np.argmin(((points - here) ** 2).sum(1)))
        while True:
            alive[i] = False
            order.append(int(left[i]))
            here = points[i]
            if not alive.any():
                break
            d = ((points - here) ** 2).sum(1)
            d[~alive] = np.inf
            i = int(np.argmin(d))
    return order


def generated_pass(target, plan, width, max_length, threshold):
    """Wide strokes along the paint direction wherever ``plan`` differs from the painting; draws them on ``plan``."""
    h, w = target.shape[:2]
    small = 4                                                    # direction field on a reduced copy (it is smooth at this scale)
    reduced = cv2.resize(target, (w // small, h // small), interpolation=cv2.INTER_AREA)
    direction = structure_field(reduced, derivative_sigma=max(.8, width / small / 8), integration_sigma=width / small * .6)["direction"]
    ref = cv2.GaussianBlur(target, (0, 0), width / 4).astype(np.float32)
    error = cv2.blur(np.abs(plan.astype(np.float32) - ref).sum(-1), (int(width), int(width)))
    step, spacing, strokes = width / 2, width * 1.05, []
    for gy in np.arange(spacing / 2, h, spacing):
        for gx in np.arange(spacing / 2, w, spacing):
            p = np.array([gx, gy]) + rng.uniform(-.3, .3, 2) * spacing
            p = np.clip(p, 0, [w - 1, h - 1])
            if error[int(p[1]), int(p[0])] < threshold:
                continue
            colour = ref[int(p[1]), int(p[0])]
            points, last = [p.copy()], None
            for i in range(int(max_length / step)):
                d = direction[min(int(p[1]) // small, direction.shape[0] - 1), min(int(p[0]) // small, direction.shape[1] - 1)]
                if last is None:
                    d = d * rng.choice([-1., 1.])
                elif d @ last < 0:
                    d = -d
                q = p + step * d
                if not (0 <= q[0] < w and 0 <= q[1] < h):
                    break
                here = ref[int(q[1]), int(q[0])]
                if i >= 2 and np.abs(here - colour).sum() > np.abs(here - plan[int(q[1]), int(q[0])]).sum():
                    break
                p, last = q, d
                points.append(p.copy())
            # Densify so the stroke can be swept in smoothly.
            points = np.array(points)
            if len(points) > 1:
                t = np.linspace(0, len(points) - 1, 4 * len(points))
                points = np.stack([np.interp(t, np.arange(len(points)), points[:, c]) for c in range(2)], 1)
            strokes.append(dict(kind="line", points=points, width=int(width), colour=colour, centre=points.mean(0)))
    order = lay_order(np.array([s["colour"] for s in strokes]), np.array([s["centre"] for s in strokes]), 8)
    strokes = [strokes[i] for i in order]
    for s in strokes:
        cv2.polylines(plan, [s["points"].round().astype(np.int32)], False, [float(v) for v in s["colour"]], s["width"], cv2.LINE_8)
    return strokes


def draw_line(canvas, streak, s, fraction):
    points = s["points"]
    k = max(1, int(np.ceil(fraction * len(points))))
    r = s["width"] // 2 + 2
    x0, y0 = np.maximum(points[:k].min(0).astype(int) - r, 0)
    x1, y1 = points[:k].max(0).astype(int) + r + 1
    view = canvas[y0:y1, x0:x1]
    mask = np.zeros(view.shape[:2], np.uint8)
    local = (points[:k] - [x0, y0]).round().astype(np.int32)
    cv2.circle(mask, tuple(int(v) for v in local[0]), s["width"] // 2, 255, -1)
    cv2.polylines(mask, [local], False, 255, s["width"], cv2.LINE_8)
    on = mask > 0
    view[on] = np.clip(s["colour"] * (1 + streak[y0:y1, x0:x1][on][:, None]), 0, 255)


def prepare_unit(s, labels, rank_map, target, streak, stroke_width):
    """Footprint of a unit laid larger than its region: the region stretched along its axis and widened."""
    h, w = labels.shape
    x0, y0, x1, y1 = s["box"]
    reach = int(min(.6 * s["length"], 3 * stroke_width) + .5 * stroke_width) + 2
    x0, y0, x1, y1 = max(x0 - reach, 0), max(y0 - reach, 0), min(x1 + reach, w), min(y1 + reach, h)
    own = labels[y0:y1, x0:x1] == s["label"]
    size = 2 * reach + 1
    kernel = np.zeros((size, size), np.uint8)
    along = np.array([np.cos(s["angle"]), np.sin(s["angle"])]) * (reach - .25 * stroke_width - 1)
    centre = np.array([reach, reach])
    cv2.line(kernel, tuple(int(v) for v in (centre - along).round()), tuple(int(v) for v in (centre + along).round()), 1, max(3, int(.5 * stroke_width)))
    foot = cv2.dilate(own.astype(np.uint8), kernel).astype(bool)
    # It may cover a neighbour only if that neighbour is laid later (and so ends up on top).
    foot &= own | (rank_map[y0:y1, x0:x1] > s["rank"])
    yy, xx = np.nonzero(foot)
    position = (xx + x0 - s["centre"][0]) * np.cos(s["angle"]) + (yy + y0 - s["centre"][1]) * np.sin(s["angle"])
    position = (position - position.min()) / max(np.ptp(position), 1e-6)
    if s["flip"]:
        position = 1 - position
    spill = np.clip(s["colour"] * (1 + streak[y0:y1, x0:x1][foot][:, None]), 0, 255)
    pixels = np.where(own[foot][:, None], target[y0:y1, x0:x1][foot], spill).astype(np.uint8)
    s.update(view=(x0, y0, x1, y1), yy=yy, xx=xx, position=position, pixels=pixels)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    entry = styles.PAINTINGS[KEY]
    target = styles.detail_image(KEY)
    h, w = target.shape[:2]
    weave = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 1.2) * 9
    blank = np.clip(CANVAS + weave[..., None], 0, 255).astype(np.uint8)

    # Passes A and B: generated wide strokes.
    plan = blank.copy()
    wide = generated_pass(target, plan, width=w / 17, max_length=w / 4, threshold=45)
    medium = generated_pass(target, plan, width=w / 42, max_length=w / 8, threshold=60)
    print("pass A", len(wide), "pass B", len(medium), flush=True)

    # Pass C: stroke units, merged as far as the segmentation allows.
    stroke_width = 1.5 * entry["stroke_width"]
    labels, _, stats = stroke_dabs(target, stroke_width=stroke_width, colour_tolerance=13., max_aspect=10.)
    n = int(labels.max())
    area = np.bincount(labels.ravel(), minlength=n + 1).astype(float)
    mean = np.stack([np.bincount(labels.ravel(), target[..., c].ravel().astype(float), n + 1) / np.maximum(area, 1) for c in range(3)], 1)
    order = lay_order(mean[1:], stats["centroid"][1:], 14)
    boxes = np.zeros((n + 1, 4), int)
    ys, xs = np.mgrid[:h, :w]
    for column, (values, fn) in enumerate(((xs, np.minimum), (ys, np.minimum), (xs, np.maximum), (ys, np.maximum))):
        extreme = np.full(n + 1, w + h if fn is np.minimum else -1)
        fn.at(extreme, labels.ravel(), values.ravel())
        boxes[:, column] = extreme + (column >= 2)
    del ys, xs
    units = [dict(kind="unit", label=i + 1, box=boxes[i + 1], length=float(stats["length"][i + 1]), angle=float(stats["angle"][i + 1]),
                  centre=stats["centroid"][i + 1], colour=mean[i + 1].astype(np.float32), flip=bool(rng.integers(2))) for i in order]
    print("pass C", n, "units; median length x width (working px)",
          round(float(np.median(stats["length"][1:])) / entry["detail_scale"], 1), "x",
          round(float(np.median(stats["width"][1:])) / entry["detail_scale"], 1), flush=True)

    strokes = wide + medium + units
    total = len(strokes)
    for rank, s in enumerate(strokes):
        s["rank"] = rank
    unit_rank = np.zeros(n + 1, np.int64)
    for s in units:
        unit_rank[s["label"]] = s["rank"]
    rank_map = unit_rank[labels]

    # Paint texture: noise drawn out along the paint direction, used as a brightness streak in flat-colour strokes.
    field = structure_field(target, derivative_sigma=max(.8, stroke_width / 8), integration_sigma=stroke_width * .6)
    noise = cv2.GaussianBlur(rng.normal(0, 1, (h, w, 3)).astype(np.float32), (0, 0), 1.5)
    streak = smooth_along_strokes(noise, field["direction"], 36, step=3.)[..., 0]
    streak = (.09 * streak / streak.std()).astype(np.float32)

    # Timing: the laying rate rises, ends are in rank order, so the strokes being swept are a run of ranks.
    paint_seconds = SECONDS - HOLD_START - HOLD_END
    start = paint_seconds * (np.arange(total + 1) / total) ** .6
    duration = np.clip(5 * np.diff(start), .05, .3)
    start = start[:-1] * (paint_seconds - duration[-1]) / start[-2]
    end = np.maximum.accumulate(start + duration)

    size = (int(round(w * HEIGHT / h / 2)) * 2, HEIGHT)
    frames = int(round(SECONDS * FPS))
    command = [str(FFMPEG), "-v", "error", "-nostdin", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}", "-r", str(FPS),
               "-i", "-", "-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(OUT / "buildup.mp4")]
    pipe = subprocess.Popen(command, stdin=subprocess.PIPE)
    canvas = blank.copy()
    first, sheet = 0, {}
    marks = {int(round(frames * f)) for f in (0, .08, .18, .3, .45, .6, .75)}
    for f in range(frames):
        t = f / FPS - HOLD_START
        last = int(np.searchsorted(start, t, side="right"))
        for i in range(first, last):                       # every stroke still being swept, in laying order
            s = strokes[i]
            fraction = min(1., (t - start[i]) / duration[i])
            if s["kind"] == "line":
                draw_line(canvas, streak, s, fraction)
            else:
                if "view" not in s:
                    prepare_unit(s, labels, rank_map, target, streak, stroke_width)
                x0, y0, x1, y1 = s["view"]
                on = s["position"] <= fraction
                canvas[y0:y1, x0:x1][s["yy"][on], s["xx"][on]] = s["pixels"][on]
        while first < last and end[first] <= t:
            for name in ("yy", "xx", "position", "pixels"):
                strokes[first].pop(name, None)
            first += 1
        frame = cv2.resize(canvas, size, interpolation=cv2.INTER_AREA)
        pipe.stdin.write(frame.tobytes())
        if f in marks:
            sheet[f] = frame
    pipe.stdin.close()
    if pipe.wait():
        raise RuntimeError("ffmpeg failed")
    difference = int(np.abs(canvas.astype(int) - target).max())
    Image.fromarray(np.hstack([sheet[k] for k in sorted(sheet)] + [frame])).save(OUT / "contact_sheet.jpg", quality=90)
    record = dict(painting=KEY, strokes=total, wide_strokes=len(wide), medium_strokes=len(medium), stroke_units=n, frames=frames, fps=FPS,
                  seconds=frames / FPS, size=list(size), final_canvas_max_abs_difference_from_painting=difference,
                  note="passes A and B are generated strokes; the laying order is invented, not recovered from the painting")
    (OUT / "buildup.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
