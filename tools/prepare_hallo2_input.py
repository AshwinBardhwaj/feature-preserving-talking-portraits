"""Prepare the Hallo2 source image: a square head-and-shoulders crop of the original scan.

Run from the project root:
  .venv/Scripts/python.exe tools/prepare_hallo2_input.py
  .venv/Scripts/python.exe tools/prepare_hallo2_input.py --crop 146 48 2050 1952 --tag wide

Writes the 512x512 portrait, the unscaled crop and a manifest that records the crop
rectangle in original-scan pixels and where the earlier 220x220 figure crop
(runs/hallo2-comparison-input-001) falls inside the new frame.
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

ORIGINAL = Path("proposal_revision/artwork/girl_pearl.jpg")
OLD_INPUT = Path("runs/hallo2-comparison-input-001")
WORKING_SIZE = (433, 512)  # runs/m1-vermeer-static-001/neutral.png
SIZE = 512


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--crop", type=int, nargs=4, default=[244, 146, 1952, 1854],
                        metavar=("X0", "Y0", "X1", "Y1"), help="square crop, original-scan pixel edges")
    parser.add_argument("--tag", default="", help="suffix for a variant crop, e.g. wide")
    parser.add_argument("--output", default="runs/hallo2-modal-v1/input")
    args = parser.parse_args()
    x0, y0, x1, y1 = args.crop
    assert x1 - x0 == y1 - y0, "crop must be square"
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""

    original = Image.open(ORIGINAL).convert("RGB")
    assert 0 <= x0 and 0 <= y0 and x1 <= original.width and y1 <= original.height
    crop = original.crop((x0, y0, x1, y1))
    crop.save(out / f"portrait_crop_native{suffix}.png")
    portrait = crop.resize((SIZE, SIZE), Image.LANCZOS)
    portrait.save(out / f"portrait{suffix}.png")

    # The earlier figure crop, given in working-canvas pixel edges, in original-scan pixels.
    old = json.loads((OLD_INPUT / "input_manifest.json").read_text())
    ox0, oy0, ox1, oy1 = old["crop_xyxy"]
    sx, sy = original.width / WORKING_SIZE[0], original.height / WORKING_SIZE[1]
    old_in_original = [ox0 * sx, oy0 * sy, ox1 * sx, oy1 * sy]
    scale = SIZE / (x1 - x0)
    old_in_new = [(old_in_original[0] - x0) * scale, (old_in_original[1] - y0) * scale,
                  (old_in_original[2] - x0) * scale, (old_in_original[3] - y0) * scale]

    # Check of the mapping: the mapped rectangle of the new portrait against the old one.
    check = portrait.resize((SIZE, SIZE), Image.BICUBIC, box=tuple(old_in_new))
    check.save(out / f"old_framing_check{suffix}.png")
    old_portrait = Image.open(OLD_INPUT / "portrait.png").convert("RGB")
    difference = np.abs(np.asarray(check, float) - np.asarray(old_portrait, float))

    audio = out / "driving_audio.wav"
    if not audio.exists():
        shutil.copyfile(OLD_INPUT / "driving_audio.wav", audio)

    manifest = dict(
        original_image=ORIGINAL.as_posix(), original_sha256=sha256(ORIGINAL),
        original_size=[original.width, original.height],
        crop_xyxy_original=[x0, y0, x1, y1], crop_side_original=x1 - x0,
        prepared_image=f"portrait{suffix}.png", prepared_size=[SIZE, SIZE],
        prepared_image_sha256=sha256(out / f"portrait{suffix}.png"),
        native_crop=f"portrait_crop_native{suffix}.png", resampling="Lanczos",
        original_to_prepared=dict(scale=scale, offset=[-x0 * scale, -y0 * scale],
                                  note="prepared = (original - [x0, y0]) * scale, pixel-edge coordinates"),
        old_figure_framing=dict(
            old_manifest=(OLD_INPUT / "input_manifest.json").as_posix(),
            old_crop_xyxy_working=old["crop_xyxy"], working_size=list(WORKING_SIZE),
            old_crop_xyxy_original=[round(v, 3) for v in old_in_original],
            old_crop_xyxy_in_prepared=[round(v, 3) for v in old_in_new],
            upscale_to_512=[SIZE / (old_in_new[2] - old_in_new[0]), SIZE / (old_in_new[3] - old_in_new[1])],
            ffmpeg_filter=("crop={:.3f}:{:.3f}:{:.3f}:{:.3f}:exact=1,scale=512:512:flags=bicubic".format(
                old_in_new[2] - old_in_new[0], old_in_new[3] - old_in_new[1], old_in_new[0], old_in_new[1])),
            ffmpeg_filter_integer="crop={}:{}:{}:{},scale=512:512:flags=bicubic".format(
                round(old_in_new[2] - old_in_new[0]), round(old_in_new[3] - old_in_new[1]),
                round(old_in_new[0]), round(old_in_new[1])),
            check_image=f"old_framing_check{suffix}.png",
            check_mean_abs_difference_8bit=float(difference.mean()),
            check_p99_abs_difference_8bit=float(np.percentile(difference, 99)),
            note="Crop the Hallo2 output to old_crop_xyxy_in_prepared and resize to 512x512 to match "
                 "runs/hallo2-comparison-input-001/portrait.png. The check image is that operation applied "
                 "to the prepared portrait; it is sharper than the old portrait, which was upscaled from 220 px."),
        audio_file="driving_audio.wav", audio_sha256=sha256(audio),
        audio_format="WAV, PCM s16le, 16 kHz, mono, 6.53 s (already the rate Hallo2 expects; not converted)",
        audio_source=old["audio_source"].replace("\\", "/"),
        hallo2_input_requirements="square; face the main focus, 50-70% of the image; facing forward, rotation < 30 deg",
    )
    (out / f"input_manifest{suffix}.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest["old_figure_framing"], indent=2))


if __name__ == "__main__":
    main()
