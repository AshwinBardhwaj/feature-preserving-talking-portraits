"""Compare compositors on immutable saved geometry, without new solves."""
import argparse
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image, ImageDraw

from .composite import mouth_composite, make_interior_patch, textured_interior
from .io import digest, save_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=Path("runs/m0-m1-vermeer-A-003"))
    parser.add_argument("--output", type=Path, default=Path("runs/interior-comparison-001"))
    args = parser.parse_args()
    run, out = args.run.resolve(), args.output.resolve()
    if out.exists():
        raise FileExistsError("Choose a new comparison output; previous results are preserved")
    out.mkdir(parents=True)
    mesh = np.load(run/"mesh.npz")
    controls = mesh["P"][mesh["control_ids"]]
    source = np.array(Image.open(run/"neutral.png").convert("RGB"))
    patch = make_interior_patch(source, controls)
    Image.fromarray(patch).save(out/"authored_interior_patch.png")
    labels = [("warp_only", "1. Warp only"), ("flat_fill", "2. Old flat fill"),
              ("textured_reveal", "3. New textured reveal")]
    records, overview_rows, crop_rows = {}, [], []
    h,w = source.shape[:2]
    crop_box = (135,245,195,292)
    for pose in ["slight", "wider"]:
        warped = np.array(Image.open(run/f"{pose}_warp.png").convert("RGB"))
        solved = np.load(run/f"{pose}_vertices.npy")[mesh["control_ids"]]
        flat, flat_alpha = mouth_composite(warped, solved)
        # Confirm old treatment is exactly reproduced before using it as comparator.
        assert np.array_equal(flat, np.array(Image.open(run/f"{pose}.png")))
        textured, alpha = textured_interior(warped, controls, solved, patch)
        variants = dict(warp_only=warped, flat_fill=flat, textured_reveal=textured)
        row = Image.new("RGB",(3*w,h+30),"white")
        crops = Image.new("RGB",(3*360,282+35),"white")
        for column,(key,label) in enumerate(labels):
            im = Image.fromarray(variants[key])
            im.save(out/f"{pose}_{key}.png")
            row.paste(im,(column*w,30))
            ImageDraw.Draw(row).text((column*w+8,8),f"{pose}: {label}",fill="black")
            crop = im.crop(crop_box).resize((360,282),Image.Resampling.NEAREST)
            crop.save(out/f"{pose}_{key}_crop_6x.png")
            crops.paste(crop,(column*360,35))
            ImageDraw.Draw(crops).text((column*360+8,8),f"{pose}: {label} (6x pixels)",fill="black")
        row.save(out/f"{pose}_comparison.png")
        crops.save(out/f"{pose}_mouth_comparison_6x.png")
        overview_rows.append(row); crop_rows.append(crops)
        Image.fromarray(np.round(alpha*255).astype(np.uint8)).save(out/f"{pose}_new_alpha.png")
        Image.fromarray(np.round(flat_alpha*255).astype(np.uint8)).save(out/f"{pose}_old_alpha.png")
        difference = np.abs(textured.astype(float)-warped)
        records[pose] = dict(source_vertices_hash=digest(run/f"{pose}_vertices.npy"),
            warped_input_hash=digest(run/f"{pose}_warp.png"),
            old_flat_fill_exactly_reproduced=True, alpha_area_pixels=float(alpha.sum()),
            old_alpha_area_pixels=float(flat_alpha.sum()),
            changed_pixels=int(np.sum(np.any(difference>0,axis=2))),
            unchanged_outside_alpha=bool(np.all(difference[alpha==0]==0)),
            note="Measures describe changed image support, not visual quality or anatomical accuracy")
    for filename,rows in [("comparison_full.png",overview_rows),("comparison_mouths_6x.png",crop_rows)]:
        sheet = Image.new("RGB",(rows[0].width,sum(r.height for r in rows)),"white")
        y=0
        for row in rows:
            sheet.paste(row,(0,y)); y+=row.height
        sheet.save(out/filename)
    save_json(out/"comparison.json",dict(source_run=str(run.name),same_geometry_all_variants=True,
        patch_hash=digest(out/"authored_interior_patch.png"),
        compositor_code_hash=digest(Path(__file__).with_name("composite.py")),
        comparison_code_hash=digest(Path(__file__)),
        settings=dict(max_opacity=.85,feather_pixels=.7,lip_edge_fade_pixels=.65,
                      reveal="only excess aperture relative to source; preserve original rims"),
        results=records,appearance_status="PENDING USER REVIEW"))
    (out/"START_HERE.txt").write_text("""MOUTH INTERIOR COMPARISON

Open comparison_full.png first, then comparison_mouths_6x.png.
Rows: slight, wider. Columns: warp only / old flat fill / new textured reveal.
The same saved geometry and warped image are used in each column.
The 6x crops use nearest-neighbor enlargement to expose actual pixels, not invented detail.

The new treatment is a conservative authored recess only in the added aperture.
Its fixed patch borrows color and subtle texture from the original painted mouth,
with shaded upper/corner regions. It preserves the surrounding source mouth paint.
It does not recover anatomy or generate teeth, and is not an AI-generated patch.
For a completely closed source mouth, a separately authored patch would be needed;
this Vermeer experiment does not validate that case.

Please compare warp_only and textured_reveal at normal size first. Does the new
recess add useful depth, or do you still prefer the untouched warped texture?
Check for dark lines, damaged lips, an unnatural opening, or lost highlights.
Both methods remain candidates; no preference or appearance gate is assumed.

The old flat fill is kept as the rejected reference. Geometry metrics from the
source run remain unchanged. Alpha masks and comparison.json document the edits.

Artwork credit: Mauritshuis, The Hague. Source rights register accompanies archive.
""",encoding="utf-8")
    credits = Path("proposal_revision/credits/artwork_sources.txt")
    if credits.exists():
        (out/"artwork_sources.txt").write_bytes(credits.read_bytes())
    archive = out.parent.parent/(out.name+".zip")
    if archive.exists():
        raise FileExistsError(archive)
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
        for path in sorted(out.iterdir()):
            z.write(path,path.name)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
    print(json.dumps(dict(output=str(out),verified_archive=str(archive),bytes=archive.stat().st_size,
                          results=records),indent=2))


if __name__ == "__main__":
    main()
