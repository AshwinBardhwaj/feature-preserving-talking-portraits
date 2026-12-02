import argparse
import csv
import importlib.metadata
import json
import os
import platform
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .annotations import load_or_seed
from .arap import Solver, rotations
from .composite import mouth_composite, make_interior_patch, textured_interior
from .io import prepare, save_json, digest, transform
from .mesh import build_mesh, quality, edge_matrices, validate_connectivity
from .poses import static_poses
from .warp import inverse_warp


def main():
    parser = argparse.ArgumentParser(description="Reproducible M0/M1 static development prototype")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--config", type=Path, default=Path("configs/prototype.json"))
    parser.add_argument("--run-id", default="m0-m1-vermeer-A")
    args = parser.parse_args()
    root = args.root.resolve()
    cfg_path = args.config if args.config.is_absolute() else root/args.config
    cfg = json.loads(cfg_path.read_text())
    compositor = cfg.get("compositor", "flat_fill")
    if compositor not in {"flat_fill", "textured_reveal"}:
        raise ValueError(f"Unknown compositor: {compositor}")
    if cfg["long_edge"] != 512:
        raise ValueError("Prototype inspection crops are calibrated at 512; other resolutions not validated")
    if cfg["gamma"] != 1:
        raise ValueError("This development command implements arm A only")
    out = root/"runs"/args.run_id
    if out.exists():
        raise FileExistsError(f"Preserving existing run: {out}. Choose a new --run-id.")
    out.mkdir(parents=True)
    cv2.setNumThreads(1)
    image, meta = prepare(root, cfg["long_edge"])
    ann_path = root/"data/annotations/girl_pearl.json"
    annotations, controls, masks = load_or_seed(ann_path, meta)
    patch = make_interior_patch(image, controls) if compositor == "textured_reveal" else None
    if patch is not None:
        Image.fromarray(patch).save(out/"authored_interior_patch.png")
    poses, length, normal = static_poses(controls)
    h, w = image.shape[:2]
    started = time.perf_counter()
    p, t, control_ids, anchors = build_mesh(w, h, controls, cfg["grid_spacing"],cfg.get("refine_mesh",False))
    mesh_seconds = time.perf_counter()-started
    q = quality(p, t)
    q.update(validate_connectivity(p,t))
    np.savez(out/"mesh.npz", P=p, P_original=transform(p, np.linalg.inv(meta["source_to_working"])),
             T=t, control_ids=control_ids, anchor_ids=anchors, source_areas=np.linalg.det(edge_matrices(p,t))/2)
    np.savez(out/"targets.npz", names=np.array(list(poses)), requested=np.array(list(poses.values())))
    save_json(out/"annotations.json", annotations)
    save_json(out/"portrait.json", meta)
    save_json(out/"config.json", cfg)
    save_json(out/"poses.json", {"normalization": "rest mouth width", "rest_width": length,
              "poses": {k: ((v-controls)/length).tolist() for k,v in poses.items()}})
    overlay = Image.fromarray(image)
    draw = ImageDraw.Draw(overlay)
    for tri in t:
        draw.line([tuple(p[i]) for i in [*tri, tri[0]]], fill=(60, 145, 165), width=1)
    for poly in masks.values():
        draw.line([tuple(x) for x in [*poly, poly[0]]], fill=(90, 200, 110), width=2)
    for i, (x,y) in enumerate(controls):
        draw.ellipse((x-2,y-2,x+2,y+2), fill=(255, 90, 60))
    overlay.save(out/"mesh_annotations.png")
    lip_overlay = Image.fromarray(image)
    draw = ImageDraw.Draw(lip_overlay)
    for ids, color in [(range(7),(60,220,250)),(range(7,14),(255,120,60))]:
        draw.line([tuple(controls[i]) for i in ids], fill=color, width=1)
    lip_overlay.crop((135,245,195,310)).resize((480,520)).save(out/"lip_annotations.png")
    started = time.perf_counter()
    neutral, owner, maps = inverse_warp(image, p, p, t)
    neutral_seconds = time.perf_counter()-started
    diff = np.abs(neutral.astype(float)-image)/255
    roundtrip = transform(transform(controls, np.linalg.inv(meta["source_to_working"])), meta["source_to_working"])
    m0 = dict(neutral_mae=float(diff.mean()), neutral_bad_fraction=float(np.mean(np.max(diff[1:-1,1:-1],axis=2)>3/255)),
              uncovered_pixels=int(np.sum(owner<0)), point_roundtrip_max=float(np.max(np.linalg.norm(roundtrip-controls,axis=1))),
              neutral_seconds=neutral_seconds, mesh_seconds=mesh_seconds, mesh=q)
    Image.fromarray(neutral).save(out/"neutral.png")
    Image.fromarray((owner<0).astype(np.uint8)*255).save(out/"uncovered.png")
    np.save(out/"triangle_owner.npy", owner)
    started = time.perf_counter()
    solver = Solver(p,t,control_ids,anchors,length,cfg["motion_weight"])
    factor_seconds = time.perf_counter()-started
    rows, panels = [], []
    for name, targets in poses.items():
        started = time.perf_counter()
        if name == "neutral":
            solved, log = p.copy(), dict(status="identity_diagnostic",iterations=0,linear_residual=0.,rejected_candidates=0,energy=[])
        else:
            solved, log = solver.solve(targets,cfg["max_iterations"])
        solve_seconds = time.perf_counter()-started
        started = time.perf_counter()
        warped, coverage, _ = inverse_warp(image,p,solved,t)
        if name == "neutral":
            rendered, alpha = warped, np.zeros((h,w))
        elif compositor == "textured_reveal":
            rendered, alpha = textured_interior(warped,controls,solved[control_ids],patch,name=="closed")
        else:
            rendered, alpha = mouth_composite(warped,solved[control_ids],name=="closed")
        warp_seconds = time.perf_counter()-started
        f = edge_matrices(solved,t) @ np.linalg.inv(edge_matrices(p,t))
        determinants = np.linalg.det(f)
        error = np.linalg.norm(solved[control_ids]-targets,axis=1)/length
        aperture_target = float(np.dot(targets[10]-targets[3],normal))
        aperture = float(np.dot(solved[10]-solved[3],normal))
        jaw_target = float(np.mean((targets[14:]-controls[14:]) @ normal))
        jaw_solved = float(np.mean((solved[14:18]-controls[14:]) @ normal))
        distortion = np.sum((f-rotations(f))**2,axis=(1,2))/2
        row = dict(pose=name,arm="A",tracking_rmse=float(np.sqrt(np.mean(error**2))),tracking_max=float(error.max()),
                min_determinant=float(determinants.min()),foldovers=int(np.sum(determinants<=0)),
                anchor_error=float(np.max(np.linalg.norm(solved[anchors]-p[anchors],axis=1))),
                aperture_ratio=aperture/aperture_target if abs(aperture_target)>1e-8 else None,
                jaw_ratio=jaw_solved/jaw_target if abs(jaw_target)>1e-8 else None,
                closure_absolute_gap=abs(aperture) if name=="closed" else None,
                distortion_rms=float(np.sqrt(np.sum(solver.a*distortion))),
                uncovered_pixels=int(np.sum(coverage<0)), mask_area=float(alpha.sum()),
                solve_seconds=solve_seconds,warp_composite_seconds=warp_seconds,
                iterations=log["iterations"],linear_residual=log["linear_residual"],solver_status=log["status"])
        gates = cfg["gates"]
        row["geometry_tracking_pass"] = bool(np.isfinite(solved).all() and row["tracking_rmse"]<=gates["tracking_rmse_normalized"]
              and row["tracking_max"]<=gates["tracking_max_normalized"] and row["min_determinant"]>gates["min_determinant"]
              and row["anchor_error"]<=gates["anchor_error"] and row["linear_residual"]<=gates["linear_residual"]
              and row["uncovered_pixels"]==0 and log["status"]!="line_search_failed")
        rows.append(row)
        save_json(out/f"{name}_solver.json",log)
        np.save(out/f"{name}_vertices.npy",solved)
        Image.fromarray(rendered).save(out/f"{name}.png")
        Image.fromarray(warped).save(out/f"{name}_warp.png")
        Image.fromarray(np.round(alpha*255).astype(np.uint8)).save(out/f"{name}_mask.png")
        panel = Image.new("RGB",(w,h+180),"white")
        panel.paste(Image.fromarray(rendered),(0,25))
        panel.paste(Image.fromarray(rendered).crop((135,245,195,292)).resize((180,141)),(0,h+30))
        ImageDraw.Draw(panel).text((8,6),f"A: {name} (provisional)",fill="black")
        panels.append(panel)
    sheet = Image.new("RGB",(w*len(panels),h+180),"white")
    for i,panel in enumerate(panels):
        sheet.paste(panel,(i*w,0))
    sheet.save(out/"contact_sheet.png")
    with (out/"metrics.csv").open("w",newline="",encoding="utf-8") as file:
        writer = csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    g = cfg["gates"]
    neutral_pass = (m0["neutral_mae"]<=g["neutral_mae"] and m0["neutral_bad_fraction"]<g["neutral_bad_fraction"]
                    and m0["uncovered_pixels"]==0 and m0["point_roundtrip_max"]<.1)
    save_json(out/"run.json",dict(arm="A",run_id=args.run_id,config=cfg,neutral=m0,
              neutral_numerical_pass=neutral_pass,annotation_review="PENDING HUMAN REVIEW",
              m0_status="PARTIAL: numerical checks recorded; annotation review and full test log required",
              m1_status="PARTIAL: compositor preference recorded separately; full acceptance checklist pending",
              compositor=compositor,
              interior_patch_hash=digest(out/"authored_interior_patch.png") if patch is not None else None,
              hardware=dict(platform=platform.platform(),processor=platform.processor(),logical_cpus=os.cpu_count()),
              threads={"opencv":1,"blas":"library default; not controlled"},factorization_seconds=factor_seconds,
              dependencies={n:importlib.metadata.version(n) for n in ["numpy","scipy","pillow","opencv-python-headless"]},
              source_hash=meta["source_hash"],annotation_hash=digest(out/"annotations.json"),
              mesh_hash=digest(out/"mesh.npz"),target_hash=digest(out/"targets.npz"),
              code_hashes={str(p.relative_to(root)):digest(p) for p in sorted((root/"src/portraits").glob("*.py"))},
              metrics=rows))
    print(json.dumps({"output":str(out),"neutral":m0,"poses":rows},indent=2))


if __name__ == "__main__":
    main()
