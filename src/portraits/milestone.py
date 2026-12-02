"""M0/M1 acceptance evidence and a silent authored-timing motion review."""
import argparse
import csv
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import platform
import time
import zipfile

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .arap import Solver
from .composite import make_interior_patch, textured_interior
from .io import digest,save_json
from .poses import static_poses
from .validation import geometry_metrics,passes_geometry,validate_mask


def peak_memory_bytes():
    if os.name != "nt": return None
    class Counters(ctypes.Structure):
        _fields_=[("cb",wintypes.DWORD),("PageFaultCount",wintypes.DWORD)]+[(key,ctypes.c_size_t) for key in
            ["PeakWorkingSetSize","WorkingSetSize","QuotaPeakPagedPoolUsage","QuotaPagedPoolUsage",
             "QuotaPeakNonPagedPoolUsage","QuotaNonPagedPoolUsage","PagefileUsage","PeakPagefileUsage"]]
    counters=Counters(); counters.cb=ctypes.sizeof(counters)
    kernel=ctypes.WinDLL("kernel32",use_last_error=True)
    psapi=ctypes.WinDLL("psapi",use_last_error=True)
    kernel.GetCurrentProcess.restype=wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD]
    if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(),ctypes.byref(counters),counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return int(counters.PeakWorkingSetSize)


def schedule(poses):
    targets=[]; labels=[]
    # 100 measured frames of two closed/slight cycles, followed by wider review.
    for frame in range(100):
        blend=.5-.5*np.cos(2*np.pi*frame/50)
        targets.append((1-blend)*poses["closed"]+blend*poses["slight"])
        labels.append("closed - slight - closed")
    keys=[("closed",0),("slight",25),("slight",40),("wider",65),("wider",90),("slight",115),("closed",149)]
    for frame in range(150):
        index=next((i for i in range(len(keys)-1) if keys[i][1]<=frame<=keys[i+1][1]),len(keys)-2)
        first,start=keys[index]; second,end=keys[index+1]
        fraction=(frame-start)/(end-start)
        blend=.5-.5*np.cos(np.pi*fraction)
        targets.append((1-blend)*poses[first]+blend*poses[second])
        labels.append(first+" -> "+second)
    return np.asarray(targets),labels


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--static",type=Path,default=Path("runs/m1-vermeer-static-001"))
    parser.add_argument("--output",type=Path,default=Path("runs/m1-review-001"))
    args=parser.parse_args()
    out,source=args.output.resolve(),args.static.resolve()
    out.mkdir(parents=True,exist_ok=False); (out/"frames").mkdir()
    cv2.setNumThreads(1)
    manifest=json.loads((source/"run.json").read_text())
    cfg=manifest["config"]
    if cfg["compositor"]!="textured_reveal": raise ValueError("Selected interior required")
    mesh=np.load(source/"mesh.npz")
    p,t,c,a=[mesh[k] for k in ["P","T","control_ids","anchor_ids"]]
    image=np.array(Image.open(source/"neutral.png").convert("RGB"))
    poses,length,normal=static_poses(p[c])
    patch=make_interior_patch(image,p[c])
    targets,labels=schedule(poses)
    np.savez(out/"targets.npz",timestamps=np.arange(len(targets))/25,requested=targets)
    save_json(out/"config.json",cfg)
    start=time.perf_counter()
    solver=Solver(p,t,c,a,length,cfg["motion_weight"])
    factor_seconds=time.perf_counter()-start
    from .warp import inverse_warp
    # Ten actual solve/render warmups, discarded without advancing the measured sequence.
    for target in targets[:10]:
        v,_=solver.solve(target)
        warped,_,_=inverse_warp(image,p,v,t)
        textured_interior(warped,p[c],v[c],patch)
    video=cv2.VideoWriter(str(out/"motion_review.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),25,(960,560))
    if not video.isOpened(): raise RuntimeError("MP4 writer unavailable")
    rows=[]; logs=[]; vertices=[]; previous=p.copy()
    start_all=time.perf_counter()
    for frame,target in enumerate(targets):
        started=time.perf_counter()
        v,log=solver.solve(target,initial=previous)
        solve_seconds=time.perf_counter()-started
        start=time.perf_counter()
        warped,owner,_=inverse_warp(image,p,v,t)
        warp_seconds=time.perf_counter()-start
        closed=bool(np.allclose(target,poses["closed"],atol=1e-12,rtol=0))
        start=time.perf_counter()
        rendered,alpha=textured_interior(warped,p[c],v[c],patch,closed)
        composite_seconds=time.perf_counter()-start
        row=geometry_metrics(p,t,v,c,a,target,length,normal,log)
        row.update(validate_mask(alpha,v[c],closed))
        row.update(frame=frame,time_seconds=frame/25,closed_target=closed,uncovered_pixels=int(np.sum(owner<0)),
                   solve_seconds=solve_seconds,warp_seconds=warp_seconds,composite_seconds=composite_seconds,
                   render_seconds=solve_seconds+warp_seconds+composite_seconds)
        row["accepted"]=passes_geometry(row,cfg["gates"]) and row["mask_pass"] and row["uncovered_pixels"]==0
        if row["accepted"]: previous=v
        # Never replace a failed solve with a frozen frame without recording it.
        frame_image=Image.fromarray(rendered)
        frame_image.save(out/"frames"/f"{frame:04d}.png")
        panel=Image.new("RGB",(960,560),(245,245,242))
        panel.paste(frame_image,(0,30))
        crop=frame_image.crop((135,245,195,292)).resize((360,282),Image.Resampling.NEAREST)
        panel.paste(crop,(490,110))
        draw=ImageDraw.Draw(panel)
        draw.text((10,8),f"Vermeer arm A | {frame/25:.2f}s | {labels[frame]}",fill="black")
        draw.text((490,80),"6x mouth crop; original pixels enlarged",fill="black")
        draw.text((490,420),"Selected textured interior | silent authored timing",fill="black")
        draw.text((490,445),"Not speech synchronization. Visual review pending.",fill="black")
        draw.text((490,470),"Geometry / mask: "+("PASS" if row["accepted"] else "FAIL"),fill="black")
        encode_start=time.perf_counter()
        video.write(cv2.cvtColor(np.asarray(panel),cv2.COLOR_RGB2BGR))
        row["encode_seconds"]=time.perf_counter()-encode_start
        rows.append(row); logs.append(log); vertices.append(v)
    video.release()
    elapsed=time.perf_counter()-start_all
    capture=cv2.VideoCapture(str(out/"motion_review.mp4"))
    decoded=0
    fps=capture.get(cv2.CAP_PROP_FPS)
    while True:
        valid,frame=capture.read()
        if not valid: break
        if frame.shape[:2]!=(560,960): raise ValueError("Unexpected encoded dimensions")
        decoded+=1
    capture.release()
    np.save(out/"vertices.npy",np.asarray(vertices))
    save_json(out/"solver_logs.json",logs)
    with (out/"metrics.csv").open("w",newline="",encoding="utf-8") as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    static_checks={}
    for name in ["closed","slight","wider"]:
        v=np.load(source/f"{name}_vertices.npy")
        alpha=np.asarray(Image.open(source/f"{name}_mask.png"))/255
        log=json.loads((source/f"{name}_solver.json").read_text())
        item=geometry_metrics(p,t,v,c,a,poses[name],length,normal,log)
        item.update(validate_mask(alpha,v[c],name=="closed"))
        item["pass"]=passes_geometry(item,cfg["gates"],ratios=name!="closed") and item["mask_pass"]
        static_checks[name]=item
    values=np.array([r["render_seconds"] for r in rows])
    peak=peak_memory_bytes()
    gates=dict(static_geometry_tracking_and_masks=all(r["pass"] for r in static_checks.values()),
        all_250_frames_valid=all(r["accepted"] for r in rows),
        cycle_100_p95_under_2_seconds=bool(np.percentile(values[:100],95)<=2),
        iterations_at_most_30=max(r["iterations"] for r in rows)<=30,
        encoded_exactly_250_frames_25fps=decoded==250 and abs(fps-25)<1e-9,
        source_mesh_minimum_angle_at_least_15=manifest["neutral"]["mesh"]["min_angle_degrees"]>=15,
        neutral_numerical=manifest["neutral_numerical_pass"],
        neutral_runtime=manifest["neutral"]["neutral_seconds"]<=2,
        mesh_runtime=manifest["neutral"]["mesh_seconds"]<=10)
    report=dict(status="AUTOMATED_PASS_PENDING_HUMAN_REVIEW" if all(gates.values()) else "AUTOMATED_FAILURE",
        gates=gates,static_checks=static_checks,
        cycle_100=dict(p95_seconds=float(np.percentile(values[:100],95)),frames=100),
        preview_250=dict(p95_seconds=float(np.percentile(values,95)),mean_seconds=float(np.mean(values)),
            wall_seconds_including_png_video_and_diagnostics=elapsed,peak_process_working_set_bytes=peak,
            failures=sum(not r["accepted"] for r in rows),max_iterations=max(r["iterations"] for r in rows),
            max_tracking_rmse=max(r["tracking_rmse"] for r in rows),max_tracking_error=max(r["tracking_max"] for r in rows),
            min_determinant=min(r["min_determinant"] for r in rows),max_mask_outside_pixels=max(r["max_mask_outside_pixels"] for r in rows)),
        decoded_frames=decoded,fps=fps,source_run=source.name,
        factor_seconds=factor_seconds,warmup_frames=10,initialization="previous accepted frame; rest for first measured frame",
        timing_source="authored diagnostic poses; no audio, transcript, or alignment",threads={"opencv":1,"blas":"library default"},
        machine={"platform":platform.platform(),"processor":platform.processor(),"logical_cpus":os.cpu_count()},
        source_mesh_hash=digest(source/"mesh.npz"),source_annotation_hash=digest(source/"annotations.json"),
        targets_hash=digest(out/"targets.npz"),video_hash=digest(out/"motion_review.mp4"),
        code_hashes={str(path):digest(path) for path in sorted(Path("src/portraits").glob("*.py"))},
        review_required=["Confirm provisional lip/jaw landmarks and feature masks", "Check closed pose reads as closed",
            "Watch full cycle for detached/doubled lips, seams, pasted interior, torn texture and flicker"],
        note="User selected compositor previously; no motion or annotation approval is inferred. M2 is not claimed.")
    save_json(out/"gate_report.json",report)
    # Source-space annotation review without mesh clutter.
    annotations=json.loads((source/"annotations.json").read_text())
    affine=np.array(json.loads((source/"portrait.json").read_text())["source_to_working"])
    from .io import transform
    overlay=Image.fromarray(image); draw=ImageDraw.Draw(overlay)
    for label,polygon in annotations["masks"].items():
        points=transform(polygon,affine)
        draw.line([tuple(q) for q in [*points,points[0]]],fill=(40,210,160),width=2)
        draw.text(tuple(points[0]+[0,-12]),label,fill=(255,255,255))
    for index,(x,y) in enumerate(p[c]):
        draw.ellipse((x-2,y-2,x+2,y+2),fill=(255,90,50))
        if index>=14: draw.text((x+3,y),f"J{index-14}",fill="white")
    overlay.save(out/"annotations_for_review.png")
    for name in ["contact_sheet.png","lip_annotations.png","mesh_annotations.png","neutral.png","closed.png","slight.png","wider.png"]:
        (out/name).write_bytes((source/name).read_bytes())
    # Carry the previous selected render for evaluating the calibration change.
    compare=Image.new("RGB",(866,542),"white")
    for i,(path,label) in enumerate([(Path("runs/m0-m1-vermeer-A-004/wider.png"),"Previously selected: lambda=1000"),
                                    (source/"wider.png","Calibrated mesh and lambda=1")]):
        compare.paste(Image.open(path),(i*433,30))
        ImageDraw.Draw(compare).text((i*433+8,8),label,fill="black")
    compare.save(out/"calibration_appearance_comparison.png")
    (out/"START_HERE.txt").write_text("""M0/M1 REVIEW PACKAGE

1. Watch motion_review.mp4 all the way through (10 seconds, silent, 25 fps).
   First four seconds: closed/slight cycle. Then slight/wider/closed with holds.
   Left: actual 433x512 render. Right: a 6x pixel-enlarged mouth crop.
2. Check contact_sheet.png and closed.png: does the closed mouth read as closed?
3. Inspect annotations_for_review.png and lip_annotations.png. Confirm lip rims,
   four jaw controls and eye/nose/pearl mask placement, or identify corrections.
4. calibration_appearance_comparison.png shows the previous selected treatment
   beside the new calibrated result. The compositor is unchanged; mesh and motion
   weight were calibrated. Does it preserve the appearance you preferred?

Please report any detached/doubled lip, exposed seam, pasted interior, torn paint,
flicker or abrupt jump. A simple acceptance is enough if none is visible.

gate_report.json contains actual PASS/FAIL checks, static mask checks, 100-frame
performance and 250-frame measurements. metrics.csv includes every frame.
The preview is authored timing, NOT a speech clip or forced alignment output.
The closed pose retains a thin positive geometric lip strip; visual closure still
needs confirmation. No final M1 or annotation acceptance is inferred from code tests.

All prior runs and failed calibration candidates are preserved in the workspace.
Artwork: Girl with a Pearl Earring; credit Mauritshuis, The Hague.
""",encoding="utf-8")
    for origin,name in [(Path("proposal_revision/credits/artwork_sources.txt"),"artwork_sources.txt"),
                        Path("runs/m1-calibration-001/sweep.json") and (Path("runs/m1-calibration-001/sweep.json"),"calibration_sweep.json")]:
        (out/name).write_bytes(origin.read_bytes())
    archive=out.parent.parent/(out.name+".zip")
    if archive.exists(): raise FileExistsError(archive)
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
        for path in sorted(out.iterdir()):
            if path.is_file(): z.write(path,path.name)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
    print(json.dumps(dict(status=report["status"],gates=gates,preview=report["preview_250"],cycle=report["cycle_100"],
                         archive=str(archive),bytes=archive.stat().st_size),indent=2))


if __name__=="__main__": main()
