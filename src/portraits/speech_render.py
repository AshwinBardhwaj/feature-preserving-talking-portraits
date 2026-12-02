"""Render a saved forced-alignment target sequence, mux audio, verify streams."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import time
import zipfile
import cv2
import numpy as np
from PIL import Image,ImageDraw
from .align import speech_poses
from .arap import Solver
from .composite import make_interior_patch,textured_interior,compressed_lip_contact
from .io import digest,save_json
from .milestone import peak_memory_bytes
from .validation import geometry_metrics,passes_geometry,validate_mask
from .warp import inverse_warp


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--alignment",type=Path,default=Path("data/audio/alignment"))
    parser.add_argument("--output",type=Path,default=Path("runs/m2-speaking-001"))
    parser.add_argument("--audio",type=Path,default=Path("data/audio/corpus/clip01.wav"))
    parser.add_argument("--mesh",type=Path,default=Path("runs/m1-vermeer-static-001/mesh.npz"))
    parser.add_argument("--audio-credits",type=Path,default=Path("data/audio/CREDITS.txt"))
    parser.add_argument("--model-provenance",type=Path,default=Path("data/audio/mfa_model_provenance.json"))
    args=parser.parse_args()
    out=args.output.resolve(); out.mkdir(parents=True,exist_ok=False); (out/"frames").mkdir()
    source=Path("runs/m1-vermeer-static-001")
    cfg=json.loads((source/"config.json").read_text()); timing=json.loads((args.alignment/"timing.json").read_text())
    fps=int(timing.get('fps',25))
    if fps<=0:raise ValueError('FPS must be positive')
    audio=args.audio.resolve()
    if digest(audio)!=timing["audio_sha256"]: raise ValueError("Audio differs from aligned source")
    if 'mesh_sha256' in timing and digest(args.mesh)!=timing['mesh_sha256']: raise ValueError('Targets belong to another mesh')
    mesh=np.load(args.mesh); p,t,c,a=[mesh[k] for k in ["P","T","control_ids","anchor_ids"]]
    targets=np.load(args.alignment/"targets.npz"); requested=targets["requested"]
    expected_frames=int(np.ceil(timing['duration_seconds']*fps-1e-9))
    if len(requested)!=expected_frames:raise ValueError('Target count differs from declared frame rate/duration')
    np.testing.assert_allclose(targets['timestamps'],(np.arange(expected_frames)+.5)/fps,atol=1e-9)
    image=np.array(Image.open(source/"neutral.png")); patch=make_interior_patch(image,p[c])
    poses,length,normal=speech_poses(p[c]); cv2.setNumThreads(1)
    solver=Solver(p,t,c,a,length,cfg["motion_weight"])
    writers=[cv2.VideoWriter(str(out/name),cv2.VideoWriter_fourcc(*"mp4v"),fps,size)
             for name,size in [("portrait_silent.mp4",(434,512)),("diagnostic_silent.mp4",(960,560))]]
    if not all(w.isOpened() for w in writers): raise RuntimeError("Video writer unavailable")
    previous=p.copy(); rows=[]; logs=[]; all_vertices=[]; start_all=time.perf_counter()
    for frame,target in enumerate(requested):
        timestamp=float(targets["timestamps"][frame]); index=int(targets["phone_ids"][frame])
        phone=timing["phones"][index]
        word=next((w["label"] for w in timing["words"] if w["start"]<=timestamp<w["end"]),"")
        start=time.perf_counter(); v,log=solver.solve(target,initial=previous)
        warped,owner,_=inverse_warp(image,p,v,t)
        closed=bool(np.allclose(target,poses["closed"],atol=1e-9,rtol=0))
        rendered,alpha=textured_interior(warped,p[c],v[c],patch,closed)
        contact_alpha=np.zeros(image.shape[:2])
        if len(c)==32:
            closed_weight=float(targets['weights'][frame,list(targets['pose_names']).index('closed')])
            # Fade cavity opacity continuously as closure dominates. Avoid an
            # abrupt compositor branch at the final fully closed frame.
            if timing.get('temporal_model'):
                alpha*=1-closed_weight
                rendered=np.round(warped.astype(float)+(rendered.astype(float)-warped)*(1-closed_weight)).astype(np.uint8)
            rendered,contact_alpha=compressed_lip_contact(rendered,v[c],closed_weight)
        elapsed=time.perf_counter()-start
        row=geometry_metrics(p,t,v,c,a,target,length,normal,log)
        row.update(validate_mask(alpha,v[c],closed))
        contact_checks=validate_mask(contact_alpha,v[c])
        row.update(contact_mask_pass=contact_checks['mask_pass'],contact_alpha_area=contact_checks['mask_area'])
        row.update(frame=frame,time_seconds=timestamp,phone=phone["label"],word=word,pose=phone["pose"],
                   closed_target=closed,render_seconds=elapsed,uncovered_pixels=int(np.sum(owner<0)))
        row["accepted"]=passes_geometry(row,cfg["gates"]) and row["mask_pass"] and row['contact_mask_pass'] and row["uncovered_pixels"]==0
        if row["accepted"]: previous=v
        im=Image.fromarray(rendered); im.save(out/"frames"/f"{frame:04d}.png")
        portrait=Image.new("RGB",(434,512)); portrait.paste(im,(0,0))
        panel=Image.new("RGB",(960,560),(245,245,242)); panel.paste(im,(0,30))
        panel.paste(im.crop((135,245,195,292)).resize((360,282),Image.Resampling.NEAREST),(490,100))
        draw=ImageDraw.Draw(panel)
        draw.text((10,8),f"MFA timing | {timestamp:.2f}s | {word}",fill="black")
        draw.text((490,70),"6x mouth crop (pixels enlarged)",fill="black")
        draw.text((490,410),f"Phone: {phone['label'] or 'silence'} | target: {phone['pose']}",fill="black")
        draw.text((490,440),"Geometry/mask: "+("PASS" if row["accepted"] else "FAIL"),fill="black")
        draw.text((490,470),"Alignment accuracy requires independent timing review.",fill="black")
        for writer,canvas in zip(writers,[portrait,panel]): writer.write(cv2.cvtColor(np.asarray(canvas),cv2.COLOR_RGB2BGR))
        rows.append(row); logs.append(log); all_vertices.append(v)
    for writer in writers: writer.release()
    render_wall=time.perf_counter()-start_all
    with (out/"metrics.csv").open("w",newline="",encoding="utf-8") as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    save_json(out/"solver_logs.json",logs); np.save(out/"vertices.npy",np.array(all_vertices))
    ffmpeg=Path(".tools/aligner/Library/bin/ffmpeg.exe").resolve()
    ffprobe=ffmpeg.with_name("ffprobe.exe")
    stream_reports={}
    for silent,name in [("portrait_silent.mp4","speaking_portrait.mp4"),("diagnostic_silent.mp4","speaking_diagnostic.mp4")]:
        command=[str(ffmpeg),"-nostdin","-y","-i",str(out/silent),"-i",str(audio),"-map","0:v:0","-map","1:a:0",
                 "-c:v","libx264","-crf","18","-pix_fmt","yuv420p","-c:a","aac","-b:a","192k","-movflags","+faststart",str(out/name)]
        result=subprocess.run(command,capture_output=True,text=True)
        (out/(name+".encode.log")).write_text(result.stderr,encoding="utf-8")
        if result.returncode: raise RuntimeError("Encoding failed: "+result.stderr[-1000:])
        probe=subprocess.run([str(ffprobe),"-v","error","-count_frames","-show_streams","-of","json",str(out/name)],capture_output=True,text=True,check=True)
        data=json.loads(probe.stdout); stream_reports[name]=data
        video=next(s for s in data["streams"] if s["codec_type"]=="video")
        sound=next(s for s in data["streams"] if s["codec_type"]=="audio")
        if int(video["nb_read_frames"])!=len(requested): raise ValueError("Encoded frame count mismatch")
        if abs(float(video["duration"])-float(sound["duration"]))>1/fps: raise ValueError("Audio/video duration mismatch")
        if abs(float(sound["duration"])-timing["duration_seconds"])>1/fps: raise ValueError("Encoded audio duration mismatch")
    save_json(out/"stream_verification.json",stream_reports)
    durations=np.array([r["render_seconds"] for r in rows])
    report=dict(status="RENDERED_REVIEW_REQUIRED",frames=len(rows),fps=fps,duration_seconds=timing["duration_seconds"],
        accepted_frames=sum(r["accepted"] for r in rows),failed_frames=[r["frame"] for r in rows if not r["accepted"]],
        min_determinant=min(r["min_determinant"] for r in rows),max_tracking_rmse=max(r["tracking_rmse"] for r in rows),
        max_tracking_error=max(r["tracking_max"] for r in rows),max_iterations=max(r["iterations"] for r in rows),
        render_wall_seconds=render_wall,render_p95_seconds=float(np.percentile(durations,95)),
        peak_process_working_set_bytes=peak_memory_bytes(),audio_video_duration_gate="PASS",frame_count_gate="PASS",
        audio_sha256=digest(audio),timing_sha256=digest(args.alignment/"timing.json"),targets_sha256=digest(args.alignment/"targets.npz"),
        source_mesh_sha256=digest(args.mesh),configuration=cfg,articulation_model=timing.get('articulation_model','inner_lips_v1'),
        code_hashes={str(path):digest(path) for path in sorted(Path("src/portraits").glob("*.py"))},
        alignment_accuracy=dict(median_absolute_error_ms=None,p95_absolute_error_ms=None,status="NOT_MEASURED",reason="No independent human timing marks"),
        visual_sync_review="PENDING",method="MFA phoneme timing; authored bounded pose blending; triangle ARAP; textured interior",
        no_silent_fallback=True,portrait_padding="One black column on right for even H.264 width; image is 433x512")
    save_json(out/"run.json",report)
    for name in ["timing.json","targets.npz",timing.get('raw_textgrid_file','clip01.TextGrid')]: (out/name).write_bytes((args.alignment/name).read_bytes())
    # Explicit blank reference sheet: MFA times are hypotheses, not ground truth.
    with (out/"timing_audit.csv").open("w",newline="",encoding="utf-8") as file:
        writer=csv.writer(file); writer.writerow(["word","mfa_start_seconds","human_start_seconds","human_uncertainty_ms","reviewer"])
        for word in timing["words"]:
            if word["label"]: writer.writerow([word["label"],word["start"],"","",""])
    (out/"START_HERE.txt").write_text(f"""SPEAKING PORTRAIT — AUDIO-ALIGNED RENDER

Play speaking_portrait.mp4: final portrait with the selected recording included.
Play speaking_diagnostic.mp4: the same animation/audio with enlarged mouth and
current aligned word/phone labels. The source audio is {timing['duration_seconds']:.3f} seconds at {fps} video fps.

MFA estimates word/phoneme intervals from the audio plus supplied transcript.
Our code maps ARPAbet sounds into authored poses and blends them into mesh targets.
The acoustic model is pretrained; no speech model was trained for this project.
The shared target file, raw TextGrid and timing JSON are included for reproducibility.

Review whether lip closures/openings match the sound and whether motion looks
natural without popping, flicker, doubled lips or a pasted interior.
timing_audit.csv has blank human reference columns for independent boundary review.
MFA output cannot validate its own timing accuracy. Timing-error gates remain
unmeasured until human marks are collected; visual review is also pending.

run.json and metrics.csv contain actual geometry and runtime results. Encoding
checks verify frame count and audio/video duration, not perceptual lip-sync.
No failed frames are silently replaced or removed.

Artwork: Mauritshuis, The Hague. Audio: LibriSpeech CC BY 4.0.
See audio_credits.txt for the reader, work and source/model attribution.
""",encoding="utf-8")
    (out/"audio_credits.txt").write_bytes(args.audio_credits.read_bytes())
    (out/"artwork_credits.txt").write_bytes(Path("proposal_revision/credits/artwork_sources.txt").read_bytes())
    model_credits=args.model_provenance
    if model_credits.exists(): (out/model_credits.name).write_bytes(model_credits.read_bytes())
    archive=out.parent.parent/(out.name+".zip")
    if archive.exists(): raise FileExistsError(archive)
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
        for path in sorted(out.iterdir()):
            if path.is_file() and path.name not in {"portrait_silent.mp4","diagnostic_silent.mp4"}: z.write(path,path.name)
    with zipfile.ZipFile(archive) as z: assert z.testzip() is None
    print(json.dumps(dict(archive=str(archive),bytes=archive.stat().st_size,report=report),indent=2))


if __name__=="__main__": main()
