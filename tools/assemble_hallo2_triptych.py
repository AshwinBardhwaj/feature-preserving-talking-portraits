"""Assemble source / mesh / Hallo2 panels at the same timestamp after inference."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


def frame_at(path, seconds):
    capture=cv2.VideoCapture(str(path))
    if not capture.isOpened(): raise RuntimeError(f"Cannot open video: {path}")
    fps=capture.get(cv2.CAP_PROP_FPS)
    count=capture.get(cv2.CAP_PROP_FRAME_COUNT)
    if fps<=0 or count<1: raise ValueError(f"Invalid video stream: {path}")
    index=min(int(round(seconds*fps)),int(count)-1)
    capture.set(cv2.CAP_PROP_POS_FRAMES,index)
    ok,frame=capture.read();capture.release()
    if not ok: raise RuntimeError(f"Could not read frame {index} from {path}")
    return cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hallo-video",type=Path,required=True)
    p.add_argument("--mesh-video",type=Path,default=Path("runs/m2-female-head-002/vermeer_speech_head.mp4"))
    p.add_argument("--source",type=Path,default=Path("runs/hallo2-comparison-input-001/portrait.png"))
    p.add_argument("--time",type=float,default=3.0)
    p.add_argument("--output",type=Path,default=Path("runs/hallo2-comparison-result-001"))
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    source=Image.open(a.source).convert("RGB").resize((512,512),Image.Resampling.LANCZOS)
    mesh=frame_at(a.mesh_video,a.time)
    # Match the exact crop used to prepare Hallo2's square input.
    mesh=Image.fromarray(mesh).crop((105,75,325,295)).resize((512,512),Image.Resampling.LANCZOS)
    hallo=Image.fromarray(frame_at(a.hallo_video,a.time)).resize((512,512),Image.Resampling.LANCZOS)
    panel=Image.new("RGB",(1536,552),"white")
    for i,(label,image) in enumerate([("Source painting",source),("Mesh + ARAP",mesh),("Hallo2",hallo)]):
        panel.paste(image,(i*512,0));ImageDraw.Draw(panel).text((i*512+12,522),f"{label} | t={a.time:.2f}s",fill="black")
    panel.save(a.output/"triptych.png")
    (a.output/"comparison.json").write_text(json.dumps(dict(timestamp_seconds=a.time,
        source=str(a.source),mesh_video=str(a.mesh_video),hallo_video=str(a.hallo_video),
        interpretation="Visual comparison only. Do not claim brushstroke shearing without reviewing the panels and additional measurements."),indent=2),encoding="utf-8")
    print(a.output/"triptych.png")


if __name__=="__main__":main()
