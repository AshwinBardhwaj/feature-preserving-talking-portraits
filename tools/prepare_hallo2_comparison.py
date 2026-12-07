"""Prepare a matched square Vermeer image and the approved 6.53 s WAV for Hallo2."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import soundfile as sf
from PIL import Image

from portraits.io import digest, save_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image",type=Path,default=Path("runs/m1-vermeer-static-001/neutral.png"))
    parser.add_argument("--audio",type=Path,default=Path("data/audio/female_clip/corpus/clip02.wav"))
    parser.add_argument("--credits",type=Path,default=Path("data/audio/female_clip/CREDITS.txt"))
    parser.add_argument("--output",type=Path,default=Path("runs/hallo2-comparison-input-001"))
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    with Image.open(args.image) as im:
        source=im.convert("RGB")
        # Head-and-turban crop; square resize satisfies Hallo2's documented input layout.
        crop=(105,75,325,295)
        if crop[2]>source.width or crop[3]>source.height: raise ValueError("Crop exceeds source image")
        prepared=source.crop(crop).resize((512,512),Image.Resampling.LANCZOS)
        prepared.save(args.output/"portrait.png")
    shutil.copy2(args.audio,args.output/"driving_audio.wav")
    shutil.copy2(args.credits,args.output/"audio_credits.txt")
    report=dict(source_image=str(args.image),source_sha256=digest(args.image),crop_xyxy=crop,
        prepared_image="portrait.png",prepared_image_sha256=digest(args.output/"portrait.png"),
        audio_source=str(args.audio),audio_sha256=digest(args.audio),duration_seconds=sf.info(args.audio).duration,
        audio_file="driving_audio.wav",audio_credits="audio_credits.txt",
        comparison_mesh_video="runs/m2-female-head-002/vermeer_speech_head.mp4",
        notes="Same painting and audio intended for mesh/Hallo2 comparison. Hallo2 output not generated in this environment.")
    save_json(args.output/"input_manifest.json",report)
    print(json.dumps(report,indent=2))


if __name__=="__main__":main()
