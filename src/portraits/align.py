"""Strict import of MFA long TextGrid tiers and deterministic ARPAbet pose timing."""
import argparse
import json
import re
from pathlib import Path
import numpy as np
import soundfile as sf
from .io import digest,save_json
from .poses import static_poses


PHONE_GROUPS={
    "rest": {"", "sil", "sp", "<eps>"},
    "closed": {"B","P","M"},
    "open": {"AA","AE","AH","AW","AY"},
    "wide": {"EH","EY","IH","IY"},
    "rounded": {"AO","OW","OY","UH","UW","W"},
    "labiodental": {"F","V"},
    "consonant": {"CH","D","DH","ER","G","HH","JH","K","L","N","NG","R","S","SH","T","TH","Y","Z","ZH"},
}


def pose_for_phone(phone):
    base=re.sub(r"[012]$","",phone)
    for pose,phones in PHONE_GROUPS.items():
        if base in phones: return pose
    raise ValueError(f"Unmapped phone: {phone!r}")


def read_textgrid(path):
    text=Path(path).read_text(encoding="utf-8-sig")
    tiers={}
    pattern=r'intervals\s*\[\d+\]:\s*xmin\s*=\s*([\d.eE+-]+)\s*xmax\s*=\s*([\d.eE+-]+)\s*text\s*=\s*"((?:[^"]|"")*)"'
    for block in re.split(r"\bitem\s*\[\d+\]:",text)[1:]:
        name=re.search(r'name\s*=\s*"([^"]+)"',block)
        if name:
            tiers[name[1]]=[dict(start=float(a),end=float(b),label=c.replace('""','"'))
                           for a,b,c in re.findall(pattern,block)]
    if not tiers: raise ValueError("Expected long-format interval TextGrid")
    return tiers


def validate_intervals(intervals,duration,fill_gaps=False):
    result=[]; end=0.
    for interval in intervals:
        a,b=interval["start"],interval["end"]
        if not np.isfinite([a,b]).all() or a < end-1e-6 or b<=a or a<0 or b>duration+1e-5:
            raise ValueError("Invalid, overlapping or out-of-order interval")
        if fill_gaps and a>end+1e-6: result.append(dict(start=end,end=a,label=""))
        result.append(dict(interval)); end=b
    if fill_gaps and end<duration-1e-6: result.append(dict(start=end,end=duration,label=""))
    return result


def speech_poses(controls):
    if len(controls)==32:
        from .articulation import articulation_poses
        authored,length,normal,_=articulation_poses(controls)
        poses={name:authored[name] for name in ['closed','open','wide','rounded','labiodental']}
        poses['rest']=.75*authored['closed']+.25*authored['neutral']
        poses['consonant']=.5*authored['closed']+.5*authored['wide']
        return poses,length,normal
    static,length,normal=static_poses(controls)
    closed,slight,wider=static["closed"],static["slight"],static["wider"]
    poses=dict(rest=.75*closed+.25*static["neutral"],closed=closed,open=wider,
               wide=slight.copy(),rounded=.6*slight+.4*wider,
               labiodental=.8*closed+.2*slight,consonant=.5*closed+.5*slight)
    left=(controls[0]+controls[7])/2; right=(controls[6]+controls[13])/2
    tangent=(right-left)/np.linalg.norm(right-left); middle=(left+right)/2
    for name,scale in [("wide",1.04),("rounded",.93)]:
        projected=(poses[name][:14]-middle)@tangent
        poses[name][:14]+=(scale-1)*projected[:,None]*tangent
    return poses,length,normal


def generate_targets(intervals,controls,duration,fps=25,preserve_closures=True):
    poses,length,normal=speech_poses(controls)
    names=list(poses)
    sequence=[pose_for_phone(i["label"]) for i in intervals]
    timestamps=(np.arange(int(np.ceil(duration*fps-1e-9)))+.5)/fps
    weights=np.zeros((len(timestamps),len(names)))
    endtimes=np.array([i["end"] for i in intervals])
    phone_ids=np.minimum(np.searchsorted(endtimes,timestamps,side="right"),len(intervals)-1)
    for frame,(time,index) in enumerate(zip(timestamps,phone_ids)):
        weights[frame,names.index(sequence[index])]=1
        # Symmetric 40 ms transition, shortened for short phones. Bounded cosine blend.
        for boundary in [index,index+1]:
            if not 0<boundary<len(intervals): continue
            prev,current=intervals[boundary-1],intervals[boundary]
            half=min(.02,(prev["end"]-prev["start"])/4,(current["end"]-current["start"])/4)
            center=current["start"]
            if half>0 and center-half<=time<=center+half:
                fraction=.5-.5*np.cos(np.pi*(time-center+half)/(2*half))
                weights[frame]=0
                weights[frame,names.index(sequence[boundary-1])]+=1-fraction
                weights[frame,names.index(sequence[boundary])]+=fraction
    closures=[]
    # Preserve at least one closed target for each bilabial, with quantization disclosed.
    if preserve_closures:
        for index,(interval,name) in enumerate(zip(intervals,sequence)):
            if name!="closed": continue
            center=(interval["start"]+interval["end"])/2
            frame=int(np.argmin(abs(timestamps-center)))
            weights[frame]=0; weights[frame,names.index("closed")]=1
            closures.append(dict(phone=interval["label"],phone_index=index,frame=frame,
                                 midpoint=center,frame_center=float(timestamps[frame]),
                                 quantization_error_seconds=float(timestamps[frame]-center)))
    targets=np.einsum("fp,pcd->fcd",weights,np.array([poses[n] for n in names]))
    return dict(timestamps=timestamps,requested=targets,weights=weights,pose_names=np.array(names),phone_ids=phone_ids),closures


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("textgrid",type=Path)
    parser.add_argument("--output",type=Path,default=Path("data/audio/alignment"))
    parser.add_argument("--audio",type=Path,default=Path("data/audio/corpus/clip01.wav"))
    parser.add_argument("--mesh",type=Path,default=Path("runs/m1-vermeer-static-001/mesh.npz"))
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    audio=args.audio; lab=audio.with_suffix(".lab")
    info=sf.info(audio); duration=info.duration
    tiers=read_textgrid(args.textgrid)
    words=next((v for k,v in tiers.items() if k.endswith("words")),None)
    phones=next((v for k,v in tiers.items() if k.endswith("phones")),None)
    if words is None or phones is None: raise ValueError("Missing word or phone tier")
    words=validate_intervals(words,duration)
    for word in words:
        if word["label"]=="<eps>":
            word["source_label"]="<eps>"
            word["label"]=""
    phones=validate_intervals(phones,duration,fill_gaps=True)
    actual=" ".join(i["label"].upper() for i in words if i["label"])
    if actual != lab.read_text().strip().upper(): raise ValueError(f"Aligned transcript mismatch: {actual}")
    for phone in phones: phone["pose"]=pose_for_phone(phone["label"])
    mesh=np.load(args.mesh)
    arrays,closures=generate_targets(phones,mesh["P"][mesh["control_ids"]],duration)
    np.savez(args.output/"targets.npz",**arrays)
    save_json(args.output/"timing.json",dict(source="mfa",raw_textgrid_sha256=digest(args.textgrid),
        audio_sha256=digest(audio),transcript_sha256=digest(lab),duration_seconds=duration,time_origin_seconds=0,
        audio_path=str(audio),mesh_path=str(args.mesh),mesh_sha256=digest(args.mesh),
        articulation_model='inner_outer_lips_v2' if len(mesh['control_ids'])==32 else 'inner_lips_v1',
        raw_textgrid_file=audio.stem+'.TextGrid',
        acoustic_model="english_us_arpa",dictionary="english_us_arpa",phones=phones,words=words,
        manual_corrections=[],transition_seconds=.04,anticipation_seconds=0,frame_sampling="frame centers at 25 fps",
        closures=closures,human_boundary_reference=None,timing_accuracy_status="NOT_MEASURED: requires independent human boundary marks",
        mapping={k:sorted(v) for k,v in PHONE_GROUPS.items()}))
    (args.output/(audio.stem+'.TextGrid')).write_bytes(args.textgrid.read_bytes())
    print(json.dumps(dict(phones=len(phones),words=len([w for w in words if w["label"]]),frames=len(arrays["timestamps"]),closures=closures),indent=2))


if __name__=="__main__": main()
