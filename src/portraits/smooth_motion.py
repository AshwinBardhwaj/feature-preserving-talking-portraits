"""Continuous coarticulation in pose-weight space with smooth bilabial holds."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from .align import pose_for_phone,speech_poses,generate_targets
from .io import save_json,digest


def smootherstep(x):
    x=np.clip(x,0,1)
    return x*x*x*(x*(x*6-15)+10)


def smooth_targets(intervals,controls,duration,fps=60,sigma_seconds=.045):
    poses,length,_=speech_poses(controls);names=list(poses)
    # Work at 1 kHz independently of output frame rate; never smooth image frames.
    rate=1000
    grid=np.arange(int(np.ceil(duration*rate))+1)/rate
    ends=np.array([p['end'] for p in intervals]);centers=np.array([(p['start']+p['end'])/2 for p in intervals])
    classes=[pose_for_phone(p['label']) for p in intervals]
    active=np.minimum(np.searchsorted(ends,grid,side='right'),len(intervals)-1)
    raw=np.zeros((len(grid),len(names)))
    for idx,name in enumerate(classes):
        selected=active==idx
        if name!='consonant':raw[selected,names.index(name)]=1;continue
        # Most tongue consonants need not drive a fresh jaw closure. Retain the
        # surrounding vowel gesture, while keeping a smaller consonant component.
        candidates=[j for j in range(len(intervals)) if classes[j] in {'open','wide','rounded'} and abs(centers[j]-centers[idx])<=.20]
        if not candidates:raw[selected,names.index(name)]=1;continue
        raw[selected,names.index(name)]=.25
        influence=1/np.maximum(abs(centers[candidates]-centers[idx]),.02)
        influence/=influence.sum()
        for j,w in zip(candidates,influence):raw[selected,names.index(classes[j])]+=.75*w
    weights=gaussian_filter1d(raw,sigma_seconds*rate,axis=0,mode='nearest',truncate=3)
    timestamps=(np.arange(int(np.ceil(duration*fps-1e-9)))+.5)/fps
    sampled=np.column_stack([np.interp(timestamps,grid,weights[:,j]) for j in range(len(names))])
    closures=[]
    envelopes=[]
    for idx,name in enumerate(classes):
        if name!='closed':continue
        interval=intervals[idx];center=centers[idx]
        plateau=max(1/fps,min(.035,(interval['end']-interval['start'])*.4))
        left,right=center-plateau/2,center+plateau/2
        attack,release=.070,.085
        envelope=smootherstep((timestamps-(left-attack))/attack)*(1-smootherstep((timestamps-right)/release))
        envelopes.append(envelope)
        closures.append(dict(phone=interval['label'],phone_index=idx,midpoint=float(center),
            hold_start=float(left),hold_end=float(right),attack_seconds=attack,release_seconds=release,
            full_closed_frames=np.where(envelope>=1-1e-9)[0].tolist()))
    closure=np.max(envelopes,axis=0) if envelopes else np.zeros(len(timestamps))
    sampled*=1-closure[:,None];sampled[:,names.index('closed')]+=closure
    sampled=np.maximum(sampled,0);sampled/=sampled.sum(axis=1)[:,None]
    targets=np.einsum('fp,pcd->fcd',sampled,np.array([poses[n] for n in names]))
    ids=np.minimum(np.searchsorted(ends,timestamps,side='right'),len(intervals)-1)
    arrays=dict(timestamps=timestamps,requested=targets,weights=sampled,pose_names=np.array(names),phone_ids=ids)
    return arrays,closures


def motion_statistics(targets,fps,length):
    velocity=np.diff(targets,axis=0)*fps/length
    acceleration=np.diff(velocity,axis=0)*fps
    jerk=np.diff(acceleration,axis=0)*fps
    return dict(velocity_rms=float(np.sqrt(np.mean(velocity**2))),peak_velocity=float(np.linalg.norm(velocity,axis=2).max()),
        acceleration_rms=float(np.sqrt(np.mean(acceleration**2))),jerk_rms=float(np.sqrt(np.mean(jerk**2))),
        largest_frame_step_normalized=float(np.linalg.norm(np.diff(targets,axis=0),axis=2).max()/length))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--alignment',type=Path,default=Path('data/audio/female_clip/alignment'))
    parser.add_argument('--output',type=Path,default=Path('data/audio/female_clip/alignment-smooth-001'))
    parser.add_argument('--fps',type=int,default=60)
    args=parser.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=False)
    timing=json.loads((args.alignment/'timing.json').read_text())
    mesh=np.load(timing['mesh_path']);controls=mesh['P'][mesh['control_ids']]
    if digest(timing['mesh_path'])!=timing['mesh_sha256']:raise ValueError('Mesh mismatch')
    arrays,closures=smooth_targets(timing['phones'],controls,timing['duration_seconds'],args.fps)
    reference,_=generate_targets(timing['phones'],controls,timing['duration_seconds'],args.fps)
    _,length,_=speech_poses(controls)
    old_stats=motion_statistics(reference['requested'],args.fps,length)
    new_stats=motion_statistics(arrays['requested'],args.fps,length)
    if not all(c['full_closed_frames'] for c in closures):raise ValueError('A bilabial hold was lost')
    np.savez(out/'targets.npz',**arrays)
    timing.update(fps=args.fps,frame_sampling=f'frame centers at {args.fps} fps',closures=closures,
        temporal_model='contextual_pose_weights_gaussian45ms_bilabial_C2_envelopes',
        smoothing=dict(grid_hz=1000,sigma_seconds=.045,kernel_support_seconds=.135,
            consonant_weight=.25,vowel_context_weight=.75,context_radius_seconds=.20,
            closure_attack_seconds=.070,closure_release_seconds=.085,phase='symmetric offline smoothing; no global audio offset',
            note='Pose influence overlaps acoustic boundaries intentionally; visual timing must be reviewed'),
        transition_seconds=None,source_timing_hash=digest(args.alignment/'timing.json'))
    save_json(out/'timing.json',timing)
    (out/timing['raw_textgrid_file']).write_bytes((args.alignment/timing['raw_textgrid_file']).read_bytes())
    comparison=dict(comparison_rate_fps=args.fps,baseline=old_stats,smoothed=new_stats,
        jerk_rms_reduction_fraction=1-new_stats['jerk_rms']/old_stats['jerk_rms'],
        acceleration_rms_reduction_fraction=1-new_stats['acceleration_rms']/old_stats['acceleration_rms'],
        closure_count=len(closures),all_closures_retained=True,
        note='Both target schedules sampled at same fps. These measure motion smoothness, not naturalness or accurate lip-sync.')
    save_json(out/'smoothing_comparison.json',comparison)
    print(json.dumps(dict(frames=len(arrays['timestamps']),comparison=comparison),indent=2))


if __name__=='__main__':main()
