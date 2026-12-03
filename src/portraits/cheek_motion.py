"""Video-guided cheek support from matching RAVDESS landmark recordings.

OpenFace 68-point tracks do not measure skin inside the cheeks. We derive
support motion by blending adjacent observed lip/jaw trajectories; disclose
this approximation instead of calling it measured cheek ground truth.
"""
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from .gallery import ART_CLIPS
from .video_motion import STABLE


CHEEK_IDS=[50,101,205,280,330,425]


def cheek_tracks(name,times,displacement_limit=.055):
    path=Path('data/motion/ravdess/prepared')/(ART_CLIPS[name]+'.npz')
    data=np.load(path);p=data['image_points'];tt=data['timestamps']
    if not np.isfinite(p).all():raise ValueError('Invalid facial tracks')
    reference=np.median(p[tt<.25],axis=0);center=reference[STABLE].mean(0);ref=reference[STABLE]-center
    aligned=[]
    for frame in p:
        origin=frame[STABLE].mean(0);observed=frame[STABLE]-origin
        u,s,vt=np.linalg.svd(observed.T@ref);sign=np.linalg.det(u@vt)
        rotation=u@np.diag([1,sign])@vt;scale=np.sum(s*[1,sign])/np.sum(observed**2)
        aligned.append((frame-origin)@rotation*scale+center)
    aligned=np.array(aligned);neutral=np.median(aligned[tt<.25],axis=0)
    tangent=neutral[54]-neutral[48];width=np.linalg.norm(tangent);tangent/=width
    basis=np.stack([tangent,[-tangent[1],tangent[0]]],axis=1)
    delta=(aligned-neutral)@basis/width
    # Three support sites per cheek, from upper to lower cheek. Motion near the
    # cheekbone is attenuated relative to the mouth-adjacent/buccal sites.
    left=.5*delta[:,4]+.5*delta[:,48];right=.5*delta[:,12]+.5*delta[:,54]
    tracks=np.stack([left*.25,left*.55,left*.85,right*.25,right*.55,right*.85],axis=1)
    tracks=gaussian_filter1d(tracks,.065/np.median(np.diff(tt)),axis=0,mode='nearest')
    if not np.isfinite(displacement_limit) or displacement_limit<=0:
        raise ValueError('Cheek displacement limit must be positive')
    norm=np.linalg.norm(tracks,axis=-1,keepdims=True);limit=float(displacement_limit)
    tracks*=limit*np.tanh(norm/limit)/np.maximum(norm,1e-12)
    sampled=np.column_stack([np.interp(times,tt,column) for column in tracks.reshape(len(tt),-1).T]).reshape(-1,6,2)
    return sampled,dict(source=str(path),method='stable-face-aligned OpenFace jaw/corner blend; inferred cheek support, not directly measured cheek skin',
        smoothing_ms=65,displacement_limit_mouth_width=limit,timing='existing corpus timestamps; independent AV offset not measured for these actors')
