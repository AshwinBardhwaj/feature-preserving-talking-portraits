import numpy as np
from pathlib import Path
from PIL import Image
from portraits.gallery import build_rig,targets_from_motion,motion,portrait_controls
from portraits.arap import Solver
from portraits.validation import geometry_metrics,passes_geometry
import json


def test_gallery_rig_tracks_opening_with_stationary_surroundings():
    root=Path('data/gallery/portraits_crop')
    p,t,c,a,s,r=build_rig(np.asarray(Image.open(root/'mona_lisa.png')),np.load(root/'mona_lisa_landmarks.npy'))
    times,y,_,_=motion('mona_lisa')
    targets,w,n=targets_from_motion(y,p[c[:32]],p[c[32:]])
    index=np.argmax(np.mean((targets[:,9:12]-targets[:,2:5])@n,axis=1))
    v,log=Solver(p,t,c,a,w,100).solve(targets[index])
    gates=json.loads(Path('runs/m1-vermeer-static-001/config.json').read_text())['gates']
    assert passes_geometry(geometry_metrics(p,t,v,c,a,targets[index],w,n,log),gates)
    np.testing.assert_allclose(v[a],p[a],atol=1e-12)


def test_archival_motion_requires_real_tracks_and_discloses_method():
    times,y,audio,meta=motion('eleanor')
    assert np.isfinite(y).all() and len(times)==len(y)
    assert 'video-guided' in meta['method']
    assert meta['speaker']=='Eleanor Roosevelt'
    assert audio.is_file()


def test_oblique_archival_jaw_does_not_cross_lower_lip():
    mesh=np.load('runs/gallery-001/jfk/mesh.npz')
    p,t,c,a=[mesh[k] for k in ['P','T','control_ids','anchor_ids']]
    _,y,_,_=motion('jfk')
    targets,w,n=targets_from_motion(y,p[c[:32]],p[c[32:]],jaw_mode='opening_coupled')
    solver=Solver(p,t,c,a,w,100)
    gates=json.loads(Path('runs/m1-vermeer-static-001/config.json').read_text())['gates']
    # Both intervals previously drove a side-jaw vertex through the lip.
    for frame in [60,64,137,140,146]:
        v,log=solver.solve(targets[frame])
        assert passes_geometry(geometry_metrics(p,t,v,c,a,targets[frame],w,n,log),gates)


def test_corrected_van_gogh_m_contour_remains_solvable():
    root=Path('data/gallery/portraits_crop')
    landmarks=np.load(root/'van_gogh_landmarks.npy')
    controls=portrait_controls('van_gogh',landmarks)
    # Two painted peaks with a central dip, below the moustache detection.
    assert controls[1,1]<controls[2,1] and controls[3,1]<controls[2,1]
    assert controls[0,1]>260 and controls[14,1]>controls[8:13,1].max()
    p,t,c,a,_,_=build_rig(np.asarray(Image.open(root/'van_gogh.png')),landmarks,controls)
    _,y,_,_=motion('van_gogh')
    targets,w,n=targets_from_motion(y,p[c[:32]],p[c[32:]])
    solver=Solver(p,t,c,a,w,100)
    gates=json.loads(Path('runs/m1-vermeer-static-001/config.json').read_text())['gates']
    for frame in [0,int(np.argmax(np.mean((targets[:,9:12]-targets[:,2:5])@n,axis=1)))]:
        v,log=solver.solve(targets[frame])
        assert passes_geometry(geometry_metrics(p,t,v,c,a,targets[frame],w,n,log),gates)
