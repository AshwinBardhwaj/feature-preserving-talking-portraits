import numpy as np
from portraits.smooth_motion import smooth_targets,motion_statistics
from portraits.align import generate_targets,speech_poses


def test_smoothing_reduces_jerk_and_keeps_short_bilabial():
    x=np.linspace(10,40,7)
    controls=np.vstack([np.column_stack((x,20+0*x)),np.column_stack((x,24+0*x)),[[10,30],[20,35],[30,35],[40,30]]])
    phones=[dict(start=0,end=.15,label='IY1'),dict(start=.15,end=.18,label='P'),
            dict(start=.18,end=.35,label='AA1'),dict(start=.35,end=.42,label='T'),
            dict(start=.42,end=.7,label='UW1'),dict(start=.7,end=1.,label='')]
    smoothed,closures=smooth_targets(phones,controls,1.,60)
    previous,_=generate_targets(phones,controls,1.,60)
    _,length,_=speech_poses(controls)
    assert len(smoothed['timestamps'])==60
    np.testing.assert_allclose(smoothed['weights'].sum(axis=1),1)
    assert np.min(smoothed['weights'])>=0 and np.max(smoothed['weights'])<=1
    assert closures[0]['full_closed_frames']
    closed=list(smoothed['pose_names']).index('closed')
    assert np.max(smoothed['weights'][:,closed])==1
    assert motion_statistics(smoothed['requested'],60,length)['jerk_rms']<motion_statistics(previous['requested'],60,length)['jerk_rms']
