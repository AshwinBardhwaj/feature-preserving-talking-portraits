import numpy as np
from portraits.cheek_motion import cheek_tracks,CHEEK_IDS
from portraits.gallery import ART_CLIPS,motion,portrait_controls,build_rig
from pathlib import Path
from PIL import Image


def test_cheek_motion_is_bounded_reproducible_and_discloses_inference():
    times,_,_,_=motion('van_gogh')
    displacement,meta=cheek_tracks('van_gogh',times)
    assert displacement.shape==(len(times),6,2)
    assert np.isfinite(displacement).all()
    assert np.linalg.norm(displacement,axis=-1).max()<=.055
    assert np.linalg.norm(np.diff(displacement,axis=0),axis=-1).max()<.02
    np.testing.assert_array_equal(displacement,cheek_tracks('van_gogh',times)[0])
    assert 'not directly measured' in meta['method']


def test_expanded_rig_keeps_eyes_and_distant_neck_outside_motion():
    root=Path('data/gallery/portraits_crop')
    for name in ART_CLIPS:
        image=np.asarray(Image.open(root/(name+'.png')));landmarks=np.load(root/(name+'_landmarks.npy'))
        p,t,c,a,stationary,region=build_rig(image,landmarks,portrait_controls(name,landmarks),landmarks[CHEEK_IDS,:2])
        assert not np.intersect1d(c,a).size
        assert len(c)==44
        import cv2
        for point in landmarks[[33,133,362,263],:2]:
            assert cv2.pointPolygonTest(region,tuple(map(float,point)),False)<0
        assert cv2.pointPolygonTest(region,(224.,440.),False)<0
