import numpy as np
from portraits.articulation import extend_controls,articulation_poses
from portraits.align import speech_poses,generate_targets


def test_articulation_changes_width_and_upper_lower_relationships():
    c=np.array([[150,261],[154,262],[159,264],[164,266],[170,268],[176,270],[182,271],
                [151,264],[155,267],[160,270],[165,272],[171,273],[177,273],[182,272.5],
                [154,288],[170,299],[192,299],[215,289]],float)
    all_controls=extend_controls(c)
    poses,length,normal,_=articulation_poses(all_controls)
    def width(p): return np.linalg.norm((p[6]+p[13]-p[0]-p[7])/2)
    assert width(poses['rounded'])<.8*length
    assert width(poses['wide'])>1.1*length
    assert (poses['closed'][10]-poses['closed'][3])@normal < .03*length
    # F/V approximation keeps upper inner lip vertically stable; lower lip rises.
    np.testing.assert_allclose((poses['labiodental'][:7]-c[:7])@normal,0,atol=1e-12)
    assert (poses['labiodental'][10]-c[10])@normal<0
    np.testing.assert_array_equal(poses['neutral'],all_controls)
    speech,_,_=speech_poses(all_controls)
    for name in ['closed','open','wide','rounded','labiodental']:
        np.testing.assert_array_equal(speech[name],poses[name])
    arrays,closures=generate_targets([dict(start=0,end=.08,label='P'),dict(start=.08,end=.4,label='UW1')],all_controls,.4)
    np.testing.assert_array_equal(arrays['requested'][closures[0]['frame']],poses['closed'])
