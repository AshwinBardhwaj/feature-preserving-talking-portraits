import numpy as np
from portraits.composite import make_interior_patch, textured_interior, compressed_lip_contact


def fixture():
    x=np.linspace(8,40,7)
    upper=np.column_stack((x,np.full(7,20.)))
    lower=np.column_stack((x,np.full(7,24.)))
    controls=np.vstack((upper,lower))
    yy,xx=np.mgrid[:48,:48]
    image=np.stack((100+xx,70+yy,50+xx//2),axis=-1).astype(np.uint8)
    return image,controls


def test_neutral_and_closed_preserve_original():
    image,controls=fixture()
    patch=make_interior_patch(image,controls)
    for closed in [False,True]:
        result,alpha=textured_interior(image,controls,controls,patch,closed)
        np.testing.assert_array_equal(result,image)
        assert not alpha.any()


def test_only_added_aperture_changes_and_rims_are_preserved():
    image,controls=fixture()
    solved=controls.copy(); solved[7:,1]+=4
    patch=make_interior_patch(image,controls)
    result,alpha=textured_interior(image,controls,solved,patch)
    assert np.any(result!=image)
    np.testing.assert_array_equal(result[alpha==0],image[alpha==0])
    assert np.all(alpha[:21]==0) and np.all(alpha[28:]==0)
    assert alpha.min()>=0 and alpha.max()<=.85
    result2,alpha2=textured_interior(image,controls,solved,patch)
    np.testing.assert_array_equal(result,result2)
    np.testing.assert_array_equal(alpha,alpha2)


def test_contact_blend_has_no_effect_at_zero_and_preserves_exterior():
    image,controls=fixture()
    neutral,alpha=compressed_lip_contact(image,controls,0)
    np.testing.assert_array_equal(neutral,image)
    assert not alpha.any()
    output,alpha=compressed_lip_contact(image,controls,1)
    np.testing.assert_array_equal(output[alpha==0],image[alpha==0])
    assert not alpha[:21].any() and not alpha[24:].any()
