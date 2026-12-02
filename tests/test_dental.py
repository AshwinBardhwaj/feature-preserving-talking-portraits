import numpy as np
from portraits.dental import fit_dental_model,render_dental_interior
from portraits.validation import validate_mask


def fixture():
    x=np.linspace(20,100,7);profile=np.sin(np.linspace(0,np.pi,7))
    controls=np.vstack([np.column_stack((x,50-profile)),np.column_stack((x,51+profile)),
                        [[30,90],[50,95],[70,95],[90,90]]]).astype(float)
    image=np.full((120,120,3),[150,110,75],dtype=np.uint8)
    return image,controls


def test_teeth_are_deterministic_and_strictly_occluded():
    image,p=fixture();model=fit_dental_model(image,p)
    opened=p.copy();opened[:7,1]-=6;opened[7:14,1]+=14
    result,alpha,teeth=render_dental_interior(image,opened,model)
    assert teeth.sum()>0 and validate_mask(alpha,opened)['mask_pass']
    np.testing.assert_array_equal(result[alpha==0],image[alpha==0])
    np.testing.assert_array_equal(result,render_dental_interior(image,opened,model)[0])
    closed,a,t=render_dental_interior(image,opened,model,1)
    np.testing.assert_array_equal(closed,image)
    assert a.sum()==t.sum()==0


def test_upper_teeth_stay_fixed_when_lips_move_and_lower_teeth_follow_jaw():
    image,p=fixture();model=fit_dental_model(image,p)
    a=p.copy();a[:7,1]-=15;a[7:14,1]+=35
    b=a.copy();b[:7,1]-=3;b[7:14,1]+=3;b[14:,1]+=5
    first,_,first_mask=render_dental_interior(image,a,model)
    second,_,second_mask=render_dental_interior(image,b,model)
    # Geometry stays fixed; illumination can change with the lip shadow.
    np.testing.assert_array_equal(first_mask[48:54,45:75],second_mask[48:54,45:75])
    assert np.any(first[55:70,45:75]!=second[55:70,45:75])


def test_no_spurious_observed_teeth_in_closed_painting():
    image,p=fixture()
    assert not fit_dental_model(image,p)['observed_enamel']


def test_subpixel_jaw_motion_has_no_tooth_texture_pop():
    image,p=fixture();model=fit_dental_model(image,p)
    opened=p.copy();opened[:7,1]-=15;opened[7:14,1]+=35
    moved=opened.copy();moved[14:,1]+=.01
    first,_,first_mask=render_dental_interior(image,opened,model)
    second,_,second_mask=render_dental_interior(image,moved,model)
    assert np.abs(first.astype(int)-second.astype(int)).max()<=4
    assert np.abs(first_mask-second_mask).max()<.03


def test_individual_crowns_have_visible_interdental_edges():
    image,p=fixture();model=fit_dental_model(image,p)
    opened=p.copy();opened[:7,1]-=15;opened[7:14,1]+=35
    _,_,mask=render_dental_interior(image,opened,model)
    # At the upper incisal edge separate rounded crowns produce repeated dips,
    # unlike the old continuous tooth band.
    strip=mask[54:57,30:90].mean(0)
    dips=(strip[1:-1]<strip[:-2])&(strip[1:-1]<strip[2:])
    assert dips.sum()>=4
