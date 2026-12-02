import numpy as np
from portraits.dental3d import arch_mesh,posed_arches,render_scene
from portraits.dental import fit_dental_model


def model():
    x=np.linspace(20,100,7)
    p=np.vstack([np.column_stack((x,np.full(7,50.))),np.column_stack((x,np.full(7,51.))),[[30,85],[50,95],[70,95],[90,85]]])
    return fit_dental_model(np.full((120,120,3),[150,110,75],np.uint8),p),p


def test_crowns_are_closed_positive_volume_three_dimensional_meshes():
    for lower in [False,True]:
        v,f,_=arch_mesh(lower)
        edges=np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1)
        _,counts=np.unique(edges,axis=0,return_counts=True)
        assert np.all(counts==2)
        assert np.ptp(v[:,2])>.35
        for ids in np.array_split(f,14):
            q=v[ids]
            volume=np.sum(q[:,0]*np.cross(q[:,1],q[:,2]))/6
            assert volume>1e-6


def test_mandible_rotates_in_depth_while_upper_arch_remains_fixed():
    m,p=model();q=p.copy();q[14:,1]+=8
    before=posed_arches(m,p);after=posed_arches(m,q)
    np.testing.assert_array_equal(before[0][0],after[0][0])
    assert np.max(np.abs(before[1][0][:,2]-after[1][0][:,2]))>.005
    assert np.mean(after[1][0][:,1]-before[1][0][:,1])>.05


def test_arch_fit_covers_widest_requested_lip_span_without_frame_stretch():
    m,p=model();q=p.copy();q[:14,0]=(q[:14,0]-60)*1.25+60
    image=np.full((120,120,3),[150,110,75],np.uint8)
    m=fit_dental_model(image,p,envelope=np.array([p,q]))
    v=posed_arches(m,q)[0][0];camera=m['scene']['camera']
    projected=v[:,0]*camera/(camera+v[:,2])
    assert projected.min()<-.625 and projected.max()>.625
    np.testing.assert_array_equal(posed_arches(m,p)[0][0],v)


def test_depth_buffer_has_real_surface_depth_and_posterior_occlusion():
    m,p=model();q=p.copy();q[:7,1]-=10;q[7:14,1]+=25
    colors,mask,depth=render_scene(m,q,(-.8,-.25,.8,.5),(240,120))
    assert np.isfinite(colors).all() and mask.sum()>0
    visible=depth[mask>.5]
    assert np.ptp(visible)>.03


def test_cached_upper_geometry_is_pixel_identical_to_fresh_render():
    m,p=model();q=p.copy();q[:7,1]-=10;q[7:14,1]+=25
    bounds=(-.8,-.25,.8,.5);size=(240,120)
    first=render_scene(m,q,bounds,size)
    second=render_scene(m,q,bounds,size)
    for a,b in zip(first,second):np.testing.assert_array_equal(a,b)
