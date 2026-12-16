import numpy as np
import pytest
from portraits.brushstroke import structure_field,triangle_stiffness
from portraits.arap import Solver,rotations


P=np.array([[0.,0.],[40.,0.],[40.,40.],[0.,40.],[20.,20.]])
T=np.array([[0,1,4],[1,2,4],[2,3,4],[3,0,4]])


def test_flat_and_shading_are_soft_but_stroke_tangent_is_correct():
    yy,xx=np.mgrid[:96,:96]
    uniform=np.full((96,96,3),128,dtype=np.uint8)
    assert structure_field(uniform)['confidence'].max()==0
    ramp=np.repeat((50+xx)[...,None],3,axis=2).astype('uint8')
    stripes=np.repeat((128+75*np.sin(xx*.6))[...,None],3,axis=2).astype('uint8')
    field=structure_field(stripes)
    assert field['confidence'][15:-15,15:-15].mean()>.35
    assert np.abs(field['direction'][15:-15,15:-15,1]).mean()>.99
    assert structure_field(ramp)['confidence'][20:-20,20:-20].mean()<.01


def test_directional_energy_is_rigid_invariant_and_penalizes_stroke_stretch():
    metric=np.broadcast_to(np.diag([5.,1.]),(4,2,2)).copy()
    solver=Solver(P,T,np.array([4]),np.arange(4),40,100,metrics=metric)
    theta=.4;r=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    v=solver.p@r.T
    assert solver.energy(v,v[[4]])<1e-25
    along=solver.p@np.diag([1.1,1.]);across=solver.p@np.diag([1.,1.1])
    assert solver.energy(along,along[[4]])==pytest.approx(5*solver.energy(across,across[[4]]))


def test_weighted_local_rotation_minimizes_energy_and_solve_descends():
    metric=np.broadcast_to(np.array([[3.,.8],[.8,1.]]),(4,2,2)).copy()
    solver=Solver(P,T,np.array([4]),np.arange(4),40,100,metrics=metric)
    f=np.array([[[1.1,.3],[-.1,.85]]]);w=metric[:1];r=rotations(f@w)
    e=np.sum(((f-r)@w)*(f-r))
    for angle in np.linspace(-np.pi,np.pi,1001):
        trial=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
        assert e<=np.sum(((f-trial)@w)*(f-trial))+1e-12
    v,log=solver.solve(np.array([[23.,22.]]))
    assert log['status']=='converged' and max(np.diff(log['energy']))<=1e-12
    np.testing.assert_allclose(v[:4],P[:4],atol=1e-12)


def test_anisotropy_has_equal_trace_and_overrides_are_explicit():
    yy,xx=np.mgrid[:41,:41];im=np.repeat((128+80*np.sin(xx*.6))[...,None],3,axis=2).astype('uint8')
    a,m,_=triangle_stiffness(im,P,T,'auto')
    b,n,_=triangle_stiffness(im,P,T,'anisotropic')
    np.testing.assert_array_equal(a,b)
    np.testing.assert_allclose(np.trace(n,axis1=1,axis2=2),2)
    assert np.linalg.eigvalsh(n).min()>0
    manual=np.zeros((41,41,2));manual[...,0]=1;manual[...,1]=0
    c,_,_=triangle_stiffness(im,P,T,'override',manual)
    np.testing.assert_allclose(a,c)
    manual[...,1]=1
    c,_,_=triangle_stiffness(im,P,T,'override',manual)
    np.testing.assert_allclose(c,5)


def test_invalid_metrics_rejected_and_identity_matches_baseline():
    with pytest.raises(ValueError):Solver(P,T,np.array([4]),np.arange(4),40,metrics=np.zeros((4,2,2)))
    a=Solver(P,T,np.array([4]),np.arange(4),40)
    b=Solver(P,T,np.array([4]),np.arange(4),40,metrics=np.broadcast_to(np.eye(2),(4,2,2)))
    np.testing.assert_allclose(a.solve([[22,21]])[0],b.solve([[22,21]])[0],atol=1e-12)


def test_user_override_applies_to_both_automatic_arms():
    im=np.full((41,41,3),100,dtype=np.uint8);custom=np.ones((41,41,2))
    for mode in ['auto','anisotropic']:
        weights,metric,_=triangle_stiffness(im,P,T,mode,override=custom)
        np.testing.assert_allclose(weights,5)
        assert np.linalg.eigvalsh(metric).min()>0
        np.testing.assert_allclose(metric,np.broadcast_to(np.eye(2),metric.shape))
    with pytest.raises(ValueError):triangle_stiffness(im,P,T,override=custom[:20])


def painted_dabs(seed=0,size=240,width=9,length=34,angle=25.):
    """Synthetic canvas tiled with coloured dabs of one orientation, each a separate label."""
    import cv2
    rng=np.random.default_rng(seed)
    truth=np.zeros((size,size),np.int32);image=np.zeros((size,size,3),np.uint8)
    c,s=np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle));label=0
    for v in np.arange(-size,2*size,width):
        offset=rng.uniform(0,length)
        for u in np.arange(-size,2*size,length):
            centre=np.array([size/2,size/2])+(u+offset)*np.array([c,s])+v*np.array([-s,c])
            label+=1
            box=cv2.boxPoints(((float(centre[0]),float(centre[1])),(float(length),float(width)),angle)).astype(np.int32)
            colour=tuple(int(x) for x in rng.integers(40,220,3))
            cv2.fillConvexPoly(image,box,colour);cv2.fillConvexPoly(truth,box,label)
    noise=rng.normal(0,3,image.shape)
    return np.clip(cv2.GaussianBlur(image.astype(float),(0,0),.8)+noise,0,255).astype(np.uint8),truth


def test_smoothing_along_strokes_keeps_edges_across_them():
    from portraits.brushstroke import smooth_along_strokes
    yy,xx=np.mgrid[:80,:80]
    rng=np.random.default_rng(1)
    stripes=(100.+80*(np.sin(xx*.5)>0))[...,None]+rng.normal(0,12,(80,80,1))
    direction=np.zeros((80,80,2));direction[...,1]=1  # strokes run vertically
    out=smooth_along_strokes(stripes,direction,6)
    clean=100.+80*(np.sin(xx*.5)>0)
    inner=(slice(10,-10),slice(10,-10))
    assert np.abs(out[...,0]-clean)[inner].std()<.45*np.abs(stripes[...,0]-clean)[inner].std()
    assert np.abs(np.diff(out[...,0],axis=1))[inner].max()>60  # the step between stripes is not blurred


def test_stroke_dabs_recover_synthetic_dabs_one_unit_each():
    from portraits.brushstroke import stroke_dabs,stroke_verdict
    image,truth=painted_dabs()
    labels,border,stats=stroke_dabs(image,stroke_width=9)
    assert labels.min()>=1 and labels.shape==truth.shape and border.dtype==bool
    inner=np.zeros(truth.shape,bool);inner[30:-30,30:-30]=True
    matched=[]
    for dab in np.unique(truth[inner]):
        region=truth==dab
        if region.sum()<.9*9*34 or not inner[region].all():continue
        unit=np.bincount(labels[region]).argmax()
        overlap=(region&(labels==unit)).sum()
        matched.append(overlap/((region|(labels==unit)).sum()))
    assert len(matched)>20
    assert np.median(matched)>.7 and np.mean(np.array(matched)>.5)>.8   # one unit per painted dab
    resolved=stats['resolved']
    assert stats['resolved_area_fraction']>.6 and stroke_verdict(stats['resolved_area_fraction'])=='individual strokes resolved'
    assert np.median(stats['elongation'][resolved])>2.5
    difference=np.abs(((np.rad2deg(stats['angle'][resolved])-25.)+90)%180-90)
    assert np.median(difference)<8      # units lie along the stroke direction


def test_stroke_dabs_find_nothing_in_blended_paint():
    from portraits.brushstroke import stroke_dabs,stroke_verdict
    yy,xx=np.mgrid[:200,:200]
    rng=np.random.default_rng(2)
    shading=np.stack([120+60*np.sin(xx/70.)*np.cos(yy/90.),110+50*np.cos(xx/80.),90+40*np.sin(yy/60.)],-1)
    image=np.clip(shading+rng.normal(0,2,shading.shape),0,255).astype(np.uint8)
    labels,border,stats=stroke_dabs(image,stroke_width=9)
    assert stats['resolved_area_fraction']<.05
    assert stroke_verdict(stats['resolved_area_fraction'])=='no individual strokes to find'
    with pytest.raises(ValueError):stroke_dabs(image,stroke_width=2)


def test_stroke_dab_stiffness_uses_detail_copy_and_keeps_old_mode():
    import cv2
    from portraits.brushstroke import stroke_units
    from portraits.mesh import triangulate
    detail,_=painted_dabs(seed=3,size=240,width=12,length=44)
    image=cv2.resize(detail,(80,80),interpolation=cv2.INTER_AREA)
    grid=np.array([(x,y) for y in np.arange(0,80,2.) for x in np.arange(0,80,2.)])
    points=np.minimum(grid,79.);triangles=triangulate(points)
    weights,metric,meta=triangle_stiffness(image,points,triangles,'stroke_dabs',detail=detail,stroke_width=12)
    _,directional,_=triangle_stiffness(image,points,triangles,'anisotropic')
    np.testing.assert_allclose(metric,directional)             # same directional metric as the directional arm
    assert meta['unit_labels'].shape==detail.shape[:2]
    assert meta['interior'].any() and meta['seam'].any() and not (meta['interior']&meta['seam']).any()
    assert weights[meta['interior']].min()>weights[meta['seam']].max()
    np.testing.assert_allclose(weights[meta['seam']],1)
    # The earlier watershed mode is still available under its own name and is unchanged by the new one.
    old,_,old_meta=triangle_stiffness(image,points,triangles,'stroke_units')
    labels,border=stroke_units(image)
    np.testing.assert_array_equal(old_meta['unit_labels'],labels)
    with pytest.raises(ValueError):triangle_stiffness(image,points,triangles,'strokes')
