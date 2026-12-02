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
