import numpy as np
import pytest
from portraits.arap import Solver, rotations
from portraits.io import transform
from portraits.mesh import edge_matrices, validate_connectivity
from portraits.warp import inverse_warp


P = np.array([[0.,0.],[16.,0.],[16.,16.],[0.,16.],[8.,8.]])
T = np.array([[0,1,4],[1,2,4],[2,3,4],[3,0,4]])


def test_coordinate_roundtrip():
    a = np.array([[.2,0,-.4],[0,.3,-.35],[0,0,1]])
    assert np.max(np.abs(transform(transform(P,a),np.linalg.inv(a))-P)) < 1e-12


def test_identity_and_rigid_distortion():
    inv = np.linalg.inv(edge_matrices(P,T))
    assert np.max(np.abs(edge_matrices(P,T)@inv-np.eye(2))) < 1e-8
    theta = .73
    r = np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    moved = P @ r.T + [27,-6]
    f = edge_matrices(moved,T) @ inv
    assert np.linalg.norm(f-rotations(f)) < 1e-6
    reflection = np.array([[[-1.,0],[0,1.]]])
    assert np.linalg.det(rotations(reflection))[0] == pytest.approx(1.)
    assert np.linalg.norm(reflection-rotations(reflection)) > 1


def test_identity_warp_and_shared_edges():
    rng = np.random.default_rng(41)
    image = rng.integers(0,256,(17,17,3),dtype=np.uint8)
    output, owners, maps = inverse_warp(image,P,P,T)
    assert np.all(owners>=0)
    np.testing.assert_array_equal(output,image)
    yy,xx = np.mgrid[:17,:17]
    np.testing.assert_allclose(maps,np.stack([xx,yy],axis=-1),atol=1e-6)


def test_affine_inverse_warp_with_stored_non_delaunay_connectivity():
    yy,xx = np.mgrid[:17,:17]
    image = np.repeat((xx*10)[...,None],3,axis=2).astype(np.uint8)
    dest = P*.75+2
    result,owner,maps = inverse_warp(image,P,dest,T)
    assert owner[8,8]>=0
    np.testing.assert_allclose(maps[8,8],[8,8],atol=1e-6)
    assert result[8,8,0] == 80


def test_reject_foldover():
    reflected = P.copy(); reflected[:,0]*=-1
    with pytest.raises(ValueError):
        inverse_warp(np.zeros((17,17,3),np.uint8),P,reflected,T)


def test_fixed_anchors_tracking_and_gamma_one():
    controls,anchors = np.array([4]),np.arange(4)
    target = np.array([[9.,8.5]])
    one = Solver(P,T,controls,anchors,8.,1000.)
    two = Solver(P,T,controls,anchors,8.,1000.,np.ones(len(T)))
    v,log = one.solve(target)
    v2,_ = two.solve(target)
    np.testing.assert_array_equal(v[anchors],P[anchors])
    assert np.linalg.norm(v[4]-target[0])/8 < .02
    np.testing.assert_allclose(v,v2,atol=8e-6)
    assert log["linear_residual"] < 1e-8
    assert np.min(np.linalg.det(one.jacobians((v-one.origin)/8))) > .05
    assert np.max(np.diff(log["energy"])) <= 1e-12


def test_connectivity_rejects_omitted_and_nonmanifold_vertices():
    assert validate_connectivity(P,T)["boundary_edges"] == 4
    with pytest.raises(ValueError):
        validate_connectivity(np.vstack([P,[25.,25.]]),T)
    with pytest.raises(ValueError):
        validate_connectivity(P,np.vstack([T,T[0],T[0]]))
