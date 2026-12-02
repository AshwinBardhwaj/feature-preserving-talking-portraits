from pathlib import Path
import numpy as np
from portraits.local_motion import mouth_anchors
from portraits.arap import Solver
from portraits.articulation import articulation_poses
from portraits.local_motion import jaw_region_mesh, bounded_jaw
from portraits.local_motion import chin_region_mesh, chin_targets


def test_local_boundary_preserves_exterior_without_freezing_lips():
    mesh = np.load(Path('runs/articulation-review-001/mesh.npz'))
    p,t,c,a = [mesh[k] for k in ('P','T','control_ids','anchor_ids')]
    fixed, stationary = mouth_anchors(p,t,c,a)
    inside = np.sum(((p-[168,274])/[50,29])**2,axis=1)<1
    assert inside[t[~stationary]].all()
    poses, length, _, _ = articulation_poses(p[c])
    target = poses['open'].copy()
    target[14:18] = p[c[14:18]]
    vertices, log = Solver(p,t,c,fixed,length,1.).solve(target)
    np.testing.assert_allclose(vertices[fixed], p[fixed], atol=1e-12)
    assert np.max(np.linalg.norm(vertices[c[:14]]-p[c[:14]],axis=1)) > 1
    assert np.linalg.det(Solver(p,t,c,fixed,length,1.).jacobians((vertices-p[0])/length)).min() > .05


def test_jaw_moves_inside_fixed_face_collar():
    mesh=np.load('runs/articulation-review-001/mesh.npz')
    p,c,a=[mesh[k] for k in ('P','control_ids','anchor_ids')]
    p,t,a,stationary=jaw_region_mesh(p,c,a)
    poses,length,_,_=articulation_poses(p[c])
    target=poses['open'].copy()
    target[14:18,1]+=8
    bounded=bounded_jaw(target[None],p[c])[0]
    np.testing.assert_array_equal(bounded[:14],target[:14])
    assert np.linalg.norm(bounded[14:18]-p[c[14:18]],axis=1).max()<=2
    v,log=Solver(p,t,c,a,length,1.).solve(bounded)
    np.testing.assert_allclose(v[a],p[a],atol=1e-12)
    assert np.linalg.norm(v[c[14:18]]-p[c[14:18]],axis=1).max()>1


def test_chin_outline_actually_moves_while_neck_is_anchored():
    mesh=np.load('runs/articulation-review-001/mesh.npz')
    p,t,c,a,stationary=chin_region_mesh(mesh['P'],mesh['control_ids'],mesh['anchor_ids'])
    poses,length,_,_=articulation_poses(p[c[:32]])
    target=poses['open'].copy();target[14:18,1]+=6
    extended=chin_targets(target[None],p[c[:32]],p[c[32:]])[0]
    v,log=Solver(p,t,c,a,length,1.).solve(extended)
    assert np.linalg.norm(v[c[32:]]-p[c[32:]],axis=1).max()>3
    neck=(p[:,0]>=205)&(p[:,1]>=303)
    np.testing.assert_allclose(v[neck],p[neck],atol=1e-12)
    np.testing.assert_array_equal(extended[:14],target[:14])
