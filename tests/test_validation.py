import numpy as np
from portraits.validation import polygon_is_simple,validate_mask
from portraits.mesh import build_mesh,quality
from portraits.arap import Solver


def test_polygon_rejects_crossing_and_touching_edges():
    assert polygon_is_simple([[0,0],[4,0],[4,4],[0,4]])
    assert not polygon_is_simple([[0,0],[4,4],[4,0],[0,4]])
    assert not polygon_is_simple([[0,0],[4,0],[2,0],[2,4]])


def test_independent_mask_check_catches_leakage_and_closed_mask():
    x=np.linspace(2,14,7)
    c=np.vstack((np.column_stack((x,x*0+3)),np.column_stack((x,x*0+7))))
    alpha=np.zeros((20,20)); alpha[5,8]=1
    assert validate_mask(alpha,c)["mask_pass"]
    assert not validate_mask(alpha,c,closed=True)["mask_pass"]
    alpha[15,8]=1
    assert not validate_mask(alpha,c)["mask_pass"]


def test_refinement_preserves_required_points_and_meets_quality():
    # Small crowded control arrangement; geometric assertion is independent of algorithm.
    controls=np.array([[30.,25.],[32.,25.],[34.,25.],[36.,25.],[38.,25.],[40.,25.],[42.,25.],
                       [30.,28.],[32.,28.],[34.,28.],[36.,28.],[38.,28.],[40.,28.],[42.,28.]])
    p,t,c,a=build_mesh(80,80,controls,spacing=15,refine=True)
    np.testing.assert_array_equal(p[c],controls)
    assert quality(p,t)["min_area"]>0
    solver=Solver(p,t,c,a,12.,100.)
    v,_=solver.solve(controls)
    warm,log=solver.solve(controls,initial=v)
    assert log["status"]=="converged"
    np.testing.assert_allclose(warm,p,atol=1e-9)
