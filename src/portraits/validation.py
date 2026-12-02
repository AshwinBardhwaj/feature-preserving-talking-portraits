"""Independent geometry, tracking and solved-mouth mask acceptance checks."""
import cv2
import numpy as np
from .mesh import edge_matrices


def polygon_is_simple(polygon):
    p = np.asarray(polygon,dtype=float)
    if len(p)<3 or not np.isfinite(p).all():
        return False
    def cross(a,b):
        return a[0]*b[1]-a[1]*b[0]
    def on(a,b,c):
        return abs(cross(b-a,c-a))<1e-9 and np.all(c>=np.minimum(a,b)-1e-9) and np.all(c<=np.maximum(a,b)+1e-9)
    for i in range(len(p)):
        a,b = p[i],p[(i+1)%len(p)]
        if np.linalg.norm(b-a)<1e-9:
            return False
        for j in range(i+1,len(p)):
            if j==i+1 or (i==0 and j==len(p)-1):
                continue
            c,d=p[j],p[(j+1)%len(p)]
            ab_c,ab_d=cross(b-a,c-a),cross(b-a,d-a)
            cd_a,cd_b=cross(d-c,a-c),cross(d-c,b-c)
            if (ab_c*ab_d<0 and cd_a*cd_b<0) or any([on(a,b,c),on(a,b,d),on(c,d,a),on(c,d,b)]):
                return False
    return True


def validate_mask(alpha, solved_controls, closed=False):
    polygon=np.concatenate((solved_controls[:7],solved_controls[7:14][::-1]))
    simple=polygon_is_simple(polygon)
    yy,xx=np.where(alpha>1e-8)
    contour=polygon.astype(np.float32)
    distances=[cv2.pointPolygonTest(contour,(float(x),float(y)),True) for x,y in zip(xx,yy)]
    outside=max(0.,-min(distances)) if distances else 0.
    area=float(alpha.sum())
    valid=bool(np.isfinite(alpha).all() and alpha.min()>=0 and alpha.max()<=1)
    passed=valid and simple and outside<=1 and (not closed or area==0)
    return dict(mask_pass=bool(passed),lip_polygon_simple=bool(simple),mask_area=area,
                max_mask_outside_pixels=float(outside),mask_finite_in_range=valid)


def geometry_metrics(p,t,v,c,a,target,length,normal,log):
    f=edge_matrices(v,t)@np.linalg.inv(edge_matrices(p,t))
    det=np.linalg.det(f)
    errors=np.linalg.norm(v[c]-target,axis=1)/length
    gap=float((v[c[10]]-v[c[3]])@normal)
    requested_gap=float((target[10]-target[3])@normal)
    requested_jaw=float(np.mean((target[14:18]-p[c[14:18]])@normal))
    actual_jaw=float(np.mean((v[c[14:18]]-p[c[14:18]])@normal))
    return dict(finite=bool(np.isfinite(v).all()),foldovers=int(np.sum(det<=0)),min_determinant=float(det.min()),
        tracking_rmse=float(np.sqrt(np.mean(errors**2))),tracking_max=float(errors.max()),
        anchor_error=float(np.linalg.norm(v[a]-p[a],axis=1).max()),
        aperture_ratio=gap/requested_gap if abs(requested_gap)>1e-8 else None,
        jaw_ratio=actual_jaw/requested_jaw if abs(requested_jaw)>1e-4*length else None,
        closure_gap_pixels=abs(gap),iterations=log["iterations"],linear_residual=log["linear_residual"],
        solver_status=log["status"],rejected_candidates=log["rejected_candidates"])


def passes_geometry(row,gates,ratios=False):
    ok=(row["finite"] and row["foldovers"]==0 and row["min_determinant"]>gates["min_determinant"]
        and row["tracking_rmse"]<=gates["tracking_rmse_normalized"] and row["tracking_max"]<=gates["tracking_max_normalized"]
        and row["anchor_error"]<=gates["anchor_error"] and row["linear_residual"]<=gates["linear_residual"]
        and row["solver_status"]=="converged" and row["iterations"]<=30)
    if ratios:
        ok=ok and all(row[k] is not None and .9<=row[k]<=1.1 for k in ["aperture_ratio","jaw_ratio"])
    return bool(ok)
