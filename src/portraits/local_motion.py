"""Exact stationary collar around a portrait's mouth deformation region."""
import numpy as np
import cv2
from .mesh import triangulate


JAW_REGION = np.array([[137,245],[181,244],[230,260],[240,276],[223,293],
                       [204,301],[184,307],[169,306],[157,301],[150,289],[144,274]], dtype=np.float32)

CHIN_REGION = np.array([[137,245],[181,244],[230,260],[240,276],[223,296],
                        [205,302],[201,312],[187,319],[167,319],[151,310],
                        [143,294],[139,274]],dtype=np.float32)
CHIN_OUTLINE = np.array([[154,294],[161,301],[170,305],[181,306],[192,304],[202,300]],dtype=float)


def chin_region_mesh(points,controls,anchors):
    """Mobile silhouette with a narrow background transition, protected neck."""
    refined=list(points)
    ids=[]
    for point in CHIN_OUTLINE:
        distances=np.linalg.norm(np.asarray(refined)-point,axis=1)
        if distances.min()<.5:
            ids.append(int(distances.argmin()))
        else:
            ids.append(len(refined)); refined.append(point)
    extended=np.r_[controls,ids]
    for y in np.arange(242,326,3.):
        for x in np.arange(134,245,3.):
            q=np.array([x,y])
            if (cv2.pointPolygonTest(CHIN_REGION,(float(x),float(y)),True)>-5 and
                    np.min(np.linalg.norm(np.asarray(refined)-q,axis=1))>1.5):
                refined.append(q)
    refined=np.asarray(refined)
    triangles=triangulate(refined)
    inside=np.array([cv2.pointPolygonTest(CHIN_REGION,tuple(map(float,q)),False)>0 for q in refined])
    inside &= ~((refined[:,0]>=205)&(refined[:,1]>=303))
    fixed=np.unique(np.r_[anchors,triangles[~inside[triangles].all(axis=1)].ravel()])
    if np.intersect1d(fixed,extended).size:
        raise ValueError('Chin boundary freezes required controls')
    stationary=np.isin(triangles,fixed).all(axis=1)
    return refined,triangles,extended,fixed,stationary


def chin_targets(targets,rest,outline):
    bounded=bounded_jaw(targets,rest,limit=4.5)
    # Explicit silhouette controls follow the central jaw, fading toward the
    # cheek and neck attachment. Mouth targets retain the approved strength.
    delta=np.mean(bounded[:,15:17]-rest[15:17],axis=1)
    weights=np.array([.4,.8,1.,1.,.8,.35])
    edge=outline[None]+delta[:,None]*weights[None,:,None]
    return np.concatenate([bounded,edge],axis=1)


def jaw_region_mesh(points, controls, anchors):
    """Refine the lower face to isolate jaw motion from the neck/background.

    Region is authored for the current Vermeer crop. Keep all original vertex
    IDs; add local points so a stationary collar need not freeze the jaw itself.
    """
    refined = list(points)
    for y in np.arange(242,313,3.):
        for x in np.arange(134,245,3.):
            q = np.array([x,y])
            if (cv2.pointPolygonTest(JAW_REGION,(float(x),float(y)),True)>-5 and
                    np.min(np.linalg.norm(np.asarray(refined)-q,axis=1))>1.5):
                refined.append(q)
    refined = np.asarray(refined)
    triangles = triangulate(refined)
    inside = np.array([cv2.pointPolygonTest(JAW_REGION,tuple(map(float,q)),False)>0 for q in refined])
    fixed = np.unique(np.r_[anchors,triangles[~inside[triangles].all(axis=1)].ravel()])
    if np.intersect1d(fixed,controls).size:
        raise ValueError('Face boundary freezes a mouth or jaw control')
    stationary = np.isin(triangles,fixed).all(axis=1)
    return refined, triangles, fixed, stationary


def bounded_jaw(targets, rest, limit=2.):
    """Smooth saturation of jaw displacement in pixels; lips remain unchanged."""
    result = targets.copy()
    delta = result[:,14:18]-rest[14:18]
    distance = np.linalg.norm(delta,axis=-1,keepdims=True)
    result[:,14:18] = rest[14:18]+delta*(limit*np.tanh(distance/limit)/np.maximum(distance,1e-12))
    return result


def mouth_anchors(points, triangles, controls, anchors, center=(168., 274.), radii=(50., 29.)):
    """Freeze any triangle crossing the ellipse, plus the four jaw controls.

    Every moving triangle is contained inside this convex ellipse. A ring of
    stationary triangles prevents mouth motion from reaching the neck/face.
    Default coordinates belong only to the existing 433x512 Vermeer crop.
    """
    inside = np.sum(((points-np.asarray(center))/np.asarray(radii))**2, axis=1) < 1
    fixed = np.unique(np.r_[anchors, triangles[~inside[triangles].all(axis=1)].ravel(), controls[14:18]])
    lips = np.r_[controls[:14], controls[18:32]]
    if np.intersect1d(fixed, lips).size:
        raise ValueError('Local boundary freezes lip controls; inspect the region')
    stationary = np.isin(triangles, fixed).all(axis=1)
    return fixed, stationary
