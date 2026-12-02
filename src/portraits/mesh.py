import numpy as np
from scipy.spatial import Delaunay


def edge_matrices(points, triangles):
    q = points[triangles]
    return np.stack((q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=2)


def triangulate(points):
    result = Delaunay(points).simplices.copy()
    reverse = np.linalg.det(edge_matrices(points,result)) < 0
    result[reverse] = result[reverse][:,[0,2,1]]
    if len(np.unique(result)) != len(points):
        raise ValueError("Delaunay omitted a vertex")
    return result


def triangle_min_angles(points, triangles):
    q = points[triangles]
    angles = []
    for i in range(3):
        a,b = q[:,(i+1)%3]-q[:,i], q[:,(i+2)%3]-q[:,i]
        cos = np.sum(a*b,axis=1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1))
        angles.append(np.degrees(np.arccos(np.clip(cos,-1,1))))
    return np.min(angles,axis=0)


def refine_mesh(points, width, height, minimum_angle=15., budget=700):
    """Add optional circumcenters; never relocate or remove required vertices."""
    points = points.copy()
    triangles = triangulate(points)
    while len(points)<budget:
        angles = triangle_min_angles(points,triangles)
        if angles.min() >= minimum_angle:
            break
        inserted = False
        for tid in np.argsort(angles):
            if angles[tid] >= minimum_angle:
                break
            q = points[triangles[tid]]
            edges = q[1:]-q[0]
            center = q[0] + np.linalg.solve(2*edges, np.sum(edges**2,axis=1))
            # Boundary remains fixed; avoid introducing unanchored boundary vertices.
            if not (0.1<center[0]<width-1.1 and .1<center[1]<height-1.1):
                continue
            if np.min(np.linalg.norm(points-center,axis=1)) < .35:
                continue
            trial = np.vstack((points,center))
            candidate = triangulate(trial)
            # Accept only improvement of the worst angle (no hidden quality regression).
            new_angles = triangle_min_angles(trial,candidate)
            deficit = np.maximum(minimum_angle-angles,0).sum()
            new_deficit = np.maximum(minimum_angle-new_angles,0).sum()
            if new_angles.min() >= angles.min()-1e-8 and new_deficit < deficit-1e-8:
                points,triangles = trial,candidate
                inserted = True
                break
        if not inserted:
            break
    return points,triangles


def build_mesh(width, height, controls, spacing=25, refine=False):
    xs = np.linspace(0, width - 1, int(np.ceil(width / spacing)) + 1)
    ys = np.linspace(0, height - 1, int(np.ceil(height / spacing)) + 1)
    border = np.array([(x, y) for y in ys for x in xs
                       if x in (0, width - 1) or y in (0, height - 1)])
    points = list(np.asarray(controls, dtype=float)) + list(border)
    anchor_ids = np.arange(len(controls), len(points))
    # Dense coverage around the mouth; do not move mandatory controls.
    center = np.mean(controls[:14], axis=0)
    candidates = [(x, y) for y in ys[1:-1] for x in xs[1:-1]]
    candidates += [(x, y) for y in np.arange(center[1]-25, center[1]+26, 7)
                   for x in np.arange(center[0]-35, center[0]+36, 7)]
    for point in candidates:
        if np.min(np.linalg.norm(np.asarray(points) - point, axis=1)) > (4 if refine else 3):
            points.append(point)
    points = np.array(points)
    if len(np.unique(points, axis=0)) != len(points):
        raise ValueError("Duplicate required vertices")
    triangles = triangulate(points)
    if refine:
        points,triangles = refine_mesh(points,width,height)
    dm = edge_matrices(points, triangles)
    if np.any(np.linalg.det(dm) <= 1e-10):
        raise ValueError("Degenerate mesh")
    return points, triangles, np.arange(len(controls)), anchor_ids


def quality(points, triangles):
    dm = edge_matrices(points, triangles)
    q = points[triangles]
    angles = []
    for i in range(3):
        a, b = q[:, (i+1) % 3]-q[:, i], q[:, (i+2) % 3]-q[:, i]
        cosine = np.sum(a*b, axis=1)/(np.linalg.norm(a, axis=1)*np.linalg.norm(b, axis=1))
        angles.append(np.degrees(np.arccos(np.clip(cosine, -1, 1))))
    return dict(vertices=len(points), triangles=len(triangles),
                min_area=float(np.min(np.linalg.det(dm))/2),
                min_angle_degrees=float(np.min(angles)),
                max_condition=float(np.max(np.linalg.cond(dm))))


def validate_connectivity(points, triangles):
    if triangles.ndim != 2 or triangles.shape[1] != 3 or np.any(triangles < 0) or np.any(triangles >= len(points)):
        raise ValueError("Invalid triangle indices")
    if len(np.unique(points,axis=0)) != len(points):
        raise ValueError("Duplicate vertices")
    if np.any(np.linalg.det(edge_matrices(points,triangles)) <= 0):
        raise ValueError("Degenerate or reversed source faces")
    edges = np.sort(np.concatenate([triangles[:,[0,1]],triangles[:,[1,2]],triangles[:,[2,0]]]),axis=1)
    unique,counts = np.unique(edges,axis=0,return_counts=True)
    if np.any(counts>2):
        raise ValueError("Nonmanifold edge")
    neighbors = [set() for _ in points]
    for i,j in unique:
        neighbors[i].add(int(j)); neighbors[j].add(int(i))
    visited,stack = set(),[0]
    while stack:
        i = stack.pop()
        if i not in visited:
            visited.add(i); stack.extend(neighbors[i]-visited)
    if len(visited) != len(points):
        raise ValueError("Disconnected or unused vertex")
    boundary = unique[counts==1]
    _,degrees = np.unique(boundary,return_counts=True)
    if np.any(degrees!=2):
        raise ValueError("Nonmanifold boundary")
    return dict(edges=len(unique),boundary_edges=len(boundary),connected=True,nonmanifold_edges=0)
