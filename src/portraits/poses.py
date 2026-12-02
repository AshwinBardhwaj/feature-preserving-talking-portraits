import numpy as np


def static_poses(points):
    left, right = (points[0]+points[7])/2, (points[6]+points[13])/2
    axis = right-left
    length = float(np.linalg.norm(axis))
    tangent = axis/length
    normal = np.array([-tangent[1], tangent[0]])
    middle = (points[:7]+points[7:14])/2
    profile = np.sin(np.linspace(0, np.pi, 7))
    poses = {"neutral": points.copy()}
    for name, gap in [("closed", 0.), ("slight", .04), ("wider", .10)]:
        target = points.copy()
        if name == "closed":
            # Keep a thin positive source strip instead of requesting singular faces.
            # The empty opening alpha is separate from this geometric closure target.
            target[:7] = middle + .12*(points[:7]-middle)
            target[7:14] = middle + .12*(points[7:14]-middle)
        else:
            # Source is already open: add aperture rather than inadvertently closing it.
            target[:7] -= .25*gap*length*profile[:, None]*normal
            target[7:14] += .75*gap*length*profile[:, None]*normal
        target[14:] += gap*length*.4*normal
        poses[name] = target
    return poses, length, normal
