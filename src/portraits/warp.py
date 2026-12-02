import cv2
import numpy as np
from .mesh import edge_matrices


def inverse_warp(image, source, destination, triangles):
    """Rasterize stored connectivity; first triangle owns shared edge pixels."""
    h, w = image.shape[:2]
    determinants = np.linalg.det(edge_matrices(destination, triangles))
    if np.any(determinants <= 0):
        raise ValueError("Invalid destination triangle")
    maps = np.full((h, w, 2), -1, dtype=np.float32)
    owner = np.full((h, w), -1, dtype=np.int32)
    for tid, indices in enumerate(triangles):
        dst, src = destination[indices], source[indices]
        lo = np.maximum(np.floor(dst.min(axis=0)).astype(int), [0, 0])
        hi = np.minimum(np.ceil(dst.max(axis=0)).astype(int), [w-1, h-1])
        if np.any(lo > hi):
            continue
        xx, yy = np.meshgrid(np.arange(lo[0], hi[0]+1), np.arange(lo[1], hi[1]+1))
        uv = (np.stack((xx, yy), axis=-1)-dst[0]) @ np.linalg.inv((dst[1:]-dst[0]).T).T
        inside = (uv[..., 0] >= -1e-8) & (uv[..., 1] >= -1e-8) & (uv.sum(axis=-1) <= 1+1e-8)
        inside &= owner[yy, xx] < 0
        x, y = xx[inside], yy[inside]
        maps[y, x] = src[0] + uv[inside] @ (src[1:]-src[0])
        owner[y, x] = tid
    output = cv2.remap(image, maps[..., 0], maps[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return output, owner, maps
