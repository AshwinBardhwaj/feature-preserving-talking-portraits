"""Actual 3D dental arches, depth-buffered behind painted lip contours."""
import cv2
import numpy as np
from .dental_v2 import fit_dental_model as fit_material
from .dental3d import prepare_scene,render_scene


def fit_dental_model(source,controls,allow_observed_enamel=False,envelope=None):
    return prepare_scene(fit_material(source,controls,allow_observed_enamel),envelope)


def render_dental_interior(warped,solved_controls,model,closure=0.):
    if not 0<=closure<=1:raise ValueError('closure must lie in [0,1]')
    h,w=warped.shape[:2];alpha=np.zeros((h,w),float);teeth=alpha.copy()
    if closure==1:return warped.copy(),alpha,teeth
    p=np.asarray(solved_controls);basis=model['basis'];width=model['width']
    local=(p-model['center'])@basis/width
    if np.any(np.diff(local[:7,0])<=0) or np.any(np.diff(local[7:14,0])<=0):raise ValueError('Nonmonotone lips')
    x0=max(0,int(np.floor(p[:14,0].min()))-2);x1=min(w,int(np.ceil(p[:14,0].max()))+3)
    y0=max(0,int(np.floor(p[:14,1].min()))-2);y1=min(h,int(np.ceil(p[:14,1].max()))+3)
    if x1<=x0 or y1<=y0:return warped.copy(),alpha,teeth
    yy,xx=np.mgrid[y0:y1,x0:x1];xy=(np.stack([xx,yy],axis=-1)-model['center'])@basis/width
    x,y=xy[...,0],xy[...,1]
    top=np.interp(x,local[:7,0],local[:7,1]);bottom=np.interp(x,local[7:14,0],local[7:14,1])
    if np.any(bottom<top-1e-6):raise ValueError('Crossed lip contours')
    a=np.clip((np.minimum(y-top,bottom-y)*width-.25)/.8,0,1)*(1-closure)
    a*=((x>=max(local[0,0],local[7,0]))&(x<=min(local[6,0],local[13,0])))
    # Fixed camera raster across the entire clip: resizing its lattice with
    # each aperture would make stationary upper teeth shimmer.
    scene=model['scene'];lo,hi=scene['envelope']
    bounds=(lo-.18,scene['rest']-.3,hi+.18,scene['rest']+.8)
    rw=max(32,int(np.ceil((bounds[2]-bounds[0])*width*8)))
    rh=max(16,int(np.ceil((bounds[3]-bounds[1])*width*8)))
    rgb,coverage,depth=render_scene(model,p,bounds,(rw,rh))
    mx=((x-bounds[0])/(bounds[2]-bounds[0])*rw-.5).astype('float32')
    my=((y-bounds[1])/(bounds[3]-bounds[1])*rh-.5).astype('float32')
    rgb=cv2.GaussianBlur(rgb,(0,0),4.);coverage=cv2.GaussianBlur(coverage,(0,0),4.)
    colors=cv2.remap(rgb,mx,my,cv2.INTER_LINEAR);visible=cv2.remap(coverage,mx,my,cv2.INTER_LINEAR)
    shadow=.8+.2*(1-np.exp(-np.maximum(y-top,0)/.025));colors*=shadow[...,None]
    result=warped.copy();result[y0:y1,x0:x1]=np.clip(np.round(warped[y0:y1,x0:x1]*(1-a[...,None])+colors*a[...,None]),0,255).astype('uint8')
    alpha[y0:y1,x0:x1]=a;teeth[y0:y1,x0:x1]=a*visible
    return result,alpha,teeth
