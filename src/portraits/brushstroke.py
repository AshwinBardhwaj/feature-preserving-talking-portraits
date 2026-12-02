"""Image-derived directional rigidity; structure tensors in rest coordinates."""
import cv2
import numpy as np


def structure_field(image,derivative_sigma=.8,integration_sigma=2.2):
    rgb=np.asarray(image,dtype=float)/255
    if rgb.ndim!=3 or rgb.shape[2]!=3 or not np.isfinite(rgb).all():raise ValueError('Finite RGB image required')
    # Band-pass removes broad shading before gradients. Color gradients retain
    # strokes of similar luminance but different hue.
    fine=cv2.GaussianBlur(rgb,(0,0),derivative_sigma)
    coarse=cv2.GaussianBlur(rgb,(0,0),derivative_sigma*4)
    band=fine-coarse
    gx=cv2.Sobel(band,cv2.CV_64F,1,0,ksize=3)/8
    gy=cv2.Sobel(band,cv2.CV_64F,0,1,ksize=3)/8
    j=np.empty((*rgb.shape[:2],2,2))
    for a,b,v in [(0,0,np.mean(gx*gx,axis=2)),(1,1,np.mean(gy*gy,axis=2)),(0,1,np.mean(gx*gy,axis=2))]:
        j[...,a,b]=cv2.GaussianBlur(v,(0,0),integration_sigma)
    j[...,1,0]=j[...,0,1]
    eigen,vectors=np.linalg.eigh(j)
    strength=eigen.sum(-1)
    coherence=(eigen[...,1]-eigen[...,0])/np.maximum(strength,1e-12)
    scale=max(float(np.percentile(strength,80)),1e-7)
    confidence=coherence*strength/(strength+scale)
    return dict(tensor=j,coherence=coherence,strength=strength,confidence=confidence,
                direction=vectors[...,0],strength_scale=scale)


def triangle_stiffness(image,points,triangles,mode='auto',manual=None,gain=4.,anisotropy=.8,override=None):
    if not np.isfinite(gain) or gain<0 or not 0<=anisotropy<1:raise ValueError('Invalid stiffness parameters')
    if mode not in ['uniform','manual','auto','anisotropic','override']:raise ValueError('Unknown stiffness mode')
    field=structure_field(image)
    # Four barycentric quadrature samples, rather than potentially cancelling
    # directional-vector averaging. Eigendecompose the averaged tensor.
    q=points[triangles]
    samples=np.einsum('sk,tkd->tsd',np.array([[1/3]*3,[.6,.2,.2],[.2,.6,.2],[.2,.2,.6]]),q)
    x=samples[...,0].astype('float32');y=samples[...,1].astype('float32')
    tensor=np.stack([cv2.remap(field['tensor'][...,a,b],x,y,cv2.INTER_LINEAR).mean(1) for a,b in [(0,0),(0,1),(1,0),(1,1)]],axis=-1).reshape(-1,2,2)
    eigen,vectors=np.linalg.eigh(tensor);strength=eigen.sum(-1)
    coherence=(eigen[:,1]-eigen[:,0])/np.maximum(strength,1e-12)
    score=coherence*strength/(strength+field['strength_scale'])
    directional_confidence=score.copy()
    direction=vectors[:,:,0]  # small eigenvalue: along strokes, not across edges
    if override is not None and mode in ['auto','anisotropic']:
        custom=np.asarray(override,dtype=float)
        if custom.shape!=(*image.shape[:2],2) or not np.isfinite(custom).all() or custom.min()<0 or custom.max()>1:
            raise ValueError('Override must be image-sized value/alpha in [0,1]')
        values=cv2.remap(custom[...,0],x,y,cv2.INTER_LINEAR).mean(1)
        alpha=cv2.remap(custom[...,1],x,y,cv2.INTER_LINEAR).mean(1)
        score=score*(1-alpha)+values*alpha
    if mode in ['manual','override']:
        if manual is None or manual.shape[:2]!=image.shape[:2]:raise ValueError('Matching manual mask required')
        mask=np.asarray(manual,dtype=float)
        if not np.isfinite(mask).all() or mask.min()<0 or mask.max()>1:raise ValueError('Mask must lie in [0,1]')
        values=cv2.remap(mask[...,0] if mask.ndim==3 else mask,x,y,cv2.INTER_LINEAR).mean(1)
        if mode=='manual':score=values
        else:
            if mask.ndim!=3 or mask.shape[2]!=2:raise ValueError('Override expects value + alpha channels')
            alpha=cv2.remap(mask[...,1],x,y,cv2.INTER_LINEAR).mean(1)
            score=score*(1-alpha)+values*alpha
    scalar=np.ones(len(q)) if mode=='uniform' else 1+gain*score
    metric=np.broadcast_to(np.eye(2),(len(q),2,2)).copy()
    if mode=='anisotropic':
        outer=direction[:,:,None]*direction[:,None,:]
        # Equal trace to automatic isotropic weighting: isolate directionality.
        # Painting a stiffness override must not invent a stroke direction in
        # a textureless region. Direction confidence remains image-derived.
        ratio=anisotropy*directional_confidence
        metric=(1-ratio)[:,None,None]*metric+2*ratio[:,None,None]*outer
    return scalar,metric,dict(field=field,score=score,direction=direction,coherence=coherence)
