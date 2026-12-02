"""Deterministic dental arches with painted texture and lip occlusion.

No learned image generator, external tooth assets, or per-portrait drawing.
Unobserved anatomy is a geometric prior, not a recovered dental identity.
"""
import cv2
import numpy as np


def fit_dental_model(source, controls, allow_observed_enamel=False):
    p=np.asarray(controls,dtype=float)
    center=(p[0]+p[6])/2
    width=float(np.linalg.norm(p[6]-p[0]))
    tangent=(p[6]-p[0])/width
    basis=np.stack((tangent,[-tangent[1],tangent[0]]),axis=1)
    # Sample a fixed neighborhood of painted skin, avoiding the mouth itself.
    u,v=np.meshgrid(np.linspace(-.6,.6,256),np.linspace(-.45,-.12,64))
    xy=center+(np.stack((u,v),axis=-1)*width)@basis.T
    texture=cv2.remap(source,xy[...,0].astype('float32'),xy[...,1].astype('float32'),cv2.INTER_LINEAR).astype(float)
    reference=np.percentile(texture.reshape(-1,3),80,axis=0)
    luminance=float(reference@[.2126,.7152,.0722])
    enamel=.5*reference+.5*luminance
    enamel=np.clip(enamel*.94,15,235)
    # Conservative automatic reuse of observed bright, low-chroma interior.
    xx=np.linspace(0,1,256)
    upper=np.column_stack([np.interp(xx,np.linspace(0,1,7),p[:7,k]) for k in range(2)])
    lower=np.column_stack([np.interp(xx,np.linspace(0,1,7),p[7:14,k]) for k in range(2)])
    fraction=np.linspace(.15,.65,32)[:,None,None]
    coords=upper[None]*(1-fraction)+lower[None]*fraction
    observed=cv2.remap(source,coords[...,0].astype('float32'),coords[...,1].astype('float32'),cv2.INTER_LINEAR).astype(float)
    light=observed@np.array([.2126,.7152,.0722])
    chroma=np.ptp(observed,axis=-1)/np.maximum(light,1)
    source_gap=float(np.mean((p[9:12]-p[2:5])@basis[:,1]))
    candidates=(light>max(luminance*.95,65))&(chroma<.35)
    # Painted highlights can resemble enamel (notably Van Gogh's green lip).
    # Keep extraction opt-in; the painting pipeline uses the geometric prior.
    reuse=allow_observed_enamel and source_gap>width*.035 and candidates.mean()>.12
    if reuse:
        enamel=np.median(observed[candidates],axis=0)*.9
        texture=observed
    detail=np.clip(texture-cv2.GaussianBlur(texture,(0,0),3),-10,10)*.3
    return dict(center=center,width=width,basis=basis,enamel=enamel,
                detail=detail.astype('float32'),source_controls=p.copy(),
                observed_enamel=bool(reuse),source_gap=source_gap)


def render_dental_interior(warped, solved_controls, model, closure=0.):
    """Rasterize fixed upper / jaw-attached lower arches behind solved lips.

    All alpha is zero outside the mouth. Appearance is sampled in fixed dental
    coordinates, never randomized or resized to each frame's opening.
    """
    if not 0<=closure<=1:raise ValueError('closure must lie in [0,1]')
    h,w=warped.shape[:2];empty=np.zeros((h,w),dtype=float)
    if closure==1:return warped.copy(),empty,empty.copy()
    p=np.asarray(solved_controls);basis=model['basis'];width=model['width']
    local=(p-model['center'])@basis
    if np.any(np.diff(local[:7,0])<=0) or np.any(np.diff(local[7:14,0])<=0):
        raise ValueError('Dental renderer requires monotone lip contours')
    yy,xx=np.mgrid[:h,:w]
    xy=(np.stack((xx,yy),axis=-1)-model['center'])@basis
    x,y=xy[...,0],xy[...,1]
    top=np.interp(x,local[:7,0],local[:7,1]);bottom=np.interp(x,local[7:14,0],local[7:14,1])
    if np.any(bottom<top-1e-6):raise ValueError('Crossed lip contours')
    edge=np.minimum(y-top,bottom-y)
    alpha=np.clip((edge-.25)/.8,0,1)
    alpha*=((x>=max(local[0,0],local[7,0]))&(x<=min(local[6,0],local[13,0])))
    alpha*=1-closure
    # Source-relative coordinates: upper jaw does not follow the moving lip.
    u=x/width
    source_local=(model['source_controls']-model['center'])@basis
    rest_height=float(np.median((source_local[2:5,1]+source_local[9:12,1])/2))
    jaw=0.
    if len(p)>=18:
        jaw=float(np.mean((p[14:18]-model['source_controls'][14:18])@basis[:,1]))
    jaw=max(0.,jaw)
    arch=np.clip(1-(u/.43)**2,0,1)
    # Very shallow scallops; subtle divisions avoid a white rectangular strip.
    phase=(u/.105+.5)%1-.5
    scallop=.004*width*(1-(phase*2)**2)
    upper_bottom=rest_height+width*(.025+.024*arch)+scallop
    upper_top=upper_bottom-width*.125
    lower_top=rest_height+width*(.085+.018*(1-arch))+jaw-scallop*.5
    lower_bottom=lower_top+width*.075
    side=(.41-np.abs(u))*width
    def coverage(a,b):
        return np.clip(np.minimum(np.minimum(y-a,b-y),side)/.65,0,1)
    upper=coverage(upper_top,upper_bottom)
    lower=coverage(lower_top,lower_bottom)
    # Fixed material coordinates for each dental arch.
    def material(level,brightness):
        detail=model['detail'];dh,dw=detail.shape[:2]
        tex=cv2.remap(detail,((u+.5)*(dw-1)).astype('float32'),
            (np.clip((y-level)/(.125*width),0,1)*(dh-1)).astype('float32'),cv2.INTER_LINEAR)
        seam=np.exp(-((np.abs(phase)-.5)/.035)**2)*.10
        shade=(.72+.23*arch-seam)*brightness
        return np.clip(model['enamel']*shade[...,None]+tex,0,255)
    upper_rgb=material(upper_top,1.)
    lower_rgb=material(lower_top,.74)
    cavity=np.maximum(model['enamel']*[.23,.17,.14],[12,7,5])
    interior=np.broadcast_to(cavity,(h,w,3)).copy()
    interior=interior*(1-lower[...,None])+lower_rgb*lower[...,None]
    interior=interior*(1-upper[...,None])+upper_rgb*upper[...,None]
    result=warped*(1-alpha[...,None])+interior*alpha[...,None]
    return np.clip(np.round(result),0,255).astype('uint8'),alpha,alpha*np.maximum(upper,lower)
