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
    # Work only in the mouth bounding box; preserve full-resolution coverage.
    x0=max(0,int(np.floor(p[:14,0].min()))-2);x1=min(w,int(np.ceil(p[:14,0].max()))+3)
    y0=max(0,int(np.floor(p[:14,1].min()))-2);y1=min(h,int(np.ceil(p[:14,1].max()))+3)
    yy,xx=np.mgrid[y0:y1,x0:x1]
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
    jaw=0.;lateral=0.
    if len(p)>=18:
        jaw=float(np.mean((p[14:18]-model['source_controls'][14:18])@basis[:,1]))
        lateral=float(np.mean((p[14:18]-model['source_controls'][14:18])@basis[:,0]))
    jaw=max(0.,jaw)
    # A simple hinged jaw projection supplies descent, recession and changing
    # crown height. Upper teeth remain attached to the skull, not the lips.
    angle=np.arctan2(jaw,width*.55)
    projection=np.cos(angle)
    cavity=np.maximum(model['enamel']*[.23,.17,.14],[12,7,5])
    recess=(.82+.18*np.clip((y-top)/np.maximum(bottom-top,1),0,1))
    interior=np.broadcast_to(cavity,(*x.shape,3)).copy()*recess[...,None]
    tooth_mask=np.zeros_like(x,dtype=float)
    # Projected widths narrow towards the back of a curved dental arch.
    # Central/lateral incisors, canines, then a small visible premolar.
    for lower_row in [True,False]:
        widths=np.array([.052,.069,.082,.108,.108,.082,.069,.052])
        if lower_row:widths=np.array([.052,.064,.073,.078,.078,.073,.064,.052])
        edges=np.r_[0,np.cumsum(widths)];edges-=edges[-1]/2
        for i in range(8):
            cx=(edges[i]+edges[i+1])/2
            depth=(abs(cx)/.34)**2
            half=widths[i]*width*.5
            canine=i in [1,6]
            central=i in [3,4]
            crown=width*((.105 if central else .091)+(.018 if canine else 0))
            if lower_row:crown*=.76
            px=(x-lateral*.7 if lower_row else x)
            q=(px-cx*width)/half
            # Rounded incisal corners, slight length variation, and a pointed
            # canine tip instead of a continuous straight bottom edge.
            rounding=width*.009*np.clip((np.abs(q)-.55)/.45,0,1)**2
            tip=width*.011*np.clip(1-np.abs(q),0,1) if canine else 0.
            if lower_row:
                incisal=rest_height+width*(.066+.024*depth)+jaw-width*.06*np.sin(angle)+rounding-tip*.65
                v=(incisal+crown*projection-y)/max(crown*projection,1e-6)
            else:
                incisal=rest_height+width*(.055-.024*depth)+(width*.003 if central else 0)-rounding+tip
                v=(y-(incisal-crown))/crown
            # Crown narrows at its neck. Each separate silhouette creates an
            # interdental embrasure, rather than painted-on vertical lines.
            taper=.94+.06*np.clip(v,0,1)
            side=(taper-np.abs(q))*half
            vertical=np.minimum(v,1-v)*crown*(projection if lower_row else 1)
            mask=np.clip(np.minimum(side,vertical)/.65+.5,0,1)
            # Convex surface normal, arch recession, gum shadow and a small
            # broad highlight give crowns volume without glossy white strips.
            convex=np.sqrt(np.clip(1-(q/np.maximum(taper,.01))**2,0,1))
            shade=(.72+.22*convex-.16*depth+.03*(-q))
            shade*=.78+.22*np.clip(v/.45,0,1)
            if lower_row:shade*=.79-.10*np.sin(angle)
            detail=model['detail'];dh,dw=detail.shape[:2]
            tex=cv2.remap(detail,((px/width+.5)*(dw-1)).astype('float32'),
                (np.clip(v,0,1)*(dh-1)).astype('float32'),cv2.INTER_LINEAR)
            color=np.clip(model['enamel']*shade[...,None]+tex,0,255)
            interior=interior*(1-mask[...,None])+color*mask[...,None]
            tooth_mask=np.maximum(tooth_mask,mask)
    # The upper lip casts a soft shadow over the crowns and interior.
    shadow=.78+.22*(1-np.exp(-np.maximum(y-top,0)/max(width*.025,.5)))
    interior*=shadow[...,None]
    original=warped[y0:y1,x0:x1]
    painted=original*(1-alpha[...,None])+interior*alpha[...,None]
    result=warped.copy();result[y0:y1,x0:x1]=np.clip(np.round(painted),0,255).astype('uint8')
    full_alpha=empty.copy();full_alpha[y0:y1,x0:x1]=alpha
    full_teeth=empty.copy();full_teeth[y0:y1,x0:x1]=alpha*tooth_mask
    return result,full_alpha,full_teeth
