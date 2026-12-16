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


def stroke_units(image,field=None,seed_window=7,smooth_sigma=1.):
    """Segment the painting into stroke-like units by watershed.

    Seeds are local minima of gradient energy within ``seed_window`` pixels
    (stroke interiors), so units are roughly that size; the flood runs on
    the lightly blurred painting, so unit borders settle on colour edges between
    strokes. Returns an int label image (>=1) and the 8-connected border mask.
    Units are image regions bounded by paint edges. They approximate strokes or
    stroke clusters; they are not a recovered painting order or true strokes.
    """
    field=structure_field(image) if field is None else field
    strength=cv2.GaussianBlur(field['strength'],(0,0),smooth_sigma)
    window=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(seed_window,seed_window))
    seeds=(strength<=cv2.erode(strength,window)).astype(np.uint8)
    count,markers=cv2.connectedComponents(seeds,connectivity=8)
    if markers.max()<2:raise ValueError('Too few stroke seeds')
    blurred=cv2.GaussianBlur(np.ascontiguousarray(image[...,::-1]),(0,0),1.)
    labels=cv2.watershed(blurred,markers.astype(np.int32))
    border=labels<=0
    # Give border pixels the label of the nearest unit so every pixel has one.
    _,nearest=cv2.distanceTransformWithLabels(border.astype(np.uint8),cv2.DIST_L2,3,labelType=cv2.DIST_LABEL_PIXEL)
    lookup=np.zeros(nearest.max()+1,np.int32);lookup[nearest[~border]]=labels[~border]
    return lookup[nearest],border


def smooth_along_strokes(values,direction,half_length,step=1.,median=False):
    """Average ``values`` along the stroke tangent (a short line integral).

    Paint texture inside one stroke runs along it, so averaging along the
    tangent removes bristle streaks and canvas weave while leaving the edges
    between neighbouring strokes sharp. With ``median`` the samples along the
    line are combined by their median instead of their mean, which also keeps
    the two ends of a stroke sharp. ``direction`` is sign-ambiguous; each walk
    keeps the sign that agrees with its previous step.
    """
    h,w=direction.shape[:2]
    values=np.asarray(values,np.float32)
    dx=np.ascontiguousarray(direction[...,0],np.float32);dy=np.ascontiguousarray(direction[...,1],np.float32)
    gx,gy=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32))
    samples=[values]
    for sign in (1.,-1.):
        x,y=gx.copy(),gy.copy();px,py=sign*dx,sign*dy
        for _ in range(int(round(half_length/step))):
            x+=step*px;y+=step*py
            nx=cv2.remap(dx,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            ny=cv2.remap(dy,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            flip=np.where(nx*px+ny*py<0,-1.,1.).astype(np.float32)
            norm=np.maximum(np.hypot(nx,ny),1e-6)
            px,py=flip*nx/norm,flip*ny/norm
            sample=cv2.remap(values,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).reshape(values.shape)
            if median:samples.append(sample)
            else:samples[0]=samples[0]+sample
    if median:return np.median(np.stack(samples),axis=0)
    return samples[0]/(1+2*int(round(half_length/step)))


def _region_tables(labels,count,colour,steps,theta2):
    """Additive moments per region, and for each pair of neighbours the shared border's length and the
    summed colour step across it. ``steps`` holds the colour difference between each pixel and its
    right-hand and lower neighbour, so only the change across a border counts, not edges running beside it."""
    flat=labels.ravel()
    yy,xx=np.mgrid[:labels.shape[0],:labels.shape[1]]
    columns=[np.ones(flat.size),colour[...,0].ravel(),colour[...,1].ravel(),colour[...,2].ravel(),xx.ravel(),yy.ravel(),
             (xx*xx).ravel(),(xx*yy).ravel(),(yy*yy).ravel(),np.cos(theta2).ravel(),np.sin(theta2).ravel()]
    moments=np.stack([np.bincount(flat,weights=c.astype(np.float64),minlength=count) for c in columns],axis=1)
    neighbours=[dict() for _ in range(count)]
    for a,b,e in [(labels[:,:-1],labels[:,1:],steps[0]),(labels[:-1],labels[1:],steps[1])]:
        differ=a!=b
        lo=np.minimum(a[differ],b[differ]).astype(np.int64);hi=np.maximum(a[differ],b[differ]).astype(np.int64)
        key,inverse=np.unique(lo*count+hi,return_inverse=True)
        length=np.bincount(inverse);strength=np.bincount(inverse,weights=e[differ])
        for k,l,s in zip(key.tolist(),length.tolist(),strength.tolist()):
            i,j=divmod(k,count)
            if j in neighbours[i]:
                neighbours[i][j][0]+=l;neighbours[i][j][1]+=s
            else:
                neighbours[i][j]=neighbours[j][i]=[l,s]
    return moments,neighbours


def _extent(m):
    """Length along and width across a region's mean tangent, as the sides of the box with the same moments."""
    area=m[0];cx,cy=m[4]/area,m[5]/area
    cxx=m[6]/area-cx*cx;cxy=m[7]/area-cx*cy;cyy=m[8]/area-cy*cy
    angle=.5*np.arctan2(m[10],m[9]);c,s=np.cos(angle),np.sin(angle)
    along=c*c*cxx+2*c*s*cxy+s*s*cyy;across=s*s*cxx-2*c*s*cxy+c*c*cyy
    return np.sqrt(12*max(along,1/12)),np.sqrt(12*max(across,1/12))


def _flood(colour,markers):
    """Watershed of an 8-bit colour image from integer markers (OpenCV floods across the smallest
    colour steps first, so borders settle on colour edges); every pixel gets a marker label."""
    result=cv2.watershed(colour,markers.astype(np.int32))
    hole=result<=0
    _,nearest=cv2.distanceTransformWithLabels(hole.astype(np.uint8),cv2.DIST_L2,3,labelType=cv2.DIST_LABEL_PIXEL)
    lookup=np.zeros(nearest.max()+1,np.int32);lookup[nearest[~hole]]=result[~hole]
    return lookup[nearest]


def stroke_dabs(image,stroke_width=9.,colour_tolerance=9.,max_aspect=6.,min_contrast=7.,min_elongation=1.3,edge_weight=1.5,smooth_length=.6,line_filter=.5):
    """Segment the painting into units meant to match single visible dabs of paint.

    ``stroke_width`` is the expected width of one stroke in pixels of ``image``;
    pass a copy of the painting large enough that this is several pixels (the
    512-pixel working canvases are too small: a Van Gogh stroke is 2-3 px wide
    there). Steps: (1) tangent field from the structure tensor at the stroke
    scale; (2) colour averaged a short way along the tangent, so bristle
    texture inside a stroke is removed and edges between strokes stay; (3) a
    fine watershed of the colour-edge strength, giving fragments smaller than a
    stroke; (4) greedy merging of neighbouring fragments of similar colour,
    cheapest first, where a merge is refused if the result would be wider than
    a stroke across the tangent or longer than ``max_aspect`` stroke widths
    along it, so merging is easy along a stroke and hard across strokes;
    (5) leftover slivers join their closest neighbour and borders are re-settled
    on the edge map.

    Returns ``labels`` (int, >=1), the border mask, and per-unit ``stats``
    (arrays indexed by label): area, length and width along/across the local
    tangent, elongation, colour contrast against neighbours, and ``resolved``:
    True for units that are both elongated along the tangent and separated
    from their neighbours by a visible colour step (CIELAB difference of at
    least ``min_contrast``). Units that are not resolved are blended paint or
    flat colour, not strokes; do not draw them as strokes.
    ``stats['resolved_area_fraction']`` says how much of the picture is covered
    by resolved units; see ``stroke_verdict``. Units are image regions, not a
    recovered painting order: one unit may hold several overlapping strokes of
    one colour, a wide stroke with bristle streaks may be split lengthwise, and
    on a cracked paint film some resolved units follow cracks, not brushwork.
    """
    import heapq
    rgb=np.ascontiguousarray(image)
    if rgb.ndim!=3 or rgb.shape[2]!=3 or rgb.dtype!=np.uint8:raise ValueError('uint8 RGB image required')
    if not stroke_width>=3:raise ValueError('Stroke width must be at least 3 px; use a larger copy of the painting')
    w=float(stroke_width)
    field=structure_field(rgb,derivative_sigma=max(.8,w/8),integration_sigma=w*.6)
    # A median filter narrower than a stroke removes hairlines (cracks in the paint film, single bristle
    # marks) that would otherwise be taken for stroke edges; anything a stroke wide survives it.
    size=int(line_filter*w)|1
    lab=cv2.cvtColor(cv2.medianBlur(rgb,size) if size>=3 else rgb,cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[...,0]*=100/255.;lab[...,1:]-=128.
    base=cv2.GaussianBlur(lab,(0,0),max(.6,w/12))
    smooth=smooth_along_strokes(base,field['direction'],smooth_length*w,step=max(1.,w/6),median=True)
    gx=cv2.Sobel(smooth,cv2.CV_32F,1,0,ksize=3)/8;gy=cv2.Sobel(smooth,cv2.CV_32F,0,1,ksize=3)/8
    edge=np.sqrt((gx*gx+gy*gy).sum(-1))
    # Colour step between neighbouring pixels. A real stroke edge shows both before and after the smoothing
    # along the tangent; bristle marks show only before it, and mistakes of the tangent field where strokes
    # meet show only after it, so the smaller of the two is used.
    steps=[np.minimum(np.linalg.norm(np.diff(base,axis=axis),axis=-1),np.linalg.norm(np.diff(smooth,axis=axis),axis=-1)) for axis in (1,0)]
    tangent=field['direction'];theta2=2*np.arctan2(tangent[...,1],tangent[...,0])
    # Fine over-segmentation: seeds at edge-strength minima, a third of a stroke apart.
    size=max(3,int(round(w/3))|1)
    low=cv2.GaussianBlur(edge,(0,0),max(.7,w/10))
    # A minimum that sits on an edge (stronger than its surroundings) would seed a sliver of in-between
    # colour along the border of two strokes, so seeds are kept only where the edge map is locally low.
    seeds=((low<=cv2.erode(low,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(size,size))))&(low<=cv2.GaussianBlur(low,(0,0),w))).astype(np.uint8)
    count,markers=cv2.connectedComponents(seeds,connectivity=8)
    if count<3:raise ValueError('Too few stroke seeds')
    picture=np.clip(smooth*[2.55,1,1]+[0,128,128],0,255).astype(np.uint8)
    fragments=_flood(picture,markers)-1
    n=int(fragments.max())+1
    moments,neighbours=_region_tables(fragments,n,base,steps,theta2)

    def cost(a,b):
        ma,mb=moments[a],moments[b]
        difference=float(np.linalg.norm(ma[1:4]/ma[0]-mb[1:4]/mb[0]))
        boundary=neighbours[a][b]
        # A colour step across the shared border counts like a colour difference between the two regions.
        value=max(difference,edge_weight*boundary[1]/boundary[0])
        if value>=colour_tolerance:return None
        length,width=_extent(ma+mb)
        if width>1.25*w or length>max_aspect*w:return None
        return value

    def merge(a,b):
        if len(neighbours[a])<len(neighbours[b]):a,b=b,a
        moments[a]+=moments[b];alive[b]=False;parent[b]=a;version[a]+=1
        del neighbours[a][b]
        for other,(l,s) in neighbours[b].items():
            if other==a:continue
            del neighbours[other][b]
            if other in neighbours[a]:
                neighbours[a][other][0]+=l;neighbours[a][other][1]+=s
            else:
                neighbours[a][other]=[l,s]
            neighbours[other][a]=neighbours[a][other]
        neighbours[b]={}
        return a

    parent=np.arange(n);version=np.zeros(n,np.int64);alive=moments[:,0]>0
    heap=[]
    for a in range(n):
        for b in neighbours[a]:
            if a<b:
                c=cost(a,b)
                if c is not None:heap.append((c,a,b,0,0))
    heapq.heapify(heap)
    while heap:
        c,a,b,va,vb=heapq.heappop(heap)
        if not(alive[a] and alive[b]) or version[a]!=va or version[b]!=vb:continue
        a=merge(a,b)
        for other in neighbours[a]:
            c=cost(a,other)
            if c is not None:heapq.heappush(heap,(c,a,other,int(version[a]),int(version[other])))
    # Slivers and specks left over (thinner than a third of a stroke, or smaller than half a
    # stroke-width square) are not strokes: give each to the neighbour closest in colour.
    def leftover(i):
        return moments[i,0]<.5*w*w or _extent(moments[i])[1]<.3*w
    queue=sorted((i for i in np.flatnonzero(alive) if leftover(i)),key=lambda i:moments[i,0])
    while queue:
        i=queue.pop(0)
        if not alive[i] or not neighbours[i] or not leftover(i):continue
        mean=moments[i,1:4]/moments[i,0]
        kept=merge(i,min(neighbours[i],key=lambda o:float(np.linalg.norm(mean-moments[o,1:4]/moments[o,0]))))
        if leftover(kept):queue.append(kept)
    root=parent.copy()
    for i in range(n):
        j=i
        while root[j]!=j:j=root[j]
        root[i]=j
    merged=root[fragments]+1
    # Re-settle borders: shrink every unit a little and flood again, which removes hair-thin spurs.
    inner=np.ones(merged.shape,np.uint8)
    inner[:,:-1][merged[:,:-1]!=merged[:,1:]]=0;inner[:-1][merged[:-1]!=merged[1:]]=0
    inner[:,1:][merged[:,:-1]!=merged[:,1:]]=0;inner[1:][merged[:-1]!=merged[1:]]=0
    core=cv2.distanceTransform(inner,cv2.DIST_L2,3)>max(1.,.12*w)
    settled=_flood(picture,np.where(core,merged,0))
    present,labels=np.unique(settled,return_inverse=True)
    labels=(labels.reshape(settled.shape)+1).astype(np.int32)
    units=len(present)+1
    moments,neighbours=_region_tables(labels,units,base,steps,theta2)
    border=np.zeros(labels.shape,bool)
    border[:,:-1]|=labels[:,:-1]!=labels[:,1:];border[:-1]|=labels[:-1]!=labels[1:]
    stats=dict(area=moments[:,0].copy(),length=np.zeros(units),width=np.zeros(units),contrast=np.zeros(units),
               centroid=np.zeros((units,2)),angle=np.zeros(units))
    for i in range(1,units):
        m=moments[i]
        stats['length'][i],stats['width'][i]=_extent(m)
        stats['centroid'][i]=m[4]/m[0],m[5]/m[0];stats['angle'][i]=.5*np.arctan2(m[10],m[9])
        if neighbours[i]:
            mean=m[1:4]/m[0];total=sum(l for l,_ in neighbours[i].values())
            stats['contrast'][i]=sum(l*np.linalg.norm(mean-moments[o][1:4]/moments[o][0]) for o,(l,_) in neighbours[i].items())/total
    stats['elongation']=stats['length']/np.maximum(stats['width'],1e-9)
    stats['resolved']=((stats['elongation']>=min_elongation)&(stats['contrast']>=min_contrast)&
                       (stats['width']>=.3*w)&(stats['width']<=1.25*w)&(stats['area']>=.5*w*w))
    stats['resolved'][0]=False
    stats['resolved_area_fraction']=float(stats['area'][stats['resolved']].sum()/labels.size)
    stats['stroke_width']=w
    return labels,border,stats


def stroke_verdict(resolved_area_fraction):
    """Plain-language reading of how much of a painting resolves into single strokes.

    The two cut-offs (40% and 20% of the area in resolved units) were chosen after looking at ten
    paintings (runs/stroke-dabs-001); they are a reading aid, not a calibrated detector. Below the
    lower cut-off the few units that pass follow shading edges, outlines or cracks, not brushwork.
    """
    if resolved_area_fraction>=.4:return 'individual strokes resolved'
    if resolved_area_fraction>=.2:return 'some strokes resolved; much of the paint is blended'
    return 'no individual strokes to find'


def triangle_stiffness(image,points,triangles,mode='auto',manual=None,gain=4.,anisotropy=.8,override=None,detail=None,stroke_width=9.):
    if not np.isfinite(gain) or gain<0 or not 0<=anisotropy<1:raise ValueError('Invalid stiffness parameters')
    if mode not in ['uniform','manual','auto','anisotropic','override','stroke_units','stroke_dabs']:raise ValueError('Unknown stiffness mode')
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
    extra={}
    if mode=='stroke_units':
        # Stroke-unit rigidity: a triangle whose corners and centre lie in one
        # unit is stroke interior and is stiffened by that unit's texture
        # confidence. Triangles that straddle a unit border are seams and keep
        # the base stiffness, so deformation is routed between strokes.
        labels,border=stroke_units(image,field)
        h,w=labels.shape
        probes=np.concatenate([q,q.mean(1,keepdims=True)],axis=1)
        px=np.clip(np.round(probes[...,0]).astype(int),0,w-1);py=np.clip(np.round(probes[...,1]).astype(int),0,h-1)
        unit=labels[py,px];interior=(unit==unit[:,:1]).all(1)
        # Unit confidence: 75th percentile of pixel confidence inside the unit.
        order=np.argsort(labels.ravel(),kind='stable');sorted_labels=labels.ravel()[order];values=field['confidence'].ravel()[order]
        starts=np.flatnonzero(np.r_[True,sorted_labels[1:]!=sorted_labels[:-1]]);ends=np.r_[starts[1:],len(order)]
        unit_confidence=np.zeros(labels.max()+1)
        for a,b in zip(starts,ends):unit_confidence[sorted_labels[a]]=np.percentile(values[a:b],75)
        score=np.where(interior,unit_confidence[unit[:,-1]],0.)
        scale=max(float(np.percentile(score[interior],90)) if interior.any() else 0.,1e-9)
        score=np.clip(score/scale,0,1)
        scalar=1+gain*score
        extra=dict(unit_labels=labels,unit_border=border,interior=interior,triangle_unit=unit[:,-1])
    if mode=='stroke_dabs':
        # Stroke-dab rigidity: units are found on ``detail``, a larger copy of the same view (strokes are
        # too thin to segment on the working canvas). A triangle whose corners and centre lie in one
        # resolved dab is stroke interior and takes that dab's stiffness; a triangle that touches a
        # resolved dab but straddles its border is a seam and keeps the base stiffness. Where the paint
        # does not resolve into dabs, the confidence weighting of the directional mode is kept.
        detail=image if detail is None else np.asarray(detail)
        labels,border,stats=stroke_dabs(detail,stroke_width=stroke_width)
        h,w=labels.shape;scale=np.array([(w-1)/(image.shape[1]-1),(h-1)/(image.shape[0]-1)])
        probes=np.concatenate([q,q.mean(1,keepdims=True)],axis=1)*scale
        px=np.clip(np.round(probes[...,0]).astype(int),0,w-1);py=np.clip(np.round(probes[...,1]).astype(int),0,h-1)
        unit=labels[py,px];resolved=stats['resolved'][unit]
        interior=(unit==unit[:,:1]).all(1)&resolved[:,0]
        seam=resolved.any(1)&~interior
        level=float(np.percentile(score,90))
        score=np.where(interior,np.maximum(score,level),np.where(seam,0.,score))
        scalar=1+gain*score
        extra=dict(unit_labels=labels,unit_border=border,unit_stats=stats,interior=interior,seam=seam,triangle_unit=unit[:,-1])
    metric=np.broadcast_to(np.eye(2),(len(q),2,2)).copy()
    if mode in ['anisotropic','stroke_units','stroke_dabs']:
        outer=direction[:,:,None]*direction[:,None,:]
        # Equal trace to automatic isotropic weighting: isolate directionality.
        # Painting a stiffness override must not invent a stroke direction in
        # a textureless region. Direction confidence remains image-derived.
        ratio=anisotropy*directional_confidence
        metric=(1-ratio)[:,None,None]*metric+2*ratio[:,None,None]*outer
    return scalar,metric,dict(field=field,score=score,direction=direction,coherence=coherence,**extra)
