"""Procedural closed 3D crowns, hinged mandible, and depth-buffer rendering.

Normalized mouth-width coordinates: x right, y down, z away from viewer.
Geometry is fit once per portrait, including its requested motion envelope.
"""
import cv2
import numpy as np


def arch_mesh(lower=False):
    vertices=[];faces=[];tooth_ids=[]
    # Seven teeth on each side: central/lateral incisor, canine, two premolars,
    # two molars. The rear crowns curve into depth instead of ending at canines.
    angles=np.array([.105,.295,.475,.665,.855,1.06,1.285])
    widths=[.132,.108,.103,.112,.119,.139,.145]
    for side in [-1,1]:
        for kind,angle in enumerate(angles):
            theta=side*angle
            center=np.array([.66*np.sin(theta),0,.46*(1-np.cos(theta))])
            tangent=np.array([np.cos(theta),0,.70*np.sin(theta)])
            tangent/=np.linalg.norm(tangent)
            outward=np.array([tangent[2],0,-tangent[0]])
            width=widths[kind]*(.92 if lower else 1.)
            height=([.135,.117,.143,.110,.105,.098,.092][kind])*(.78 if lower else 1.)
            depth=[.074,.078,.100,.130,.144,.178,.185][kind]
            edge=(.055-.018*abs(np.sin(theta))) if not lower else (.079+.013*abs(np.sin(theta)))
            if lower:center[0]*=.96
            start=len(vertices);rings=9;segments=20
            for ring in range(rings):
                v=ring/(rings-1)
                # Smooth bulging walls and a narrower gingival neck.
                bulge=.88+.12*np.sin(np.pi*v)
                for j in range(segments):
                    a=2*np.pi*j/segments
                    # Rounded rectangular cross-section, not a flat billboard.
                    sx=np.sign(np.cos(a))*abs(np.cos(a))**.55
                    sz=np.sign(np.sin(a))*abs(np.sin(a))**.65
                    offset=tangent*(sx*width*.5*bulge)+outward*(sz*depth*.5*bulge)
                    rounding=.012*(abs(sx)**6)
                    tip=.016*(1-abs(sx)) if kind==2 else 0.
                    # Molars have actual raised cusps on the occlusal surface.
                    cusp=.007*(np.cos(a*4)+1)/2 if kind>=3 else 0.
                    edge_y=edge+(-rounding+tip+cusp if not lower else rounding-tip-cusp)
                    yy=edge_y-height*(1-v) if not lower else edge_y+height*(1-v)
                    vertices.append(center+offset+[0,yy,0])
            for ring in range(rings-1):
                for j in range(segments):
                    a=start+ring*segments+j;b=start+ring*segments+(j+1)%segments
                    c=a+segments;d=b+segments
                    faces.extend([[a,b,c],[b,d,c]])
                    tooth_ids.extend([kind,kind])
            # Close both ends so oblique views expose real tooth surfaces.
            for ring in [0,rings-1]:
                ids=np.arange(start+ring*segments,start+(ring+1)*segments)
                cap=len(vertices);vertices.append(np.mean(np.array(vertices)[ids],axis=0))
                for j in range(segments):
                    faces.append([cap,int(ids[j]),int(ids[(j+1)%segments])]);tooth_ids.append(kind)
    vertices=np.array(vertices);faces=np.array(faces)
    # Orient each closed crown outward using its own centroid.
    centers=np.repeat(np.arange(14),len(faces)//14)
    tooth_centers=np.array([vertices[i*(rings*segments+2):(i+1)*(rings*segments+2)].mean(0) for i in range(14)])
    q=vertices[faces];norm=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0])
    reverse=np.sum(norm*(q.mean(1)-tooth_centers[centers]),axis=1)<0
    faces[reverse]=faces[reverse][:,[0,2,1]]
    return vertices,faces,np.array(tooth_ids)


def vertex_normals(vertices,faces):
    q=vertices[faces];cross=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0])
    result=np.zeros_like(vertices)
    for i in range(3):np.add.at(result,faces[:,i],cross)
    return result/np.maximum(np.linalg.norm(result,axis=1,keepdims=True),1e-12)


def prepare_scene(model,envelope=None):
    upper=arch_mesh(False);lower=arch_mesh(True)
    p=model['source_controls'];basis=model['basis'];width=model['width']
    local=(p-model['center'])@basis/width
    rest=float(np.median((local[2:5,1]+local[9:12,1])/2))
    # Small portrait-relative camera yaw from the off-center Cupid's bow.
    center_x=float(np.mean(local[[3,10],0]));yaw=float(np.clip(-center_x*1.6,-.3,.3))
    rotation=np.array([[np.cos(yaw),0,np.sin(yaw)],[0,1,0],[-np.sin(yaw),0,np.cos(yaw)]])
    pitch=-.10
    tilt=np.array([[1,0,0],[0,np.cos(pitch),-np.sin(pitch)],[0,np.sin(pitch),np.cos(pitch)]])
    rotation=tilt@rotation
    lo,hi=local[:14,0].min(),local[:14,0].max()
    if envelope is not None:
        projected=(np.asarray(envelope)[:,:14]-model['center'])@basis/width
        lo=min(lo,float(projected[...,0].min()));hi=max(hi,float(projected[...,0].max()))
    camera=3.5
    all_v=np.vstack([upper[0],lower[0]])@rotation.T
    projected=all_v[:,0]*camera/(camera+all_v[:,2])
    # One-time fit covers the largest requested lip span plus a rear reserve.
    scale=max(1.,(hi-lo+.10)/np.ptp(projected))
    offset=(lo+hi)/2-(projected.min()+projected.max())*.5*scale
    model['scene']=dict(upper=upper,lower=lower,rotation=rotation,rest=rest,
                        scale=scale,offset=offset,camera=camera,envelope=(lo,hi))
    return model


def posed_arches(model,controls):
    scene=model['scene'];p=model['source_controls'];width=model['width'];basis=model['basis']
    delta=np.mean((controls[14:18]-p[14:18])@basis,axis=0)/width if len(controls)>=18 else np.zeros(2)
    jaw=max(0.,float(delta[1]));angle=np.arctan2(jaw,.62)
    rotation=np.array([[1,0,0],[0,np.cos(angle),-np.sin(angle)],[0,np.sin(angle),np.cos(angle)]])
    hinge=np.array([0,-.09,.62]);result=[]
    for row in ['upper','lower']:
        v,f,ids=scene[row];v=v.copy()
        if row=='lower':
            v=(v-hinge)@rotation.T+hinge
            v[:,0]+=delta[0]*.75
        v=v@scene['rotation'].T
        v[:,0]*=scene['scale'];v[:,0]+=scene['offset'];v[:,1]+=scene['rest']
        result.append((v,f,ids,row))
    return result


def render_scene(model,controls,bounds,resolution):
    """Perspective triangles with shared z-buffer and interpolated normals."""
    left,top,right,bottom=bounds;w,h=resolution
    bg=np.maximum(model['enamel']*[.22,.15,.12],[12,7,5])
    colors=np.broadcast_to(bg,(h,w,3)).copy();depth=np.full((h,w),np.inf)
    tooth=np.zeros((h,w),dtype=float);camera=model['scene']['camera']
    cache_key=(tuple(bounds),tuple(resolution))
    cache=model.get('_upper_cache')
    if cache is not None and cache[0]==cache_key:
        colors,depth,tooth=[x.copy() for x in cache[1:]]
    light=np.array([-.30,-.45,-1.]);light/=np.linalg.norm(light)
    objects=posed_arches(model,controls)
    local=(controls-model['center'])@model['basis']/model['width']
    for side in [-1,1]:
        corner=float(local[:14,0].min() if side<0 else local[:14,0].max())
        vs=[];fs=[];rows=6;cols=6
        for j,z in enumerate(np.linspace(-.025,.55,cols)):
            x=corner-side*(.018+.12*((z+.025)/.575)**.7)
            upper=np.interp(x,local[:7,0],local[:7,1]);lower=np.interp(x,local[7:14,0],local[7:14,1])
            for y in np.linspace(upper-.08,lower+.08,rows):vs.append([x,y,z])
        for j in range(cols-1):
            for k in range(rows-1):
                a=j*rows+k;fs.extend([[a,a+1,a+rows],[a+1,a+rows+1,a+rows]])
        objects.append((np.array(vs),np.array(fs),None,'cheek'))
    for vertices,faces,ids,row in objects:
        if row=='upper' and cache is not None and cache[0]==cache_key:continue
        normals=vertex_normals(vertices,faces)
        factor=camera/(camera+vertices[:,2])
        projected=vertices[:,:2]*factor[:,None]
        screen=(projected-[left,top])*[w/(right-left),h/(bottom-top)]
        diffuse=np.clip(normals@light,0,1)
        material=(.48+.52*diffuse)*np.exp(-np.maximum(vertices[:,2],0)*1.5)
        if row=='lower':material*=.88
        # Mild source-derived paint variation stays attached to geometry.
        detail=model['detail'];dh,dw=detail.shape[:2]
        tex=cv2.remap(detail,((vertices[:,0]+.8)/1.6*(dw-1)).astype('float32')[:,None],
            (np.clip((vertices[:,1]-model['scene']['rest']+.15)/.3,0,1)*(dh-1)).astype('float32')[:,None],cv2.INTER_LINEAR)[:,0]
        vertex_color=np.clip(model['enamel']*material[:,None]+tex,0,255)
        if row=='cheek':
            vertex_color=np.maximum(model['enamel']*[.32,.18,.14],[17,8,6])[None]*np.exp(-np.maximum(vertices[:,2],0)[:,None]*2)
        q=vertices[faces];face_norm=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0])
        view=q.mean(1)-[0,0,-camera]
        visible=np.sum(face_norm*view,axis=1)<0
        if row=='cheek':visible[:]=True
        for face in faces[visible]:
            xy=screen[face];lo=np.maximum(np.floor(xy.min(0)).astype(int),[0,0]);hi=np.minimum(np.ceil(xy.max(0)).astype(int),[w-1,h-1])
            if np.any(lo>hi):continue
            matrix=(xy[1:]-xy[0]).T;det=np.linalg.det(matrix)
            if abs(det)<1e-9:continue
            yy,xx=np.mgrid[lo[1]:hi[1]+1,lo[0]:hi[0]+1]
            uv=(np.stack([xx+.5,yy+.5],axis=-1)-xy[0])@np.linalg.inv(matrix).T
            bary=np.stack([1-uv.sum(-1),uv[...,0],uv[...,1]],axis=-1)
            inside=(bary>=-1e-8).all(-1)
            # Perspective-correct interpolation, including the depth test.
            weighted=bary/(camera+vertices[face,2]);weighted/=weighted.sum(-1,keepdims=True)
            z=weighted@vertices[face,2];take=inside&(z<depth[yy,xx])
            if not take.any():continue
            x=xx[take];y=yy[take];depth[y,x]=z[take]
            colors[y,x]=weighted[take]@vertex_color[face];tooth[y,x]=float(row!='cheek')
        if row=='upper':model['_upper_cache']=(cache_key,colors.copy(),depth.copy(),tooth.copy())
    return colors,tooth,depth
