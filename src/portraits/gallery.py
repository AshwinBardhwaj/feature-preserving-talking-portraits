"""Portrait-specific rigs for a seven-result gallery; explicit motion provenance."""
import argparse,json,subprocess,time
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter1d
import soundfile as sf

from .arap import Solver
from .articulation import articulation_poses
from .composite import make_interior_patch,textured_interior,compressed_lip_contact
from .dental import fit_dental_model,render_dental_interior
from .dental_v1 import render_dental_interior as render_flat_dental
from .io import digest,save_json
from .learned_motion import features,predict,retarget
from .mesh import triangulate
from .validation import geometry_metrics,passes_geometry,validate_mask
from .warp import inverse_warp

LIP_IDS=[78,80,82,13,312,310,308,78,88,87,14,317,318,308]
OUTER_IDS=[61,40,37,0,267,270,291,61,91,84,17,314,321,291]
EDGE_IDS=[172,150,152,377,379,365]
STABLE_IDS=[33,133,362,263,168,6,197]
ART_CLIPS={'mona_lisa':'03-01-01-01-01-01-04','van_gogh':'03-01-01-01-02-01-07',
           'rembrandt':'03-01-01-01-01-01-05','young_woman':'03-01-01-01-02-01-08'}
TITLES={'mona_lisa':'Mona Lisa','van_gogh':'Van Gogh - Self-Portrait','rembrandt':'Rembrandt - Self-Portrait',
        'young_woman':'Vermeer - Study of a Young Woman','jfk':'John F. Kennedy','eleanor':'Eleanor Roosevelt','obama':'Barack Obama'}


def map_controls(points):
    p=np.asarray(points)[...,:2]
    inner=p[...,LIP_IDS,:]
    outer=p[...,OUTER_IDS,:]
    center=(inner[...,0,:]+inner[...,6,:])/2
    jaw=.78*p[...,[136,152,365,397],:]+.22*center[...,None,:]
    return np.concatenate([inner,jaw,outer],axis=-2)


def regularize_controls(controls):
    p=controls.copy()
    tangent=p[6]-p[0];tangent/=np.linalg.norm(tangent)
    normal=np.array([-tangent[1],tangent[0]])
    for upper,lower in [(slice(0,7),slice(7,14)),(slice(18,25),slice(25,32))]:
        gap=(p[lower]-p[upper])@normal
        change=np.maximum(.9-gap,0)
        p[upper]-=change[:,None]*normal/2;p[lower]+=change[:,None]*normal/2
    if len(np.unique(p.round(5),axis=0))!=32:raise ValueError('Duplicate portrait controls')
    return p


def portrait_controls(name,landmarks):
    controls=map_controls(landmarks)
    correction=Path('data/gallery/portrait_corrections')/(name+'.json')
    if correction.exists():
        data=json.loads(correction.read_text())
        for key,indices in [('inner_upper',slice(0,7)),('inner_lower',slice(7,14)),
                            ('outer_upper',slice(18,25)),('outer_lower',slice(25,32))]:
            controls[indices]=np.asarray(data[key],dtype=float)
        if 'jaw' in data:controls[14:18]=np.asarray(data['jaw'],dtype=float)
    return controls


def build_rig(image,landmarks,controls=None,cheeks=None,spacing_scale=1.):
    controls=regularize_controls(map_controls(landmarks) if controls is None else controls)
    outline=landmarks[EDGE_IDS,:2]
    all_controls=np.vstack([controls,outline] if cheeks is None else [controls,outline,cheeks]);width=np.linalg.norm(controls[6]-controls[0])
    if width<20:raise ValueError('Portrait mouth too small')
    # Convex expanded lower-face support. Every moving triangle is entirely
    # inside this region; collar triangles and the rest of the image are fixed.
    circle=np.stack([np.cos(np.arange(16)*np.pi/8),np.sin(np.arange(16)*np.pi/8)],axis=1)*width*.28
    region=cv2.convexHull((all_controls[:,None,:]+circle).reshape(-1,2).astype(np.float32))[:,0]
    h,w=image.shape[:2];points=list(all_controls)
    for y in np.linspace(0,h-1,18):
        for x in np.linspace(0,w-1,15):
            if min(np.linalg.norm(np.asarray(points)-[x,y],axis=1))>width*.12:
                points.append(np.array([x,y]))
    lo=region.min(0)-width*.1;hi=region.max(0)+width*.1
    spacing=max(3. if spacing_scale==1. else 2.,width*.075*spacing_scale)
    for y in np.arange(max(1,lo[1]),min(h-1,hi[1]),spacing):
        for x in np.arange(max(1,lo[0]),min(w-1,hi[0]),spacing):
            if (min(np.linalg.norm(all_controls-[x,y],axis=1))>width*.12 and
                    min(np.linalg.norm(np.asarray(points)-[x,y],axis=1))>spacing*.65):
                points.append(np.array([x,y]))
    p=np.asarray(points);t=triangulate(p);c=np.arange(len(all_controls))
    inside=np.array([cv2.pointPolygonTest(region,tuple(map(float,q)),False)>0 for q in p])
    anchors=np.unique(t[~inside[t].all(axis=1)].ravel())
    if np.intersect1d(c,anchors).size:raise ValueError('Region collar freezes a control')
    stationary=np.isin(t,anchors).all(axis=1)
    return p,t,c,anchors,stationary,region


def tracked_displacements(data):
    points=data['landmarks'][:,:,:2];times=data['timestamps']
    if not np.isfinite(points).all():raise ValueError('Missing video face tracks')
    controls=map_controls(points)
    width=np.linalg.norm(controls[:,6]-controls[:,0],axis=1)
    gap=np.linalg.norm(controls[:,10]-controls[:,3],axis=1)/width
    # Closed reference is estimated from the lower aperture decile, not assumed
    # to be the first frame (clips may begin mid-articulation).
    reference_ids=np.argsort(gap)[:max(3,len(gap)//10)]
    reference=np.median(points[reference_ids],axis=0)
    center=reference[STABLE_IDS].mean(0);stable=reference[STABLE_IDS]-center
    aligned=[]
    for frame in points:
        origin=frame[STABLE_IDS].mean(0);a=frame[STABLE_IDS]-origin
        u,s,vt=np.linalg.svd(a.T@stable);sign=np.linalg.det(u@vt)
        rotation=u@np.diag([1,sign])@vt
        scale=(s*[1,sign]).sum()/np.sum(a*a)
        aligned.append((frame-origin)@rotation*scale+center)
    controls=map_controls(np.asarray(aligned));neutral=np.median(controls[reference_ids],axis=0)
    tangent=neutral[6]-neutral[0];width=np.linalg.norm(tangent);tangent/=width
    basis=np.stack([tangent,[-tangent[1],tangent[0]]],axis=1)
    displacement=(controls-neutral)@basis/width
    displacement=gaussian_filter1d(displacement,.035/np.median(np.diff(times)),axis=0,mode='nearest')
    return times,displacement


def motion(name,duration=None):
    root=Path('data/gallery')
    if name in ART_CLIPS:
        manifest=json.loads(Path('data/motion/ravdess/prepared/manifest.json').read_text())
        clip=next(c for c in manifest['clips'] if c['id']==ART_CLIPS[name])
        audio=Path(clip['audio_path'].replace('\\','/'));duration=sf.info(audio).duration  # manifest was written on Windows
        times=(np.arange(int(np.ceil(duration*30)))+.5)/30
        query,inverse=np.unique(np.clip(times,0,duration),return_inverse=True)
        with np.load('runs/video-motion-pilot-001/contextual.npz') as model:
            y=predict(model,features(clip['phones'],query))[inverse].reshape(-1,32,2)
        return times,y,audio,dict(method='our trained contextual ridge predictor',
            audio_credit='RAVDESS; Livingstone and Russo; CC BY-NC-SA 4.0',
            speaker='RAVDESS actor '+clip['speaker'],transcript=clip['transcript'],
            utterance=clip['id'],evaluation='demonstration; these actors occur in the pilot training split')
    track={'jfk':'jfk_cropped_tracks.npz','eleanor':'eleanor_tracks.npz','obama':'obama_final_tracks.npz'}[name]
    data=np.load(root/'speech'/track);raw_times,y=tracked_displacements(data)
    audio=root/'speech'/(name+'.wav');duration=sf.info(audio).duration
    times=(np.arange(int(np.ceil(duration*30)))+.5)/30
    interpolated=np.column_stack([np.interp(times,raw_times,column) for column in y.reshape(len(y),-1).T]).reshape(-1,32,2)
    clip=next(c for c in json.loads((root/'speech/clips.json').read_text()) if c['id']==name)
    return times,interpolated,audio,dict(method='video-guided motion from the real speaker; not learned audio inference',
        annotation_tool='MediaPipe Face Landmarker; pretrained visual annotations only',
        source_video=clip['source'],source_start_seconds=clip['start'],
        speaker=TITLES[name],transcript=clip['transcript'],audio_credit='Original archival recording; no voice synthesis',
        track_sha256=digest(root/'speech'/track))


def targets_from_motion(displacements,controls,outline,portrait_gain=1.5,jaw_mode='tracked'):
    poses,width,normal,_=articulation_poses(controls)
    tangent=np.array([normal[1],-normal[0]])
    basis=np.stack([tangent,normal],axis=1)
    center=(controls[0]+controls[6])/2
    local=(controls-center)@basis
    count=len(displacements)
    shape=np.broadcast_to(local,(count,32,2)).copy()
    # Transfer articulation descriptors rather than another person's absolute
    # lip anatomy. The same lip-width/opening trajectories drive every portrait;
    # rim thickness and asymmetry come from its own observed source contour.
    width_change=np.mean(displacements[:,[6,13],0],axis=1)-np.mean(displacements[:,[0,7],0],axis=1)
    width_scale=1+.25*np.tanh(portrait_gain*width_change/.25)
    opening=np.maximum(np.mean(displacements[:,9:12,1]-displacements[:,2:5,1],axis=1),0)*portrait_gain
    opening=.45*np.tanh(opening/.45)*width
    profile=np.sin(np.linspace(0,np.pi,7))**.8
    gap=np.maximum(np.maximum((local[7:14,1]-local[:7,1])*.16,.6),opening[:,None]*profile)
    middle=(local[:7]+local[7:14])/2
    shape[:,:7,0]=middle[:,0]*width_scale[:,None]
    shape[:,7:14,0]=shape[:,:7,0]
    shape[:,:7,1]=middle[:,1]-.25*gap
    shape[:,7:14,1]=middle[:,1]+.75*gap
    for inner,outer,sign in [(slice(0,7),slice(18,25),-1),(slice(7,14),slice(25,32),1)]:
        offset=local[outer]-local[inner]
        offset[1:-1,1]=sign*np.maximum(sign*offset[1:-1,1],.8)
        shape[:,outer]=shape[:,inner]+offset[None]
    for u,l,iu,il in [(18,25,0,7),(24,31,6,13)]:
        offset=(local[u]+local[l]-local[iu]-local[il])/2
        mid=(shape[:,iu]+shape[:,il])/2+offset
        shape[:,u]=mid+[0,-.5];shape[:,l]=mid+[0,.5]
    targets=shape@basis.T+center
    raw_jaw=retarget(displacements*portrait_gain,controls)
    targets[:,14:18]=raw_jaw[:,14:18]
    # A bounded chin follows the same jaw gesture; the rest of the painting is
    # protected by the stationary collar rather than a global deformation.
    delta=targets[:,14:18]-controls[14:18]
    norm=np.linalg.norm(delta,axis=-1,keepdims=True);limit=width*.11
    targets[:,14:18]=controls[14:18]+delta*(limit*np.tanh(norm/limit)/np.maximum(norm,1e-12))
    if jaw_mode=='opening_coupled':
        # Low-resolution, oblique archival tracking can move a side-jaw point
        # upward through the lower lip. Retarget its central opening descriptor
        # instead of transferring this unreliable lateral anatomy.
        central=np.mean(targets[:,15:17]-controls[15:17],axis=1)@normal
        descent=np.maximum(central,.4*opening)
        targets[:,14:18]=controls[14:18]+descent[:,None,None]*normal
    elif jaw_mode!='tracked':
        raise ValueError('Unknown jaw mode')
    jaw=np.mean(targets[:,15:17]-controls[15:17],axis=1)
    edge=outline[None]+jaw[:,None]*np.array([.3,.8,1,1,.8,.3])[None,:,None]
    floor=np.maximum((controls[7:14]-controls[:7])@normal*.16,.6)
    gap=(targets[:,7:14]-targets[:,:7])@normal;adjust=np.maximum(floor-gap,0)
    targets[:,:7]-=adjust[:,:,None]*normal/2;targets[:,7:14]+=adjust[:,:,None]*normal/2
    return np.concatenate([targets,edge],axis=1),width,normal


def render(name,run_id='gallery-001',teeth=False):
    if teeth and name not in ART_CLIPS:
        raise ValueError('Teeth review is restricted to painted portraits')
    root=Path('data/gallery/portraits_crop');out=Path('runs')/run_id/name
    out.mkdir(parents=True,exist_ok=False)
    source=np.asarray(Image.open(root/(name+'.png')).convert('RGB'))
    landmarks=np.load(root/(name+'_landmarks.npy'))
    p,t,c,a,stationary,region=build_rig(source,landmarks,portrait_controls(name,landmarks))
    timestamps,displacements,audio,provenance=motion(name)
    jaw_mode='opening_coupled' if name=='jfk' else 'tracked'
    requested,width,normal=targets_from_motion(displacements,p[c[:32]],p[c[32:]],jaw_mode=jaw_mode)
    np.savez(out/'mesh.npz',P=p,T=t,control_ids=c,anchor_ids=a,region=region)
    np.savez(out/'targets.npz',timestamps=timestamps,requested=requested)
    cfg=json.loads(Path('runs/m1-vermeer-static-001/config.json').read_text())
    # Gallery-only calibration: same target weight across seven new rigs. Tested
    # 1.2, 10, 100 on peak-opening poses; gates unchanged from the baseline.
    solver=Solver(p,t,c,a,width,100.)
    patch=make_interior_patch(source,p[c]);previous=p.copy();rows=[];snapshots=[]
    dental=fit_dental_model(source,p[c]) if teeth else None
    comparison=None
    if teeth:
        comparison=cv2.VideoWriter(str(out/'comparison_silent.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),30,(896,600))
        if not comparison.isOpened():raise RuntimeError('Comparison writer unavailable')
        save_json(out/'dental_model.json',dict(method='individual rounded crowns, curved arch shading, hinged lower jaw; no generative AI',
            enamel_rgb=dental['enamel'].tolist(),observed_enamel=dental['observed_enamel'],
            anatomy='generic geometric prior, not recovered hidden anatomy'))
    writer=cv2.VideoWriter(str(out/'silent.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),30,(448,600))
    if not writer.isOpened():raise RuntimeError('Video writer unavailable')
    cv2.setNumThreads(1)
    sample_frames=np.linspace(0,len(timestamps)-1,6).astype(int)
    for i,target in enumerate(requested):
        started=time.perf_counter();v,log=solver.solve(target,initial=previous)
        row=geometry_metrics(p,t,v,c,a,target,width,normal,log)
        row['accepted']=passes_geometry(row,cfg['gates']);row['frame']=i
        previous=v
        warped,owner,_=inverse_warp(source,p,v,t)
        rendered,alpha=textured_interior(warped,p[c],v[c],patch,False)
        gap=np.mean((target[9:12]-target[2:5])@normal)/width
        closure=float(np.clip(1-gap/.06,0,1))
        rendered=np.round(warped.astype(float)+(rendered.astype(float)-warped)*(1-closure)).astype(np.uint8)
        rendered,contact=compressed_lip_contact(rendered,v[c],closure)
        before=rendered.copy()
        if teeth:
            before,_,_=render_flat_dental(before,v[c],dental,closure)
            before,_=compressed_lip_contact(before,v[c],closure)
            rendered,dental_alpha,tooth_alpha=render_dental_interior(rendered,v[c],dental,closure)
            rendered,contact=compressed_lip_contact(rendered,v[c],closure)
            row['tooth_visible_area']=float(tooth_alpha.sum())
            row['dental_mask_pass']=validate_mask(dental_alpha,v[c])['mask_pass']
            if not row['dental_mask_pass']:raise ValueError('Dental mask escaped mouth')
        checks=validate_mask(alpha*(1-closure),v[c]);row.update(checks)
        protected=(owner>=0)&stationary[np.maximum(owner,0)]
        row['protected_pixel_max_difference']=int(np.abs(rendered.astype(int)-source.astype(int))[protected].max())
        row['uncovered_pixels']=int((owner<0).sum())
        row['chin_max_displacement_px']=float(np.linalg.norm(v[c[32:]]-p[c[32:]],axis=1).max())
        row['render_seconds']=time.perf_counter()-started
        if row['protected_pixel_max_difference']!=0:raise ValueError('Protected image pixels changed')
        rows.append(row)
        panel=Image.new('RGB',(448,600),(245,245,242));panel.paste(Image.fromarray(rendered),(0,0))
        draw=ImageDraw.Draw(panel);draw.text((10,567),TITLES[name],fill='black')
        draw.text((10,582),'Animated portrait | '+('archival voice of subject' if name not in ART_CLIPS else 'licensed actor recording'),fill='black')
        writer.write(cv2.cvtColor(np.asarray(panel),cv2.COLOR_RGB2BGR))
        if comparison is not None:
            pair=Image.new('RGB',(896,600),(245,245,242));pair.paste(Image.fromarray(before),(0,0));pair.paste(panel,(448,0))
            pd=ImageDraw.Draw(pair);pd.text((10,570),'Before: flat tooth bands',fill='black');pd.text((458,570),'After: shaped teeth and jaw projection',fill='black')
            comparison.write(cv2.cvtColor(np.asarray(pair),cv2.COLOR_RGB2BGR))
        if i in sample_frames:snapshots.append(panel.copy())
        if i%60==0:print(name,'frame',i,'/',len(timestamps),'failures',sum(not r['accepted'] for r in rows),flush=True)
    writer.release()
    if comparison is not None:comparison.release()
    save_json(out/'metrics.json',rows)
    ffmpeg=str(Path('.tools/aligner/Library/bin/ffmpeg.exe').resolve())
    subprocess.run([ffmpeg,'-v','error','-nostdin','-y','-i',str(out/'silent.mp4'),'-i',str(audio),
        '-map','0:v:0','-map','1:a:0','-c:v','libx264','-crf','18','-pix_fmt','yuv420p',
        '-c:a','aac','-b:a','128k','-movflags','+faststart',str(out/'speaking_portrait.mp4')],check=True)
    if teeth:
        subprocess.run([ffmpeg,'-v','error','-nostdin','-y','-i',str(out/'comparison_silent.mp4'),'-i',str(audio),
            '-map','0:v:0','-map','1:a:0','-c:v','libx264','-crf','18','-pix_fmt','yuv420p',
            '-c:a','aac','-b:a','128k','-movflags','+faststart',str(out/'before_after.mp4')],check=True)
    probe=json.loads(subprocess.run([str(Path(ffmpeg).with_name('ffprobe.exe')),'-v','error','-count_frames',
        '-show_streams','-of','json',str(out/'speaking_portrait.mp4')],capture_output=True,text=True,check=True).stdout)
    vs=next(s for s in probe['streams'] if s['codec_type']=='video');ss=next(s for s in probe['streams'] if s['codec_type']=='audio')
    assert int(vs['nb_read_frames'])==len(timestamps) and abs(float(vs['duration'])-float(ss['duration']))<=1/30
    save_json(out/'streams.json',probe)
    sheet=Image.new('RGB',(448*3,600*2),'white')
    for i,im in enumerate(snapshots):sheet.paste(im,((i%3)*448,(i//3)*600))
    sheet.save(out/'contact_sheet.jpg',quality=92)
    Image.fromarray(source).save(out/'source.png')
    report=dict(id=name,title=TITLES[name],frames=len(rows),fps=30,duration=sf.info(audio).duration,
        geometry_failed_frames=[r['frame'] for r in rows if not r['accepted']],
        mask_failed_frames=[r['frame'] for r in rows if not r['mask_pass']],
        holes=sum(r['uncovered_pixels'] for r in rows),protected_pixel_max_difference=max(r['protected_pixel_max_difference'] for r in rows),
        chin_max_displacement_px=max(r['chin_max_displacement_px'] for r in rows),
        render_p95_seconds=float(np.percentile([r['render_seconds'] for r in rows],95)),
        provenance=provenance,source_image_sha256=digest(root/(name+'.png')),audio_sha256=digest(audio),
        motion_weight=100.,jaw_mode=jaw_mode,calibration='New portrait rigs: tested 1.2,10,100; selected 100 with original geometry thresholds',
        retargeting='Width/opening descriptors with source-specific rims; 1.5x motion gain; bounded jaw and moving chin contour',
        teeth=teeth,visual_review='pending',timing_accuracy='not independently measured')
    save_json(out/'run.json',report);(out/'transcript.txt').write_text(provenance['transcript'],encoding='utf-8')
    print(json.dumps(report,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('portraits',nargs='+',choices=list(TITLES));parser.add_argument('--run-id',default='gallery-001')
    parser.add_argument('--teeth',action='store_true')
    args=parser.parse_args()
    for name in args.portraits:render(name,args.run_id,args.teeth)

if __name__=='__main__':main()
