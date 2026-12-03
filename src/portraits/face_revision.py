"""Matched comparisons of 3D dentistry, video-guided cheeks, and stronger ARAP."""
import argparse,json,time,subprocess
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw
from .gallery import *
from .brushstroke import triangle_stiffness
from .cheek_motion import CHEEK_IDS,cheek_tracks
from .dental_v2 import render_dental_interior as old_teeth
from .dental import fit_dental_model,render_dental_interior
from .mesh import edge_matrices

LABELS=['Previous teeth / fixed cheeks','3D teeth / fixed cheeks','3D teeth / moving cheeks','Moving cheeks / directional ARAP']


def prepare(name,run_id='face-3d-001',stress=False,gain=30.,cheek_limit=.055,anisotropy=.97):
    out=Path('runs')/run_id/name;out.mkdir(parents=True,exist_ok=False)
    root=Path('data/gallery/portraits_crop');source=np.asarray(Image.open(root/(name+'.png')).convert('RGB'))
    landmarks=np.load(root/(name+'_landmarks.npy'));controls=portrait_controls(name,landmarks)
    times,y,audio,provenance=motion(name)
    old=build_rig(source,landmarks,controls)
    p,t,c,a,stationary,region=old
    targets,width,normal=targets_from_motion(y*(1.3 if stress else 1),p[c[:32]],p[c[32:]])
    cheeks=landmarks[CHEEK_IDS,:2];new=build_rig(source,landmarks,controls,cheeks)
    tracks,track_meta=cheek_tracks(name,times,displacement_limit=cheek_limit)
    tangent=np.array([normal[1],-normal[0]]);basis=np.stack([tangent,normal],axis=1)
    extended=np.concatenate([targets,cheeks+tracks@basis.T*width*(1.3 if stress else 1)],axis=1)
    gates=json.loads(Path('runs/m1-vermeer-static-001/config.json').read_text())['gates'];summaries={}
    for mode,rig,requested in [('old',old,targets),('cheeks',new,extended),('auto',new,extended),('directional',new,extended)]:
        p,t,c,a,stationary,region=rig;weights=None;metric=None
        if mode in ['auto','directional']:
            weights,metric,field=triangle_stiffness(source,p,t,'anisotropic' if mode=='directional' else 'auto',gain=gain,anisotropy=anisotropy)
            area=np.linalg.det(edge_matrices(p,t))/2;weights/=np.average(weights[~stationary],weights=area[~stationary])
        solver=Solver(p,t,c,a,width,100,weights=weights,metrics=metric);previous=p.copy();poses=[];rows=[]
        for i,target in enumerate(requested):
            v,log=solver.solve(target,initial=previous);previous=v
            row=geometry_metrics(p,t,v,c,a,target,width,normal,log);row['frame']=i;row['accepted']=passes_geometry(row,gates)
            rows.append(row);poses.append(v)
        np.savez_compressed(out/(mode+'_geometry.npz'),P=p,T=t,C=c,A=a,stationary=stationary,poses=poses,targets=requested)
        save_json(out/(mode+'_geometry.json'),rows)
        summaries[mode]=dict(failed=[r['frame'] for r in rows if not r['accepted']],max_tracking_error=max(r['tracking_max'] for r in rows),min_det=min(r['min_determinant'] for r in rows))
        print(name,mode,summaries[mode],flush=True)
    Image.fromarray(source).save(out/'source.png')
    save_json(out/'setup.json',dict(name=name,width=width,normal=normal.tolist(),audio=str(audio),provenance=provenance,cheek_provenance=track_meta,
        stress=stress,input_gain=1.3 if stress else 1,gain=gain,anisotropy=anisotropy,cheek_limit=cheek_limit,frames=len(times),geometry=summaries))


def composite(source,rig,pose,model,width,normal,old=False):
    p,t,c=rig['P'],rig['T'],rig['C']
    warped,owner,_=inverse_warp(source,p,pose,t)
    patch=make_interior_patch(source,p[c]);rendered,alpha=textured_interior(warped,p[c],pose[c],patch)
    gap=np.mean((pose[c[9:12]]-pose[c[2:5]])@normal)/width;closure=float(np.clip(1-gap/.06,0,1))
    rendered=np.round(warped.astype(float)+(rendered.astype(float)-warped)*(1-closure)).astype('uint8')
    rendered,_=compressed_lip_contact(rendered,pose[c],closure)
    rendered,da,teeth=(old_teeth if old else render_dental_interior)(rendered,pose[c],model,closure)
    rendered,_=compressed_lip_contact(rendered,pose[c],closure)
    protected=(owner>=0)&rig['stationary'][np.maximum(owner,0)]
    checks=validate_mask(np.maximum(alpha*(1-closure),da),pose[c])
    checks.update(protected_difference=int(np.abs(rendered.astype(int)-source.astype(int))[protected].max()),holes=int((owner<0).sum()),tooth_area=float(teeth.sum()))
    return rendered,checks


def render(name,run_id='face-3d-001'):
    out=Path('runs')/run_id/name;cfg=json.loads((out/'setup.json').read_text())
    assert all(not v['failed'] for v in cfg['geometry'].values()),'Do not render failed candidate geometry'
    rigs={m:np.load(out/(m+'_geometry.npz')) for m in ['old','cheeks','directional']}
    source=np.asarray(Image.open(out/'source.png'));width=cfg['width'];normal=np.array(cfg['normal'])
    models={m:fit_dental_model(source,r['P'][r['C']],envelope=r['targets']) for m,r in rigs.items()}
    # Store actual 3D surfaces for inspection/reproducibility.
    model=models['directional'];scene=model['scene']
    np.savez_compressed(out/'dental_scene.npz',upper_vertices=scene['upper'][0],upper_faces=scene['upper'][1],lower_vertices=scene['lower'][0],lower_faces=scene['lower'][1])
    modes=['old','teeth','cheeks','directional'];writers={}
    for m in modes:
        writers[m]=cv2.VideoWriter(str(out/(m+'_silent.mp4')),cv2.VideoWriter_fourcc(*'mp4v'),30,(448,600))
        assert writers[m].isOpened()
    comparison=cv2.VideoWriter(str(out/'comparison_silent.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),30,(1792,600));assert comparison.isOpened()
    rows=[];cv2.setNumThreads(1)
    reference=rigs['directional']['targets'];peak=int(np.argmax(np.mean((reference[:,9:12]-reference[:,2:5])@normal,axis=1)))
    for i in range(cfg['frames']):
        panels=[];row={}
        for j,m in enumerate(modes):
            which='old' if m in ['old','teeth'] else m;r=rigs[which];started=time.perf_counter()
            rendered,checks=composite(source,r,r['poses'][i],models[which],width,normal,m=='old')
            assert checks['mask_pass'] and checks['protected_difference']==0 and checks['holes']==0,(name,m,i,checks)
            checks['seconds']=time.perf_counter()-started;row[m]=checks
            panel=Image.new('RGB',(448,600),(244,243,238));panel.paste(Image.fromarray(rendered),(0,0));draw=ImageDraw.Draw(panel)
            draw.text((8,566),LABELS[j],fill='black');draw.text((8,582),TITLES[name]+(' | 1.3x INPUT MOTION STRESS TEST' if cfg['stress'] else ''),fill='black')
            rgb=np.asarray(panel);writers[m].write(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR));panels.append(rgb)
            if i==peak:Image.fromarray(rendered).save(out/(m+'_peak.png'))
        rows.append(row);comparison.write(cv2.cvtColor(np.concatenate(panels,axis=1),cv2.COLOR_RGB2BGR))
        if i%30==0:print(name,'render',i,'/',cfg['frames'],flush=True)
    for writer in writers.values():writer.release()
    comparison.release();save_json(out/'render_metrics.json',rows)
    ff=str(Path('.tools/aligner/Library/bin/ffmpeg.exe').resolve())
    for m in modes+['comparison']:
        subprocess.run([ff,'-v','error','-nostdin','-y','-i',str(out/(m+'_silent.mp4')),'-i',cfg['audio'],'-map','0:v:0','-map','1:a:0',
            '-c:v','libx264','-crf','17','-pix_fmt','yuv420p','-c:a','aac','-b:a','128k','-movflags','+faststart',str(out/(m+'.mp4'))],check=True)
    q=rigs['directional'];u=rigs['cheeks'];difference=np.linalg.norm(q['poses']-u['poses'],axis=-1)
    cfg['max_directional_vs_uniform_px']=float(difference.max())
    cfg['max_cheek_control_displacement_px']=float(np.linalg.norm(q['poses'][:,q['C'][38:]]-q['P'][q['C'][38:]],axis=-1).max())
    cfg['render_pass']=True;save_json(out/'run.json',cfg)
    print(name,'complete',cfg['max_directional_vs_uniform_px'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','render']);parser.add_argument('names',nargs='+',choices=list(ART_CLIPS));parser.add_argument('--run-id',default='face-3d-001');parser.add_argument('--stress',action='store_true');parser.add_argument('--gain',type=float,default=30.);parser.add_argument('--anisotropy',type=float,default=.97);parser.add_argument('--cheek-limit',type=float,default=.055)
    args=parser.parse_args()
    for name in args.names:
        if args.stage=='prepare':prepare(name,args.run_id,args.stress,args.gain,args.cheek_limit,args.anisotropy)
        else:render(name,args.run_id)
