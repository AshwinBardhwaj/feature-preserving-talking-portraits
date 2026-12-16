"""Matched-motion ablation: uniform, authored, automatic, directional ARAP."""
import argparse,json,time,subprocess,shutil
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw
from .gallery import (ART_CLIPS,TITLES,portrait_controls,build_rig,motion,targets_from_motion)
from .arap import Solver,rotations
from .brushstroke import triangle_stiffness
from .composite import make_interior_patch,textured_interior,compressed_lip_contact
from . import dental,painted_dental
from .mesh import edge_matrices
from .validation import geometry_metrics,passes_geometry,validate_mask
from .warp import inverse_warp
from .io import save_json,digest

MODES=['uniform','manual','auto','anisotropic']
# Mouth-interior renderers. 'painted' is the default; '3d' reproduces the
# published procedural crowns.
TEETH={'painted':painted_dental,'3d':dental}
LABELS=['Uniform ARAP','Authored mask','Automatic texture weighting','Directional texture weighting']
# Hand-selected image-space polygons, fixed before looking at ablation scores.
# These are an authored baseline, not user-drawn masks or anatomical truth.
POLYGONS={
 'van_gogh':[[[140,221],[187,224],[238,250],[221,261],[180,251],[146,260]],
             [[146,278],[169,285],[178,301],[210,301],[240,277],[280,276],[272,312],[209,335],[160,313]]],
 'mona_lisa':[[[138,235],[164,244],[174,272],[193,292],[218,295],[216,308],[181,303],[152,279]],
              [[251,228],[281,225],[295,251],[277,285],[244,300],[231,292],[260,265]]],
 'rembrandt':[[[156,213],[184,218],[232,218],[251,235],[239,245],[211,230],[176,232]],
              [[152,251],[174,253],[184,270],[215,281],[243,269],[268,251],[286,259],[257,291],[211,307],[172,285]]],
 'young_woman':[[[134,214],[155,221],[166,252],[183,276],[205,285],[196,295],[162,272],[146,247]],
                [[241,219],[269,226],[286,250],[267,278],[243,287],[231,278],[253,253]]]
}


def setup(name,override_path=None):
    root=Path('data/gallery/portraits_crop')
    source=np.asarray(Image.open(root/(name+'.png')).convert('RGB'))
    landmarks=np.load(root/(name+'_landmarks.npy'))
    p,t,c,a,stationary,region=build_rig(source,landmarks,portrait_controls(name,landmarks))
    times,y,audio,provenance=motion(name)
    targets,width,normal=targets_from_motion(y,p[c[:32]],p[c[32:]])
    mask=np.zeros(source.shape[:2],np.uint8)
    for polygon in POLYGONS[name]:cv2.fillPoly(mask,[np.array(polygon,np.int32)],255)
    mask=cv2.GaussianBlur(mask.astype(float)/255,(0,0),2)
    area=np.linalg.det(edge_matrices(p,t))/2
    active=~stationary
    configurations={}
    override=None
    if override_path is not None:
        rgba=np.asarray(Image.open(override_path).convert('RGBA'),dtype=float)/255
        if rgba.shape[:2]!=source.shape[:2]:raise ValueError('Override dimensions must match portrait')
        override=rgba[...,[0,3]]
    for mode in MODES:
        weights,metric,meta=triangle_stiffness(source,p,t,mode,mask,override=override)
        # Equal total rigidity budget over moving triangles; same control weight.
        factor=np.average(weights[active],weights=area[active])
        weights/=factor
        configurations[mode]=(weights,metric,meta)
    return source,p,t,c,a,stationary,times,targets,width,normal,audio,provenance,mask,configurations


def maps(out,source,mask,configurations,p,t):
    field=configurations['auto'][2]['field']
    confidence=field['confidence'];direction=field['direction']
    Image.fromarray(np.round(mask*255).astype('uint8')).save(out/'manual_mask.png')
    Image.fromarray(source).save(out/'source.png')
    for label,values in [('automatic_confidence',confidence),('gradient_coherence',field['coherence'])]:
        heat=cv2.applyColorMap(np.round(np.clip(values,0,1)*255).astype('uint8'),cv2.COLORMAP_TURBO)[...,::-1]
        overlay=np.round(source*.5+heat*.5).astype('uint8')
        Image.fromarray(overlay).save(out/(label+'.jpg'),quality=94)
    panel=Image.fromarray(source);draw=ImageDraw.Draw(panel)
    for y in range(8,source.shape[0]-8,9):
        for x in range(8,source.shape[1]-8,9):
            if confidence[y,x]>.2:
                d=direction[y,x]*4
                draw.line([(x-d[0],y-d[1]),(x+d[0],y+d[1])],fill=(40,240,240),width=1)
    panel.save(out/'stroke_directions.jpg',quality=94)
    np.savez_compressed(out/'structure_tensor.npz',**{k:v for k,v in field.items() if isinstance(v,np.ndarray)})
    save_json(out/'manual_regions.json',dict(polygons=POLYGONS[out.name],provenance='hand-selected authored regions, fixed before scores; not a user study'))
    np.savez(out/'stiffness.npz',**{mode+'_weights':v[0] for mode,v in configurations.items()},
             **{mode+'_metrics':v[1] for mode,v in configurations.items()})


def run(name,output='brushstroke-001',probe=False,override_path=None,teeth='painted'):
    renderer=TEETH[teeth]
    source,p,t,c,a,stationary,times,targets,width,normal,audio,provenance,mask,configurations=setup(name,override_path)
    gates=json.loads(Path('runs/m1-vermeer-static-001/config.json').read_text())['gates']
    solvers={mode:Solver(p,t,c,a,width,100,weights=weights,metrics=metric)
             for mode,(weights,metric,meta) in configurations.items()}
    if probe:
        indices=np.unique(np.r_[0,np.argmax(np.mean((targets[:,9:12]-targets[:,2:5])@normal,axis=1)),len(times)//2])
        for mode,solver in solvers.items():
            rows=[]
            for index in indices:
                v,log=solver.solve(targets[index]);r=geometry_metrics(p,t,v,c,a,targets[index],width,normal,log)
                rows.append(dict(frame=int(index),passed=passes_geometry(r,gates),**r))
            print(name,mode,'passed',all(r['passed'] for r in rows),'max_rmse',max(r['tracking_rmse'] for r in rows),'failed',[r for r in rows if not r['passed']],flush=True)
        return
    out=Path('runs')/output/name;out.mkdir(parents=True,exist_ok=False)
    maps(out,source,mask,configurations,p,t)
    np.savez(out/'mesh.npz',P=p,T=t,control_ids=c,anchor_ids=a)
    np.savez(out/'targets.npz',requested=targets,timestamps=times)
    area=np.linalg.det(edge_matrices(p,t))/2
    direction=configurations['auto'][2]['direction'];perp=np.stack([-direction[:,1],direction[:,0]],axis=1)
    # Evaluate deformation only in moving, textured, non-mouth triangles. Fixed
    # background must not dilute the statistic. Same evaluation weights in all arms.
    centers=p[t].mean(1);poly=np.concatenate([p[c[:7]],p[c[7:14]][::-1]]).astype('float32')
    outside=np.array([cv2.pointPolygonTest(poly,tuple(map(float,q)),True)<-1 for q in centers])
    evaluation=area*(~stationary)*outside*configurations['auto'][2]['score']
    assert evaluation.sum()>0
    patch=make_interior_patch(source,p[c]);dental=renderer.fit_dental_model(source,p[c]);previous={m:p.copy() for m in MODES}
    rows={m:[] for m in MODES};writers={}
    for mode in MODES:
        writers[mode]=cv2.VideoWriter(str(out/(mode+'_silent.mp4')),cv2.VideoWriter_fourcc(*'mp4v'),30,(448,600))
        assert writers[mode].isOpened()
    comparison=cv2.VideoWriter(str(out/'comparison_silent.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),30,(1792,600))
    assert comparison.isOpened();cv2.setNumThreads(1)
    peak=int(np.argmax(np.mean((targets[:,9:12]-targets[:,2:5])@normal,axis=1)))
    peak_panels=[]
    for index,target in enumerate(targets):
        panels=[]
        for mode,solver in solvers.items():
            started=time.perf_counter();v,log=solver.solve(target,initial=previous[mode]);previous[mode]=v
            row=geometry_metrics(p,t,v,c,a,target,width,normal,log)
            row.update(frame=index,accepted=passes_geometry(row,gates))
            f=solver.jacobians((v-solver.origin)/width)
            along=np.linalg.norm(np.einsum('tij,tj->ti',f,direction),axis=1)-1
            across=np.linalg.norm(np.einsum('tij,tj->ti',f,perp),axis=1)-1
            row['stroke_strain_rmse']=float(np.sqrt(np.average(along**2,weights=evaluation)))
            row['cross_stroke_strain_rmse']=float(np.sqrt(np.average(across**2,weights=evaluation)))
            row['chin_displacement_px']=float(np.linalg.norm(v[c[32:]]-p[c[32:]],axis=1).max())
            warped,owner,_=inverse_warp(source,p,v,t)
            rendered,alpha=textured_interior(warped,p[c],v[c],patch)
            gap=np.mean((target[9:12]-target[2:5])@normal)/width;closure=float(np.clip(1-gap/.06,0,1))
            rendered=np.round(warped.astype(float)+(rendered.astype(float)-warped)*(1-closure)).astype('uint8')
            rendered,_=compressed_lip_contact(rendered,v[c],closure)
            rendered,dental_alpha,_=renderer.render_dental_interior(rendered,v[c],dental,closure)
            rendered,_=compressed_lip_contact(rendered,v[c],closure)
            row['mask_pass']=validate_mask(np.maximum(alpha*(1-closure),dental_alpha),v[c])['mask_pass']
            protected=(owner>=0)&stationary[np.maximum(owner,0)]
            row['protected_pixel_max_difference']=int(np.abs(rendered.astype(int)-source.astype(int))[protected].max())
            row['uncovered_pixels']=int((owner<0).sum())
            row['render_seconds']=time.perf_counter()-started;rows[mode].append(row)
            panel=Image.new('RGB',(448,600),(244,243,237));panel.paste(Image.fromarray(rendered),(0,0))
            draw=ImageDraw.Draw(panel);draw.text((10,566),LABELS[MODES.index(mode)],fill='black');draw.text((10,582),TITLES[name],fill='black')
            rgb=np.asarray(panel);writers[mode].write(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR));panels.append(rgb)
            if index==peak:
                np.save(out/(mode+'_peak_vertices.npy'),v)
                Image.fromarray(rendered).save(out/(mode+'_peak.png'))
        comparison.write(cv2.cvtColor(np.concatenate(panels,axis=1),cv2.COLOR_RGB2BGR))
        if index==peak:Image.fromarray(np.concatenate(panels,axis=1)).save(out/'peak_comparison.jpg',quality=95)
        if index%30==0:print(name,index,'/',len(times),'failures',{m:sum(not r['accepted'] for r in rs) for m,rs in rows.items()},flush=True)
    for writer in writers.values():writer.release()
    comparison.release()
    bundled=Path('.tools/aligner/Library/bin/ffmpeg.exe')
    ff=str(bundled.resolve()) if bundled.exists() else shutil.which('ffmpeg')
    if ff is None:raise FileNotFoundError('ffmpeg not found (bundled aligner copy or PATH)')
    for mode in MODES+['comparison']:
        subprocess.run([ff,'-v','error','-nostdin','-y','-i',str(out/(mode+'_silent.mp4')),'-i',str(audio),
            '-map','0:v:0','-map','1:a:0','-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-c:a','aac','-b:a','128k',
            '-movflags','+faststart',str(out/(mode+'.mp4'))],check=True)
    save_json(out/'metrics.json',rows)
    summary={}
    for mode,rs in rows.items():
        summary[mode]=dict(frames=len(rs),failed_frames=[r['frame'] for r in rs if not r['accepted']],
            mask_failed_frames=[r['frame'] for r in rs if not r['mask_pass']],
            protected_pixel_max_difference=max(r['protected_pixel_max_difference'] for r in rs),holes=sum(r['uncovered_pixels'] for r in rs),
            mean_stroke_strain_rmse=float(np.mean([r['stroke_strain_rmse'] for r in rs])),
            mean_cross_stroke_strain_rmse=float(np.mean([r['cross_stroke_strain_rmse'] for r in rs])),
            mean_tracking_rmse=float(np.mean([r['tracking_rmse'] for r in rs])),max_tracking_error=max(r['tracking_max'] for r in rs),
            min_determinant=min(r['min_determinant'] for r in rs),chin_max_displacement_px=max(r['chin_displacement_px'] for r in rs),
            render_p95_seconds=float(np.percentile([r['render_seconds'] for r in rs],95)))
    save_json(out/'run.json',dict(portrait=name,variants=summary,provenance=provenance,source_sha256=digest(out/'source.png'),
        override_sha256=digest(override_path) if override_path else None,
        target_sha256=digest(out/'targets.npz'),audio_sha256=digest(audio),gain=4,anisotropy=.8,teeth=teeth,
        fairness='identical mesh/targets/audio/teeth/anchors/control weight; equal area-weighted mean rigidity on moving triangles; auto/aniso equal trace',
        source_frame='all tensors/material axes fixed in source painting; no per-frame texture recomputation',
        interpretation='strain is a deformation proxy, not human brushstroke quality; visual review pending; no training or timing change'))
    print(name,json.dumps(summary),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('portraits',nargs='+',choices=list(ART_CLIPS));parser.add_argument('--probe',action='store_true');parser.add_argument('--output',default='brushstroke-001')
    parser.add_argument('--override-mask',type=Path)
    parser.add_argument('--teeth',choices=list(TEETH),default='painted',help="mouth interior: painted (default) or the published 3d crowns")
    args=parser.parse_args()
    if args.override_mask and len(args.portraits)!=1:parser.error('Apply an override to one matching portrait at a time')
    for name in args.portraits:run(name,args.output,args.probe,args.override_mask,args.teeth)
