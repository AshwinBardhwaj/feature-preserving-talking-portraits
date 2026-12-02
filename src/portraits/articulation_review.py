"""Render old/new articulation sheets and a silent pose rehearsal for review."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import time
import zipfile
import cv2
import numpy as np
from PIL import Image,ImageDraw
from .align import speech_poses
from .articulation import extend_controls,articulation_poses
from .arap import Solver
from .composite import make_interior_patch,textured_interior
from .io import save_json,digest,transform
from .mesh import build_mesh,quality,validate_connectivity
from .validation import geometry_metrics,passes_geometry,validate_mask
from .warp import inverse_warp


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=Path('runs/articulation-review-001'))
    args=parser.parse_args(); out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    source=Path('runs/m1-vermeer-static-001'); oldmesh=np.load(source/'mesh.npz')
    oldp,oldt,oldc,olda=[oldmesh[k] for k in ['P','T','control_ids','anchor_ids']]
    controls=extend_controls(oldp[oldc]); poses,length,normal,settings=articulation_poses(controls)
    p,t,c,a=build_mesh(433,512,controls,refine=True)
    image=np.array(Image.open(source/'neutral.png'));patch=make_interior_patch(image,controls)
    cfg=json.loads((source/'config.json').read_text());gates=cfg['gates']
    cv2.setNumThreads(1)
    # Preserve the accepted motion penalty across this representation comparison.
    solver=Solver(p,t,c,a,length,cfg['motion_weight'])
    oldsolver=Solver(oldp,oldt,oldc,olda,length,cfg['motion_weight'])
    oldposes,_,_=speech_poses(oldp[oldc])
    names=['closed','open','wide','rounded','labiodental']
    labels=['B / P / M: closed','AA: open vowel','EE: wide vowel','OO: rounded lips','F / V: lower-lip contact approximation']
    np.savez(out/'mesh.npz',P=p,T=t,control_ids=c,anchor_ids=a)
    np.savez(out/'static_targets.npz',names=np.array(list(poses)),requested=np.array(list(poses.values())))
    meta=json.loads((source/'portrait.json').read_text())
    save_json(out/'new_outer_lip_annotations.json',dict(review_status='PROVISIONAL: new outer boundaries require user review',
        coordinate_space='original source pixels',points=transform(controls[18:],np.linalg.inv(meta['source_to_working'])).tolist(),
        working_points=controls[18:].tolist(),upper_ids=list(range(18,25)),lower_ids=list(range(25,32)),
        provenance='Authored from direct inspection of actual Vermeer mouth crop; inherited 18 controls unchanged'))
    full=Image.new('RGB',(866,542*5),'white'); crops=Image.new('RGB',(720,317*5),'white')
    metrics=[];static_logs={}
    for index,(name,label) in enumerate(zip(names,labels)):
        v,log=solver.solve(poses[name]); warped,owner,_=inverse_warp(image,p,v,t)
        rendered,alpha=textured_interior(warped,controls,v[c],patch,name=='closed')
        oldv,_=oldsolver.solve(oldposes[name]); oldwarp,_,_=inverse_warp(image,oldp,oldv,oldt)
        oldrender,_=textured_interior(oldwarp,oldp[oldc],oldv[oldc],patch,name=='closed')
        row=geometry_metrics(p,t,v,c,a,poses[name],length,normal,log)
        row.update(validate_mask(alpha,v[c],name=='closed'))
        row['pose']=name;row['uncovered_pixels']=int(np.sum(owner<0))
        row['passed']=passes_geometry(row,gates) and row['mask_pass'] and row['uncovered_pixels']==0
        actual_width=np.linalg.norm((v[c[6]]+v[c[13]]-v[c[0]]-v[c[7]])/2)
        row['mouth_width_over_rest']=float(actual_width/length)
        metrics.append(row); static_logs[name]=log
        np.save(out/f'{name}_vertices.npy',v)
        Image.fromarray(warped).save(out/f'{name}_new_warp.png')
        Image.fromarray(np.round(alpha*255).astype(np.uint8)).save(out/f'{name}_mask.png')
        for column,(version,data) in enumerate([('old',oldrender),('new',rendered)]):
            im=Image.fromarray(data);im.save(out/f'{name}_{version}.png')
            crop=im.crop((130,240,200,305)).resize((350,325),Image.Resampling.NEAREST)
            crop.save(out/f'{name}_{version}_crop.png')
            full.paste(im,(433*column,542*index+30))
            ImageDraw.Draw(full).text((433*column+6,542*index+8),f'{version}: {label}',fill='black')
            # Same crop and scale in both columns; five-times enlargement.
            small=im.crop((130,245,202,300)).resize((360,275),Image.Resampling.NEAREST)
            crops.paste(small,(column*360,index*317+42))
            ImageDraw.Draw(crops).text((column*360+6,index*317+8),f'{version}: {label}',fill='black')
    full.save(out/'full_portrait_comparison.png');crops.save(out/'mouth_shape_comparison.png')
    overlay=Image.fromarray(image);draw=ImageDraw.Draw(overlay)
    for ids,color in [(range(7),(60,220,250)),(range(7,14),(255,120,60)),(range(18,25),(80,250,110)),(range(25,32),(255,210,60))]:
        draw.line([tuple(controls[i]) for i in ids],fill=color,width=1)
        for i in ids:
            x,y=controls[i];draw.ellipse((x-1,y-1,x+1,y+1),fill=color)
    overlay.crop((130,240,202,305)).resize((576,520),Image.Resampling.NEAREST).save(out/'inner_outer_lip_controls.png')
    # Rehearse each new shape from neutral, hold it, then return. No speech timing yet.
    frames=[];sequence=[];previous=p.copy();logs=[];rows=[]
    writer=cv2.VideoWriter(str(out/'rehearsal_silent.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),25,(960,560))
    if not writer.isOpened():raise RuntimeError('Video writer unavailable')
    started=time.perf_counter()
    for name,label in zip(names,labels):
        for f in range(50):
            if f<10:blend=.5-.5*np.cos(np.pi*f/9)
            elif f<30:blend=1.
            elif f<40:blend=.5+.5*np.cos(np.pi*(f-30)/9)
            else:blend=0.
            target=controls*(1-blend)+poses[name]*blend
            v,log=solver.solve(target,initial=previous)
            warped,owner,_=inverse_warp(image,p,v,t)
            closed=name=='closed' and blend==1
            rendered,alpha=textured_interior(warped,controls,v[c],patch,closed)
            row=geometry_metrics(p,t,v,c,a,target,length,normal,log);row.update(validate_mask(alpha,v[c],closed))
            row.update(frame=len(rows),pose=name,blend=float(blend),uncovered_pixels=int(np.sum(owner<0)))
            row['passed']=passes_geometry(row,gates) and row['mask_pass'] and row['uncovered_pixels']==0
            if row['passed']:previous=v
            panel=Image.new('RGB',(960,560),(245,245,242));im=Image.fromarray(rendered);panel.paste(im,(0,30))
            panel.paste(im.crop((130,245,202,300)).resize((432,330),Image.Resampling.NEAREST),(480,100))
            draw=ImageDraw.Draw(panel);draw.text((8,8),label,fill='black')
            draw.text((480,70),'6x mouth pixels | new outer-lip controls',fill='black')
            draw.text((480,460),'Silent shape rehearsal; not speech synchronization',fill='black')
            draw.text((480,485),'Geometry and mask: '+('PASS' if row['passed'] else 'FAIL'),fill='black')
            writer.write(cv2.cvtColor(np.asarray(panel),cv2.COLOR_RGB2BGR))
            frames.append(v);sequence.append(target);rows.append(row);logs.append(log)
    writer.release();wall=time.perf_counter()-started
    ffmpeg=Path('.tools/aligner/Library/bin/ffmpeg.exe').resolve()
    result=subprocess.run([str(ffmpeg),'-nostdin','-y','-i',str(out/'rehearsal_silent.mp4'),'-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'articulation_rehearsal.mp4')],capture_output=True,text=True,check=True)
    (out/'encode.log').write_text(result.stderr,encoding='utf-8')
    cap=cv2.VideoCapture(str(out/'articulation_rehearsal.mp4'));decoded=0
    while cap.read()[0]:decoded+=1
    cap.release()
    if decoded!=250:raise ValueError('Expected 250 video frames')
    np.savez(out/'rehearsal_geometry.npz',timestamps=np.arange(250)/25,targets=np.asarray(sequence),vertices=np.asarray(frames))
    for filename,data in [('static_metrics.csv',metrics),('motion_metrics.csv',rows)]:
        with (out/filename).open('w',newline='',encoding='utf-8') as file:
            w=csv.DictWriter(file,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    save_json(out/'solver_logs.json',dict(static=static_logs,motion=logs))
    report=dict(status='REVIEW_REQUIRED',mesh=quality(p,t),connectivity=validate_connectivity(p,t),motion_weight=cfg['motion_weight'],
        settings=settings,static=metrics,static_pass=all(r['passed'] for r in metrics),motion_frames=250,
        motion_failures=[r['frame'] for r in rows if not r['passed']],motion_wall_seconds=wall,
        source_mesh_hash=digest(source/'mesh.npz'),new_mesh_hash=digest(out/'mesh.npz'),
        code_hashes={str(f):digest(f) for f in Path('src/portraits').glob('*.py')},
        limitations=['New outer-lip annotations are provisional','F/V is an upper-edge contact approximation; teeth are not reconstructed',
                    'Pursing is a 2D width/thickness effect, not recovered depth','Texture may still stretch at large openings'],
        comparison='Old speech poses on accepted 18-control mesh versus new 32-control representation; same motion weight and compositor. Development comparison, not controlled mesh/weight experiment.',
        speech_pipeline_changed=False)
    save_json(out/'run.json',report)
    (out/'START_HERE.txt').write_text('''ARTICULATION REVIEW

1. mouth_shape_comparison.png: OLD LEFT, NEW RIGHT.
   Five rows: B/P/M closure, open vowel, wide vowel, rounded vowel, F/V approximation.
2. full_portrait_comparison.png: same comparison at normal portrait scale.
3. articulation_rehearsal.mp4: silent 10-second cycle with a hold on each new pose.
4. inner_outer_lip_controls.png: cyan/orange inner rims; green/yellow new outer rims.

Review whether the new shapes read as distinct speech gestures rather than only
vertical opening. Look especially at narrowed/pursed rounded lips and the raised
lower lip for F/V. Flag distortions, plastic-looking paint, broken closures or
seams. New outer-lip landmarks are provisional and need review too.

We preserve the approved interior treatment. No new teeth, tongue, or 3D anatomy
are generated. F/V can only approximate lower-lip contact with an upper edge in
this representation. All failed static or transition gates are reported in run.json.
The existing speaking clip has not been replaced; these shapes require review
before applying them to the audio. This is a development representation comparison,
not an A/B/C/D research result.

Artwork credit: Mauritshuis, The Hague.
''',encoding='utf-8')
    (out/'artwork_credits.txt').write_bytes(Path('proposal_revision/credits/artwork_sources.txt').read_bytes())
    archive=out.parent.parent/(out.name+'.zip')
    if archive.exists():raise FileExistsError(archive)
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            if f.is_file() and f.name!='rehearsal_silent.mp4':z.write(f,f.name)
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    print(json.dumps(dict(archive=str(archive),bytes=archive.stat().st_size,static_pass=report['static_pass'],motion_failures=report['motion_failures'],mesh=report['mesh']),indent=2))


if __name__=='__main__':main()
