"""Focused B/P/M compression and lip-contact review on the existing mesh."""
import csv
import json
from pathlib import Path
import subprocess
import zipfile
import cv2
import numpy as np
from PIL import Image,ImageDraw
from .arap import Solver
from .articulation import articulation_poses
from .composite import compressed_lip_contact
from .io import save_json,digest
from .validation import geometry_metrics,passes_geometry,validate_mask
from .warp import inverse_warp


def main():
    out=Path('runs/closure-review-001');out.mkdir(parents=True,exist_ok=False)
    prior=Path('runs/articulation-review-001');m=np.load(prior/'mesh.npz')
    p,t,c,a=[m[k] for k in ['P','T','control_ids','anchor_ids']]
    poses,length,normal,settings=articulation_poses(p[c])
    previous=np.load(prior/'static_targets.npz');oldposes=dict(zip(previous['names'],previous['requested']))
    unchanged={name:bool(np.array_equal(poses[name],oldposes[name])) for name in ['open','wide','rounded','labiodental']}
    assert all(unchanged.values())
    image=np.array(Image.open('runs/m1-vermeer-static-001/neutral.png'))
    gates=json.loads(Path('configs/m1_vermeer.json').read_text())['gates']
    solver=Solver(p,t,c,a,length,1)
    v,log=solver.solve(poses['closed']);warp,owner,_=inverse_warp(image,p,v,t)
    render,alpha=compressed_lip_contact(warp,v[c])
    row=geometry_metrics(p,t,v,c,a,poses['closed'],length,normal,log)
    row.update(validate_mask(alpha,v[c]))
    row['passed']=passes_geometry(row,gates) and row['mask_pass'] and np.all(owner>=0)
    row['passed']=bool(row['passed'])
    row['width_over_rest']=float(np.linalg.norm((v[c[6]]+v[c[13]]-v[c[0]]-v[c[7]])/2)/length)
    Image.fromarray(render).save(out/'closed_revised.png');Image.fromarray(warp).save(out/'closed_geometry_only.png')
    Image.fromarray(np.round(alpha*255).astype(np.uint8)).save(out/'lip_contact_alpha.png')
    np.savez(out/'closed_geometry.npz',target=poses['closed'],solved=v)
    old=Image.open(prior/'closed_new.png')
    sheet=Image.new('RGB',(866,700),'white')
    for i,(im,label) in enumerate([(old,'Previous B/P/M'),(Image.fromarray(render),'Revised: compressed and pursed')]):
        sheet.paste(im,(433*i,30));sheet.paste(im.crop((130,245,202,300)).resize((216,165),Image.Resampling.NEAREST),(433*i,535))
        ImageDraw.Draw(sheet).text((433*i+8,8),label,fill='black')
    sheet.save(out/'closure_comparison.png')
    crops=Image.new('RGB',(864,360),'white')
    for i,im in enumerate([old,Image.fromarray(render)]):
        crops.paste(im.crop((130,245,202,300)).resize((432,330),Image.Resampling.NEAREST),(432*i,30))
        ImageDraw.Draw(crops).text((432*i+8,8),'Previous' if i==0 else 'Revised',fill='black')
    crops.save(out/'closure_crops.png')
    # Old and new share topology, controls, motion weight and transition schedule.
    cv2.setNumThreads(1)
    video=cv2.VideoWriter(str(out/'silent.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),25,(866,700))
    if not video.isOpened():raise RuntimeError('Video writer unavailable')
    warm=[p.copy(),p.copy()];rows=[];histories=[];saved=[]
    for frame in range(100):
        phase=frame%50
        blend=.5-.5*np.cos(np.pi*phase/12) if phase<13 else (1. if phase<33 else .5+.5*np.cos(np.pi*(phase-33)/16))
        panel=Image.new('RGB',(866,700),'white')
        for version,target_pose in enumerate([oldposes['closed'],poses['closed']]):
            target=p[c]*(1-blend)+target_pose*blend
            solved,diag=solver.solve(target,initial=warm[version]);warped,coverage,_=inverse_warp(image,p,solved,t)
            if version==1:output,contact=compressed_lip_contact(warped,solved[c],blend)
            else:output,contact=warped,np.zeros(image.shape[:2])
            r=geometry_metrics(p,t,solved,c,a,target,length,normal,diag);r.update(validate_mask(contact,solved[c]))
            r.update(frame=frame,version='previous' if version==0 else 'revised',blend=float(blend))
            r['passed']=passes_geometry(r,gates) and r['mask_pass'] and bool(np.all(coverage>=0))
            if r['passed']:warm[version]=solved
            rows.append(r);histories.append(diag);saved.append(solved)
            im=Image.fromarray(output);panel.paste(im,(433*version,30))
            panel.paste(im.crop((130,245,202,300)).resize((216,165),Image.Resampling.NEAREST),(433*version,535))
            ImageDraw.Draw(panel).text((433*version+8,8),('Previous' if version==0 else 'Revised')+' B/P/M | silent closure cycle',fill='black')
        video.write(cv2.cvtColor(np.asarray(panel),cv2.COLOR_RGB2BGR))
    video.release()
    ffmpeg=str(Path('.tools/aligner/Library/bin/ffmpeg.exe').resolve())
    subprocess.run([ffmpeg,'-v','error','-nostdin','-y','-i',str(out/'silent.mp4'),'-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'closure_motion_comparison.mp4')],check=True)
    cap=cv2.VideoCapture(str(out/'closure_motion_comparison.mp4'));count=0
    while cap.read()[0]:count+=1
    cap.release();assert count==100
    with (out/'motion_metrics.csv').open('w',newline='',encoding='utf-8') as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    np.save(out/'motion_vertices.npy',np.asarray(saved));save_json(out/'solver_logs.json',histories)
    report=dict(status='REVIEW_REQUIRED',user_request='B/P/M should be more compressed and pursed; other four shapes accepted',
        static=row,motion_failed_frames=[(r['version'],r['frame']) for r in rows if not r['passed']],
        other_four_target_arrays_unchanged=unchanged,settings=settings['closed'],source_mesh_sha256=digest(prior/'mesh.npz'),
        contact_treatment='Thin residual strip recolored from adjacent painted lips with a subtle crease; distinct from a dark cavity fill',
        limitations='Positive geometric strip retained to avoid foldovers. This is authored 2D lip contact, not reconstructed anatomy.',
        code_hashes={str(f):digest(f) for f in Path('src/portraits').glob('*.py')})
    save_json(out/'run.json',report)
    (out/'START_HERE.txt').write_text('''B/P/M CLOSURE REVISION

Open closure_comparison.png or closure_crops.png: previous LEFT, revised RIGHT.
Then play closure_motion_comparison.mp4 (4 seconds, silent) to check compression
and release. Corners move inward; the lip body is vertically compressed. A thin
painted contact treatment suppresses the stretched original interior highlight
using adjacent lip colors, not the rejected dark cavity fill.

The four other articulation target arrays are exactly unchanged. Their previous
appearance is accepted based on your feedback; this review concerns B/P/M only.
The original speech clip is preserved pending acceptance of the revised closure.
Geometry and contact paint are separately available as closed_geometry_only.png
and lip_contact_alpha.png. run.json reports all automated checks and limitations.

Does the revised closure look sufficiently compressed/pursed without looking
pinched or unnatural? Check the release transition for a seam or color pop.

Artwork credit: Mauritshuis, The Hague.
''',encoding='utf-8')
    (out/'artwork_credits.txt').write_bytes(Path('proposal_revision/credits/artwork_sources.txt').read_bytes())
    archive=Path('closure-review-001.zip')
    if archive.exists():raise FileExistsError(archive)
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for f in out.iterdir():
            if f.is_file() and f.name!='silent.mp4':z.write(f,f.name)
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    print(json.dumps(dict(archive=str(archive.resolve()),bytes=archive.stat().st_size,static=row,motion_failures=report['motion_failed_frames']),indent=2))


if __name__=='__main__':main()
