"""Package only painted portraits, with matched-motion teeth comparisons."""
import argparse,html,json,shutil,subprocess,zipfile
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from portraits.gallery import ART_CLIPS,TITLES
from portraits.io import digest
from package_gallery import SOURCES

parser=argparse.ArgumentParser();parser.add_argument('--v2',action='store_true');args=parser.parse_args()
label='painted_teeth_v2_review' if args.v2 else 'painted_teeth_review'
root=Path('runs')/label;root.mkdir(exist_ok=False)
ffmpeg=str(Path('.tools/aligner/Library/bin/ffmpeg.exe').resolve())
cards=[];reports=[];credits=[]
for name in ART_CLIPS:
    run=Path('runs')/('teeth-005' if args.v2 else ('teeth-004' if name=='van_gogh' else 'teeth-003'))/name
    report=json.loads((run/'run.json').read_text());rows=json.loads((run/'metrics.json').read_text())
    assert not report['geometry_failed_frames'] and not report['mask_failed_frames']
    assert all(r['dental_mask_pass'] for r in rows)
    assert report['holes']==report['protected_pixel_max_difference']==0
    dest=root/name;dest.mkdir()
    for file in ['speaking_portrait.mp4','before_after.mp4','contact_sheet.jpg','source.png','run.json','metrics.json','dental_model.json','transcript.txt']:
        shutil.copy2(run/file,dest/file)
    shutil.copy2(Path('runs/teeth-previews')/(name+'.jpg'),dest/'peak_closeup.jpg')
    mesh=np.load(run/'mesh.npz');p=mesh['P'][mesh['control_ids']]
    width=np.linalg.norm(p[6]-p[0]);center=(p[0]+p[6])/2
    cw=int(width*2)//2*2;ch=int(cw*.75)//2*2
    x=max(0,min(448-cw,int(center[0]-cw/2)));y=max(0,min(560-ch,int(center[1]-ch*.3)))
    filters=f'[0:v]split=2[a][b];[a]crop={cw}:{ch}:{x}:{y},scale=448:336[l];[b]crop={cw}:{ch}:{x+448}:{y},scale=448:336[r];[l][r]hstack[v]'
    subprocess.run([ffmpeg,'-v','error','-nostdin','-y','-i',str(dest/'before_after.mp4'),'-filter_complex',filters,
        '-map','[v]','-map','0:a:0','-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-c:a','copy',
        '-movflags','+faststart',str(dest/'closeup_comparison.mp4')],check=True)
    peak=max(rows,key=lambda r:r['tooth_visible_area'])['frame']
    cap=cv2.VideoCapture(str(dest/'speaking_portrait.mp4'));cap.set(cv2.CAP_PROP_POS_FRAMES,peak)
    ok,frame=cap.read();cap.release();assert ok
    Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)).save(dest/'preview.jpg',quality=93)
    title=TITLES[name];credit,url=SOURCES[name]
    credits.append(f'{title}: {credit}\n{url}\nAudio: {report["provenance"]["speaker"]}; {report["provenance"]["utterance"]}\n')
    extra='<p><a href="van_gogh_mesh_correction.jpg">Van Gogh: old vs corrected M-shaped lip mesh</a></p>' if name=='van_gogh' else ''
    cards.append(f'''<article><h2>{html.escape(title)}</h2><video controls preload="none" poster="{name}/preview.jpg" src="{name}/speaking_portrait.mp4"></video>
<p><a href="{name}/closeup_comparison.mp4">Play close-up comparison with audio</a> · <a href="{name}/before_after.mp4">Full before/after</a></p>
<p>Comparisons: left = {'previous flat teeth' if args.v2 else 'cavity only'}; right = {'individually shaped teeth' if args.v2 else 'procedural teeth'}. Both use identical portrait motion and audio.</p>{extra}
<p><a href="{name}/peak_closeup.jpg">Source / cavity / teeth still</a> · <a href="{name}/contact_sheet.jpg">Six frames</a></p>
<p>{html.escape(report['provenance']['transcript'])}</p><p class="small">{html.escape(credit)} · <a href="{url}">Source</a></p></article>''')
    reports.append(report)
shutil.copy2('runs/teeth-previews/van_gogh_mesh_correction.jpg',root/'van_gogh_mesh_correction.jpg')
shutil.copy2('data/gallery/portrait_corrections/van_gogh.json',root/'van_gogh_control_correction.json')
note='''Painted portraits only. No photographic portraits, hand-painted tooth assets, donor teeth, or generative image model.
Teeth are deterministic curved upper/lower arches fitted from the painted mouth. Upper teeth stay in the upper-face coordinate system; lower teeth follow jaw descent. Lip contours occlude the arches. Color and fixed texture come from each painting. Divisions, curvature and shading are geometric priors; hidden anatomy is not recovered.
Automatic bright-pixel tooth extraction is disabled for these paintings because paint highlights can be mistaken for teeth. All four use the procedural prior and locally sampled paint texture.
Van Gogh's lip controls were corrected by visual inspection to follow the painted red M shape; one overlapping jaw control was moved below the lip. These are source annotation corrections, not manual tooth drawing. The Van Gogh before/after comparison uses the corrected mesh on BOTH sides, isolating the dental layer.
Motion/audio are unchanged from the pilot gallery: our contextual ridge model with four RAVDESS actor recordings, two sentences, and actors present in training. No new audio-only generalization claim.
Geometry, original mouth masks, dental masks, coverage and stationary-pixel checks pass for every packaged frame. Human review of anatomy, visual naturalness and synchronization remains pending. Passing geometric checks does not establish photorealism or M2 timing accuracy.
Review close-ups: Do teeth look appropriate to the painting? Do they stay stable as lips move? Are teeth hidden at closure? Does Van Gogh's mouth now follow the painted lip?
'''
if args.v2:
    note+='\nV2 replaces the continuous tooth bands with eight individual crowns per row: central/lateral incisors, canines, and visible premolars. Crown widths, lengths, rounded edges and canine tips vary by tooth type. Convex surface shading, curved-arch recession and lip shadows add depth. The narrower lower row descends and shifts laterally with the jaw, with a hinge-based projection changing its apparent height and recession. Upper teeth stay attached to the upper face. This is a procedural 2.5D approximation, not a dental scan or full 3D anatomical model. Comparisons show V1 vs V2.\n'
(root/'README.txt').write_text('Open index.html in a browser. All videos have audio.\n\n'+note,encoding='utf-8')
(root/'CREDITS.txt').write_text('\n'.join(credits)+'\nAll images cropped, resized and animated; mouth interiors procedurally composited.\nAudio: Livingstone & Russo, RAVDESS (2018), https://zenodo.org/records/1188976\nCC BY-NC-SA 4.0: https://creativecommons.org/licenses/by-nc-sa/4.0/\nRAVDESS-based adaptations supplied under CC BY-NC-SA 4.0.\nMotion annotation dataset: Swanson, Livingstone & Russo (2019), https://zenodo.org/records/3255102\n',encoding='utf-8')
(root/'index.html').write_text('''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Painted portraits: procedural teeth</title>
<style>body{font:17px/1.5 system-ui;max-width:1200px;margin:30px auto;padding:0 24px;background:#eeeae1;color:#242424}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:24px}article{background:white;padding:20px;border-radius:12px}video{width:100%;max-height:600px}a{color:#215b8b}.small{font-size:14px}footer{white-space:pre-line;margin:30px 0}</style>
<h1>Painted portraits with procedural teeth</h1><p>Play one video at a time. Start with the close-up comparisons: previous version on the left, revised teeth on the right.</p><p><a href="CREDITS.txt">Sources and licenses</a> · <a href="van_gogh_mesh_correction.jpg">Van Gogh mesh correction</a></p><main>'''+''.join(cards)+'</main><footer>'+html.escape(note)+'</footer></html>',encoding='utf-8')
(root/'validation_summary.json').write_text(json.dumps(reports,indent=2))
code=root/'implementation';code.mkdir()
for file in ['src/portraits/dental.py','src/portraits/dental_v1.py','src/portraits/gallery.py','tests/test_dental.py','tests/test_gallery.py']:
    shutil.copy2(file,code/Path(file).name)
(root/'SHA256.json').write_text(json.dumps({str(p.relative_to(root)).replace('\\','/'):digest(p) for p in root.rglob('*') if p.is_file()},indent=2))
archive=Path(label+'.zip');assert not archive.exists()
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for p in root.rglob('*'):
        if p.is_file():z.write(p,str(Path(root.name)/p.relative_to(root)))
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
target=Path.home()/'Downloads'/archive.name;assert not target.exists()
shutil.copy2(archive,target);assert digest(archive)==digest(target)
print(json.dumps(dict(path=str(target),bytes=target.stat().st_size,sha256=digest(target),frames=sum(r['frames'] for r in reports)),indent=2))
