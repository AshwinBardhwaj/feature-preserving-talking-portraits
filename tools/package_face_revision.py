import copy,html,json,shutil,subprocess,zipfile
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw
from portraits.gallery import ART_CLIPS,TITLES
from portraits.face_revision import LABELS
from portraits.dental import fit_dental_model
from portraits.dental3d import render_scene,posed_arches
from portraits.io import digest
from package_gallery import SOURCES

for name in ART_CLIPS:assert (Path('runs/face-3d-001')/name/'run.json').exists(),name
assert Path('runs/face-stress-001/van_gogh/run.json').exists()
root=Path('runs/face_3d_cheeks_review');root.mkdir(exist_ok=False)
ff=str(Path('.tools/aligner/Library/bin/ffmpeg.exe').resolve())
modes=['old','teeth','cheeks','directional'];cards=[];summary=[];credits=[]
for name in list(ART_CLIPS)+['van_gogh_stress']:
    stress=name.endswith('_stress');portrait='van_gogh' if stress else name
    run=Path('runs')/('face-stress-001' if stress else 'face-3d-001')/portrait
    cfg=json.loads((run/'run.json').read_text());assert cfg['render_pass']
    cfg['source_sha256']=digest(run/'source.png');cfg['audio_sha256']=digest(cfg['audio'])
    cfg['geometry_cache_sha256']={m:digest(run/(m+'_geometry.npz')) for m in ['old','cheeks','directional']}
    assert all(not r['failed'] for r in cfg['geometry'].values())
    dest=root/name;dest.mkdir();summary.append(cfg)
    for file in ['source.png','run.json','setup.json','render_metrics.json','dental_scene.npz','comparison.mp4']+[m+'.mp4' for m in modes]+[m+'_peak.png' for m in modes]+[m+'_geometry.json' for m in ['old','cheeks','directional']]:
        shutil.copy2(run/file,dest/file)
    data=np.load(run/'directional_geometry.npz');p=data['P'][data['C']];width=cfg['width'];center=(p[0]+p[6])/2
    size=int(width*2.35)//2*2;x=max(0,min(448-size,int(center[0]-size/2)));y=max(0,min(560-size,int(center[1]-width*.65)))
    filters='[0:v]split=4[a][b][c][d];'+';'.join(f'[{tag}]crop={size}:{size}:{x+i*448}:{y},scale=448:448[v{i}]' for i,tag in enumerate('abcd'))+';[v0][v1][v2][v3]hstack=inputs=4[v]'
    subprocess.run([ff,'-v','error','-nostdin','-y','-i',str(dest/'comparison.mp4'),'-filter_complex',filters,'-map','[v]','-map','0:a:0','-c:v','libx264','-crf','17','-pix_fmt','yuv420p','-c:a','copy','-movflags','+faststart',str(dest/'closeups.mp4')],check=True)
    sheet=Image.new('RGB',(1792,480),'white')
    for i,m in enumerate(modes):
        crop=Image.open(dest/(m+'_peak.png')).crop((x,y,x+size,y+size)).resize((448,448))
        crop.save(dest/(m+'_closeup.png'));sheet.paste(crop,(i*448,0));ImageDraw.Draw(sheet).text((i*448+6,456),LABELS[i],fill='black')
    sheet.save(dest/'peak_comparison.jpg',quality=95)
    # Source-relative region visualization: exact moving triangle support.
    source=np.asarray(Image.open(dest/'source.png')).copy();mask=np.zeros(source.shape[:2],np.uint8)
    for tri in data['T'][~data['stationary']]:cv2.fillConvexPoly(mask,np.round(data['P'][tri]).astype('int32'),255)
    overlay=source.copy();active=mask>0;overlay[active]=np.round(source[active]*.65+np.array([40,190,160])*.35)
    for q in data['P'][data['C'][38:]]:cv2.circle(overlay,tuple(np.round(q).astype(int)),3,(255,220,30),-1)
    Image.fromarray(overlay).save(dest/'moving_region.png')
    title=TITLES[portrait]+(' — larger-motion stress test (1.3× input)' if stress else '')
    buttons=''.join(f'<button onclick="swapVideo(\'{name}\',\'{m}\')">{html.escape(LABELS[i])}</button>' for i,m in enumerate(modes))
    cards.append(f'''<article><h2>{html.escape(title)}</h2><p>{buttons}</p>
<video id="video-{name}" controls preload="none" poster="{name}/directional_peak.png" src="{name}/directional.mp4"></video>
<p>Buttons switch the same-position video while preserving its time. Use these to see changes without comparing distant columns.</p>
<p><a href="{name}/closeups.mp4">Four-way close-ups with audio</a> · <a href="{name}/comparison.mp4">Four-way full portraits</a> · <a href="{name}/peak_comparison.jpg">Comparison still</a> · <a href="{name}/moving_region.png">Moving cheek region</a></p>
<label>Still comparison <select id="pair-{name}" onchange="stillPair('{name}')"><option value="old,teeth">Previous teeth / 3D teeth</option><option value="teeth,cheeks">Fixed cheeks / moving cheeks</option><option value="cheeks,directional">Uniform / stronger directional stiffness</option><option value="old,directional">Previous / all changes</option></select></label>
<label><input type="checkbox" onchange="blink('{name}',this.checked)"> Blink between selected stills</label><button onpointerdown="stillSide('{name}',1)" onpointerup="stillSide('{name}',0)" onpointerleave="stillSide('{name}',0)">Hold to see AFTER</button>
<p id="state-{name}">Before</p><img class="toggle" id="still-{name}" src="{name}/old_closeup.png" alt="Aligned mouth and cheek comparison">
<p>Actual maximum added cheek-control movement: {cfg['max_cheek_control_displacement_px']:.2f}px. Strong directional vs uniform mesh difference: {cfg['max_directional_vs_uniform_px']:.2f}px maximum. Close-ups enlarge both images equally; motion differences are not amplified.</p></article>''')
    if not stress:
        credit,url=SOURCES[name];credits.append(TITLES[name]+': '+credit+'\n'+url+'\n')

# Isolated mesh views demonstrate the real volume and posterior rows. These
# are geometry diagnostics, clearly separate from the painted results.
run=Path('runs/face-3d-001/mona_lisa');data=np.load(run/'directional_geometry.npz');source=np.asarray(Image.open(run/'source.png'))
base=fit_dental_model(source,data['P'][data['C']],envelope=data['targets'])
p=base['source_controls'].copy();width=base['width'];basis=base['basis'];center=base['center']
local=(p-center)@basis/width
local[:7,0]=np.linspace(-1,1,7);local[7:14,0]=local[:7,0];local[:7,1]=-.35;local[7:14,1]=.65;local[14:18,1]+=.18
controls=local@basis.T*width+center
sheet=Image.new('RGB',(1200,330),'white')
for i,angle in enumerate([0,.55,1.05]):
    model=copy.deepcopy(base);model.pop('_upper_cache',None)
    r=np.array([[np.cos(angle),0,np.sin(angle)],[0,1,0],[-np.sin(angle),0,np.cos(angle)]])
    model['scene']['rotation']=r@model['scene']['rotation']
    rgb,_,_=render_scene(model,controls,(-.95,-.25,.95,.7),(400,300))
    sheet.paste(Image.fromarray(np.clip(rgb,0,255).astype('uint8')),(i*400,0))
    ImageDraw.Draw(sheet).text((i*400+10,310),['Front geometry','Oblique geometry','Side geometry'][i],fill='black')
sheet.save(root/'dental_geometry.jpg',quality=95)
v1,f1,_,_=posed_arches(base,controls)[0];v2,f2,_,_=posed_arches(base,controls)[1]
vertices=np.vstack([v1,v2]);faces=np.vstack([f1,f2+len(v1)])
with (root/'dental_geometry.obj').open('w') as f:
    f.write('# Procedural 28-crown dental geometry, normalized mouth-width units\n')
    for v in vertices:f.write('v '+' '.join(f'{x:.8f}' for x in v)+'\n')
    for face in faces:f.write('f '+' '.join(str(int(x)+1) for x in face)+'\n')
notes='''3D DENTAL ARCHES, CHEEK MOTION, AND VISIBLE DEFORMATION COMPARISONS

Painted portraits only. Training remains deferred. Existing speech-to-mouth model unchanged. Van Gogh's M-shaped lip correction retained.
The dental scene now contains 14 closed 3D crown meshes per arch: central/lateral incisors, canines, two premolars and two molars on each side. Each crown has nonzero depth, rounded walls, end caps and type-specific edge shape. A fixed perspective camera, interpolated surface normals, shared z-buffer, source-colored enamel, rear recession and inner-cheek surfaces replace the 2.5D renderer. The lower arch rotates about a 3D hinge and shifts laterally with the jaw; upper teeth remain attached to the upper face. Arch width is fitted ONCE to the full requested mouth-width envelope, not stretched separately each frame. Rear teeth continue past the visible lip span and recede behind cheek surfaces. Small dark mouth corners remain physically plausible; the mouth is not filled edge-to-edge with white teeth.
Sampling uses a fixed source-relative camera grid and 8x supersampling with display-scale filtering. Upper geometry is cached without changing pixels. No generative AI, donor teeth or hand-painted tooth assets. This is generic procedural anatomy, not recovered subject-specific dentistry. The isolated geometry image/OBJ is a diagnostic, not a painted output.

Cheeks: six portrait landmark sites extend the moving mesh into the lower cheeks. Motion is inferred from matching RAVDESS OpenFace 68-point jaw/corner tracks, stable-face aligned, blended by site height, smoothed 65ms, and smoothly bounded to 0.055 mouth widths. The tracks do NOT directly measure cheek skin, so this is video-guided support motion rather than cheek ground truth. Actor video/audio offsets remain independently unmeasured. No arbitrary periodic ripples are added. Distant surroundings remain anchored; the support map shows the exact moving collar. A narrow region adjoining the jaw can move with the silhouette, as in the earlier approved jaw treatment.

Stronger directional stiffness: gain 30, anisotropy 0.97, same area-weighted rigidity budget and target weight 100 as uniform. A gain-80 candidate failed the Vermeer peak-pose safety check and was rejected. The packaged gain-30 candidate passed every full-clip geometry check. The same target curves are used in the uniform/directional comparison. This is deformation regularization, not improved audio alignment. Visual differences can remain small at normal scale; blink controls show actual aligned outputs without amplifying displacement.

Columns: previous 2.5D teeth + fixed cheeks; new 3D teeth on the same narrow mesh; new 3D teeth + inferred cheeks with uniform stiffness; same cheeks with stronger directional stiffness. The first pair isolates teeth, middle pair isolates cheek support (including expanded mesh), last pair isolates stiffness. All include the same original speech audio once. The separate Van Gogh stress clip uses 1.3x input motion for BOTH variants and is clearly labelled; it is not the normal speech result.

Review all four normal clips, especially widening/closure, far tooth edges, chin/cheek motion and stationary surroundings. The automated checks do not establish perfection, naturalness or subject-specific anatomical accuracy. Human visual review remains necessary. No M2 timing-accuracy claim.
'''
(root/'README.txt').write_text('Open index.html. Start with the same-position buttons and blinking close-ups.\n\n'+notes,encoding='utf-8')
(root/'METHODS.txt').write_text(notes,encoding='utf-8')
(root/'CREDITS.txt').write_text('\n'.join(credits)+'\nImages cropped, mesh-warped and composited. Audio: Livingstone & Russo, RAVDESS (2018), https://zenodo.org/records/1188976\nVideo landmarks: Swanson, Livingstone & Russo (2019), https://zenodo.org/records/3255102\nRAVDESS-derived adaptations CC BY-NC-SA 4.0, https://creativecommons.org/licenses/by-nc-sa/4.0/\n',encoding='utf-8')
(root/'validation_summary.json').write_text(json.dumps(summary,indent=2))
js='''const timers={},sides={};function swapVideo(id,mode){const v=document.getElementById('video-'+id),t=v.currentTime,playing=!v.paused;v.pause();v.onloadedmetadata=()=>{v.currentTime=Math.min(t,v.duration);if(playing)v.play().catch(()=>{});};v.src=id+'/'+mode+'.mp4';v.load();}function stillSide(id,side){sides[id]=side;const pair=document.getElementById('pair-'+id).value.split(',');document.getElementById('still-'+id).src=id+'/'+pair[side]+'_closeup.png';document.getElementById('state-'+id).textContent=side?'After':'Before';}function stillPair(id){stillSide(id,0);}function blink(id,on){clearInterval(timers[id]);if(on)timers[id]=setInterval(()=>stillSide(id,1-(sides[id]||0)),650);else stillSide(id,0);}'''
(root/'index.html').write_text('''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>3D teeth and cheek motion</title><style>body{font:17px/1.5 system-ui;background:#eeeae1;color:#242424;max-width:1200px;margin:28px auto;padding:0 24px}article{background:white;border-radius:12px;padding:24px;margin:24px 0}video{width:448px;max-width:100%;max-height:600px}button,select{font:inherit;margin:4px;padding:7px}a{color:#215b8b}.toggle{width:720px;max-width:100%;image-rendering:auto}label{display:inline-block;margin:8px}</style><h1>3D teeth and coordinated cheek motion</h1><p>Normal speech first; labelled larger-motion stress test last. Switch videos in place or blink the aligned stills to see the differences clearly.</p><p><a href="dental_geometry.jpg">Isolated 3D dental views</a> · <a href="dental_geometry.obj">Actual mesh OBJ</a> · <a href="METHODS.txt">Methods and limitations</a> · <a href="CREDITS.txt">Credits</a></p>'''+''.join(cards)+'<script>'+js+'</script></html>',encoding='utf-8')
code=root/'implementation';code.mkdir()
for file in ['src/portraits/dental.py','src/portraits/dental3d.py','src/portraits/cheek_motion.py','src/portraits/face_revision.py','tests/test_dental3d.py']:
    shutil.copy2(file,code/Path(file).name)
(root/'SHA256.json').write_text(json.dumps({str(p.relative_to(root)).replace('\\','/'):digest(p) for p in root.rglob('*') if p.is_file()},indent=2))
archive=Path('face_3d_cheeks_review.zip');assert not archive.exists()
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for p in root.rglob('*'):
        if p.is_file():z.write(p,str(Path(root.name)/p.relative_to(root)))
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
target=Path.home()/'Downloads'/archive.name;assert not target.exists();shutil.copy2(archive,target)
assert digest(archive)==digest(target)
print(json.dumps(dict(path=str(target),bytes=target.stat().st_size,sha256=digest(target)),indent=2))
