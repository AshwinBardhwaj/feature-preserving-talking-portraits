"""Offline, auditable automatic/manual/directional stiffness comparisons."""
import html,json,shutil,subprocess,zipfile,csv
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw
from portraits.gallery import ART_CLIPS,TITLES
from portraits.brushstroke_review import MODES,LABELS
from portraits.io import digest
from package_gallery import SOURCES

root=Path('runs/brushstroke_review');root.mkdir(exist_ok=False)
ffmpeg=str(Path('.tools/aligner/Library/bin/ffmpeg.exe').resolve())
cards=[];summaries=[];table=[];credits=[]
for name in ART_CLIPS:
    run=Path('runs/brushstroke-001')/name;dest=root/name;dest.mkdir()
    report=json.loads((run/'run.json').read_text())
    for mode,stats in report['variants'].items():
        if mode!='manual':assert not stats['failed_frames'],(name,mode)
        assert not stats['mask_failed_frames'],(name,mode)
        assert stats['holes']==stats['protected_pixel_max_difference']==0
        baseline=report['variants']['uniform']['mean_stroke_strain_rmse']
        table.append(dict(portrait=name,variant=mode,stroke_strain_rmse=stats['mean_stroke_strain_rmse'],
            change_vs_uniform_percent=100*(stats['mean_stroke_strain_rmse']/baseline-1),
            cross_stroke_strain_rmse=stats['mean_cross_stroke_strain_rmse'],tracking_rmse=stats['mean_tracking_rmse'],
            max_tracking_error=stats['max_tracking_error'],chin_max_displacement_px=stats['chin_max_displacement_px'],
            p95_render_seconds=stats['render_p95_seconds'],failed_frames=len(stats['failed_frames'])))
    summaries.append(report)
    for filename in ['comparison.mp4','peak_comparison.jpg','source.png','manual_mask.png','automatic_confidence.jpg','gradient_coherence.jpg','stroke_directions.jpg','run.json','metrics.json','manual_regions.json','stiffness.npz','structure_tensor.npz']+[mode+'.mp4' for mode in MODES]:
        shutil.copy2(run/filename,dest/filename)
    mesh=np.load(run/'mesh.npz');p=mesh['P'][mesh['control_ids']];width=np.linalg.norm(p[6]-p[0]);center=(p[0]+p[6])/2
    size=int(width*2.8)//2*2;x=max(0,min(448-size,int(center[0]-size/2)));y=max(0,min(560-size,int(center[1]-.45*width)))
    filters='[0:v]split=4[a][b][c][d];'+';'.join(f'[{tag}]crop={size}:{size}:{x+448*i}:{y},scale=448:448[v{i}]' for i,tag in enumerate('abcd'))+';[v0][v1][v2][v3]hstack=inputs=4[v]'
    subprocess.run([ffmpeg,'-v','error','-nostdin','-y','-i',str(dest/'comparison.mp4'),'-filter_complex',filters,
        '-map','[v]','-map','0:a:0','-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-c:a','copy','-movflags','+faststart',str(dest/'closeup_comparison.mp4')],check=True)
    sheet=Image.new('RGB',(1792,480),'white')
    for i,mode in enumerate(MODES):
        im=Image.open(run/(mode+'_peak.png')).crop((x,y,x+size,y+size)).resize((448,448))
        sheet.paste(im,(448*i,0));ImageDraw.Draw(sheet).text((448*i+8,457),LABELS[i],fill='black')
    sheet.save(dest/'peak_closeup.jpg',quality=95)
    # Independent difference visualization, explicitly amplified and not a render.
    before=np.asarray(Image.open(run/'uniform_peak.png')).astype(float)
    after=np.asarray(Image.open(run/'anisotropic_peak.png')).astype(float)
    diff=np.clip(np.abs(after-before).max(2)*8,0,255).astype('uint8')
    heat=cv2.applyColorMap(diff,cv2.COLORMAP_INFERNO)[...,::-1]
    Image.fromarray(heat).save(dest/'difference_x8.png')
    credit,url=SOURCES[name];credits.append(f'{TITLES[name]}: {credit}\n{url}\n')
    rows=''.join(f'<tr><td>{html.escape(LABELS[MODES.index(r["variant"])])}</td><td>{r["stroke_strain_rmse"]:.5f}</td><td>{r["change_vs_uniform_percent"]:+.1f}%</td><td>{r["tracking_rmse"]:.5f}</td><td>{r["failed_frames"]}</td></tr>' for r in table if r['portrait']==name)
    failed=report['variants']['manual']['failed_frames']
    failure_note=f'<p><strong>Authored-mask ablation: {len(failed)} failed solver frames ({failed}). These frames are retained and flagged; this variant is not an accepted output.</strong></p>' if failed else ''
    cards.append(f'''<article><h2>{html.escape(TITLES[name])}</h2><p>Left to right: uniform · authored mask · automatic · directional.</p>
<video controls preload="none" poster="{name}/peak_comparison.jpg" src="{name}/comparison.mp4"></video>
<p><a href="{name}/closeup_comparison.mp4">Close-up comparison with audio</a> · <a href="{name}/peak_closeup.jpg">Peak-opening close-up</a></p>
<p><a href="{name}/manual_mask.png">Authored mask</a> · <a href="{name}/automatic_confidence.jpg">Automatic confidence</a> · <a href="{name}/stroke_directions.jpg">Detected directions</a> · <a href="{name}/difference_x8.png">8× pixel-difference diagnostic</a></p>
{failure_note}<table><thead><tr><th>Variant</th><th>Along-stroke strain</th><th>Change vs uniform</th><th>Tracking error</th><th>Failed frames</th></tr></thead><tbody>{rows}</tbody></table>
<p class="small">Lower strain means less stretching/compression along detected texture, not proven visual improvement. Tracking error is normalized by mouth width. <a href="{name}/run.json">Full validation</a></p></article>''')
with (root/'metrics.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(1,2,figsize=(13,4.8),layout='constrained')
names=list(ART_CLIPS);locations=np.arange(4);colors=['#777777','#ad7155','#387bb5','#35816c']
for i,mode in enumerate(MODES):
    subset=[next(r for r in table if r['portrait']==name and r['variant']==mode) for name in names]
    axes[0].bar(locations+(i-1.5)*.2,[r['change_vs_uniform_percent'] for r in subset],width=.19,color=colors[i],label=LABELS[i])
    axes[1].bar(locations+(i-1.5)*.2,[r['tracking_rmse'] for r in subset],width=.19,color=colors[i])
for ax in axes:
    ax.set_xticks(locations,['Mona Lisa','Van Gogh','Rembrandt','Vermeer']);ax.spines[['top','right']].set_visible(False)
axes[0].axhline(0,color='black',linewidth=.6);axes[0].set_ylabel('Along-stroke strain change vs uniform (%)')
axes[0].set_title('Negative = less along-stroke distortion');axes[0].legend(fontsize=8)
axes[1].set_ylabel('Mean tracking RMSE / mouth width');axes[1].set_title('Tracking tradeoff (lower is better)')
fig.suptitle('Matched motion; equal rigidity budget. Authored Van Gogh arm includes 3 failed frames.',fontsize=11)
fig.savefig(root/'measured_comparison.png',dpi=180);plt.close(fig)
(root/'validation_summary.json').write_text(json.dumps(summaries,indent=2))
methods='''BRUSHSTROKE-AWARE AND DIRECTIONAL ARAP ABLATION

Training is deferred at the user's request. All variants use the same existing ridge speech predictor, audio, 30 fps timestamps, corrected portrait meshes, mouth targets, anchors, V2 teeth and compositing. Painted portraits only. This changes deformation, not speech alignment.

Automatic stiffness: RGB image is band-passed (Gaussian sigma 0.8 minus 3.2 pixels), differentiated, and local gradient outer products are averaged (sigma 2.2). J = average(gradient * gradient^T). Coherence = (lambda_max-lambda_min)/(lambda_max+lambda_min). Confidence also multiplies a strength term s/(s+s80), preventing smooth illumination from becoming stiff through coherence alone. The smaller-eigenvalue eigenvector is the stroke tangent. Tensor components are averaged at four barycentric samples per triangle before eigendecomposition. Rest-image fields are fixed across frames.

Authored baseline: explicitly recorded image-space polygons select painted contours/hair/beard/cheek regions; masks are feathered by 2px. These masks were authored by the implementing agent before seeing scores, not supplied by a human participant. This is an automatic-vs-authored ablation, not a user study.

Raw scalar stiffness = 1 + 4*confidence (or authored mask value). We divide by its area-weighted mean over moving triangles so ALL variants have the same rigidity budget. Thus smooth regions may be softer than the uniform baseline. Motion control weight remains 100 for every arm. Automatic and directional variants share scalar weights exactly.

Directional energy per triangle:
E_t = a_t * w_t * trace((F_t-R_t) M_t (F_t-R_t)^T)
M_t = (1-r_t) I + 2 r_t (d_t d_t^T), r_t=0.8*confidence_t.
Along-stroke eigenvalue is 1+r; across-stroke is 1-r. Equal trace 2 isolates directionality from scalar stiffness. M is positive definite. This quadratic penalty allows both compression AND extension more readily across strokes; it is not a one-sided compression law.
Correct local minimizer R=polar(F M), not polar(F). Global matrix uses C M C^T; RHS uses C M R^T. Existing exact anchors, determinant line search and convergence/iteration limits remain unchanged. Tests cover rigid invariance, directional response, correct local rotations, descending energy and identity-metric equivalence.

Evaluation: same image-derived texture confidence and triangle areas weight every arm's along-stroke strain RMS, using moving triangles outside the source mouth. Fixed background is excluded. Per-frame RMS values are averaged over clips. Along-strain = ||F d||-1; across-strain uses its perpendicular. These are deformation proxies, not semantic brushstroke or aesthetic ground truth. Natural facial contours and image edges may also be detected as texture. The maps and actual videos are provided for review. No claim of improvement on every portrait or human-rated naturalness.

All original geometry/mask gates remain enforced for accepted outputs. Van Gogh's authored-mask baseline stalls at the determinant safety margin on frames 76-78; those frames are retained and explicitly flagged, not replaced or counted as passes. No folds occur, but the solver convergence criterion fails. That manually weighted variant is an experimental failure, not an accepted result; aggregate scores include its failed frames. No manual masks were retuned after seeing this outcome. Render timings include concurrent CPU execution and are not a controlled benchmark. The fixed exterior collar is unchanged. Appearance differences may be subtle at full view; use the close-ups. The 8x difference image is an explicitly amplified diagnostic, not the actual output.

Manual override: open override_editor.html, select a painting, paint Stiffen/Soften, or erase back to automatic. Download an RGBA PNG. Red encodes desired stiffness score (white=1, black=0), alpha selects override support (transparent=automatic). The same override affects scalar stiffness in both automatic arms; directional confidence stays image-derived so painting on a smooth region cannot invent a stroke direction. Run on Windows, replacing the example paths:
.venv-animation/Scripts/python.exe -m portraits.brushstroke_review van_gogh --output brushstroke-custom-001 --override-mask "C:/Users/Joshua Zhou/Downloads/van_gogh_override.png"
The output directory must be new. The editor only exports a mask; it does not rerender videos in the browser.

References:
OpenCV structure tensor theory: https://docs.opencv.org/4.x/d4/d70/tutorial_anisotropic_image_segmentation_by_a_gst.html
Sorkine & Alexa (2007), ARAP background: https://igl.ethz.ch/projects/ARAP/arap_web.pdf
The directional rest-metric implementation and ablation in this package are our project code; no pretrained deformation model.
'''
(root/'METHODS.txt').write_text(methods,encoding='utf-8')
(root/'README.txt').write_text('Open index.html. Play one video at a time. Each comparison has the same audio once.\n\n'+methods,encoding='utf-8')
(root/'CREDITS.txt').write_text('\n'.join(credits)+'\nImages cropped, resized and deformed; procedural mouth interiors. Audio: Livingstone & Russo, RAVDESS (2018), https://zenodo.org/records/1188976\nRAVDESS adaptations: CC BY-NC-SA 4.0, https://creativecommons.org/licenses/by-nc-sa/4.0/\nMotion annotation dataset: Swanson, Livingstone & Russo (2019), https://zenodo.org/records/3255102\n',encoding='utf-8')
(root/'index.html').write_text('''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Brushstroke stiffness comparisons</title>
<style>body{font:17px/1.5 system-ui;max-width:1400px;margin:32px auto;padding:0 24px;background:#eeeae1;color:#242424}article{background:white;padding:24px;margin:24px 0;border-radius:12px}video{width:100%}a{color:#215b8b}table{border-collapse:collapse;width:100%}td,th{text-align:left;padding:8px;border-bottom:1px solid #ddd}.small{font-size:14px}</style>
<h1>Brushstroke-aware deformation</h1><p>Matched speech and motion across four stiffness variants. Training is deferred. Use the close-ups to judge paint preservation and mouth freedom.</p><p><a href="override_editor.html">Paint a manual override</a> · <a href="METHODS.txt">Method and limitations</a> · <a href="metrics.csv">Measured results</a> · <a href="CREDITS.txt">Credits</a></p><img src="measured_comparison.png" alt="Measured texture distortion and tracking tradeoffs" style="width:100%">'''+''.join(cards),encoding='utf-8')
editor='''<!doctype html><html lang="en"><meta charset="utf-8"><title>Paint stiffness overrides</title><style>body{font:17px system-ui;max-width:850px;margin:24px auto;background:#eeeae1}button,select,input{font:inherit;margin:6px}#stage{position:relative;width:448px;height:560px}#stage img,#stage canvas{position:absolute;inset:0;width:448px;height:560px}canvas{touch-action:none}p{line-height:1.5}</style><h1>Paint a stiffness override</h1><p>White areas stiffen; black areas soften. Erase restores automatic weighting. This exports a mask; applying it requires rerendering with the project command in <a href="METHODS.txt">Methods</a>.</p>
<select id="portrait"><option value="van_gogh">Van Gogh</option><option value="mona_lisa">Mona Lisa</option><option value="rembrandt">Rembrandt</option><option value="young_woman">Vermeer</option></select><select id="mode"><option value="1">Stiffen</option><option value="0">Soften</option><option value="erase">Restore automatic</option></select><label>Brush size <input id="size" type="range" min="2" max="40" value="14"></label><button id="clear">Clear mask</button><button id="download">Download mask</button><div id="stage"><img id="source" alt="Selected painted portrait"><canvas id="paint" width="448" height="560"></canvas></div><p id="status">No override painted.</p>
<script>const canvas=document.getElementById('paint'),ctx=canvas.getContext('2d'),select=document.getElementById('portrait'),mode=document.getElementById('mode'),size=document.getElementById('size'),status=document.getElementById('status');let down=false,last=null;function reset(){ctx.clearRect(0,0,448,560);status.textContent='No override painted.';}function load(){document.getElementById('source').src=select.value+'/source.png';reset();}select.onchange=load;document.getElementById('clear').onclick=reset;load();function point(e){const r=canvas.getBoundingClientRect();return [(e.clientX-r.left)*448/r.width,(e.clientY-r.top)*560/r.height];}function draw(e){if(!down)return;const p=point(e);ctx.globalCompositeOperation=mode.value==='erase'?'destination-out':'source-over';ctx.strokeStyle=mode.value==='0'?'black':'white';ctx.fillStyle=ctx.strokeStyle;ctx.lineWidth=Number(size.value)*2;ctx.lineCap='round';ctx.beginPath();ctx.moveTo(...(last||p));ctx.lineTo(...p);ctx.stroke();ctx.beginPath();ctx.arc(p[0],p[1],Number(size.value),0,Math.PI*2);ctx.fill();last=p;status.textContent='Mask edited. Download to apply it in the renderer.';}canvas.onpointerdown=e=>{down=true;last=null;canvas.setPointerCapture(e.pointerId);draw(e);};canvas.onpointermove=draw;canvas.onpointerup=()=>{down=false;last=null;};canvas.onpointercancel=canvas.onpointerup;document.getElementById('download').onclick=()=>{const a=document.createElement('a');a.download=select.value+'_override.png';a.href=canvas.toDataURL('image/png');a.click();};</script></html>'''
(root/'override_editor.html').write_text(editor,encoding='utf-8')
code=root/'implementation';code.mkdir()
for file in ['src/portraits/arap.py','src/portraits/brushstroke.py','src/portraits/brushstroke_review.py','tests/test_brushstroke.py']:
    shutil.copy2(file,code/Path(file).name)
(root/'SHA256.json').write_text(json.dumps({str(p.relative_to(root)).replace('\\','/'):digest(p) for p in root.rglob('*') if p.is_file()},indent=2))
archive=Path('brushstroke_review.zip');assert not archive.exists()
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for p in root.rglob('*'):
        if p.is_file():z.write(p,str(Path(root.name)/p.relative_to(root)))
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
target=Path.home()/'Downloads'/archive.name;assert not target.exists()
shutil.copy2(archive,target);assert digest(archive)==digest(target)
print(json.dumps(dict(path=str(target),bytes=target.stat().st_size,sha256=digest(target),table=table),indent=2))
