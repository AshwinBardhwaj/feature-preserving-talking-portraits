import ast,json,re,shutil,subprocess,zipfile
from pathlib import Path
from portraits.io import digest

root=Path('runs/brushstroke_review');ff=str(Path('.tools/aligner/Library/bin/ffprobe.exe').resolve())
videos=list(root.glob('*/*.mp4'));assert len(videos)==24
reports=json.loads((root/'validation_summary.json').read_text())
expected={r['portrait']:next(iter(r['variants'].values()))['frames'] for r in reports}
for path in videos:
    info=json.loads(subprocess.check_output([ff,'-v','error','-count_frames','-show_streams','-of','json',str(path)]))
    video=next(s for s in info['streams'] if s['codec_type']=='video')
    audio=next(s for s in info['streams'] if s['codec_type']=='audio')
    assert int(video['nb_read_frames'])==expected[path.parent.name]
    assert abs(float(video['duration'])-float(audio['duration']))<=1/30
for page in root.glob('*.html'):
    for path in re.findall(r'(?:href|src)="([^"]+)"',page.read_text(encoding='utf-8')):
        if not path.startswith(('http','data:','#')):assert (root/path).exists(),path
editor=(root/'override_editor.html').read_text(encoding='utf-8')
check=Path('.tools/brush_override_check.js');check.write_text(re.search('<script>(.*?)</script>',editor,re.S).group(1),encoding='utf-8')
subprocess.run(['node','--check',str(check)],check=True)
# Refresh implementation notes after a scalar-override clarification. The
# default rendered results are unaffected; archive replacement is hash-guarded.
old='a82b70a10e54ed63fc668e121e15605d6600bd90fd74bde7eedff683b0ddd221'
archive=Path('brushstroke_review.zip');target=Path.home()/'Downloads'/archive.name
assert digest(archive)==digest(target)==old
tree=ast.parse(Path('tools/package_brushstroke.py').read_text(encoding='utf-8'))
methods=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='methods' for t in n.targets))
(root/'METHODS.txt').write_text(methods,encoding='utf-8')
(root/'README.txt').write_text('Open index.html. Play one video at a time. Each comparison has the same audio once.\n\n'+methods,encoding='utf-8')
for file in ['src/portraits/arap.py','src/portraits/brushstroke.py','src/portraits/brushstroke_review.py','tests/test_brushstroke.py']:
    shutil.copy2(file,root/'implementation'/Path(file).name)
(root/'SHA256.json').write_text(json.dumps({str(p.relative_to(root)).replace('\\','/'):digest(p) for p in root.rglob('*') if p.is_file() and p.name!='SHA256.json'},indent=2))
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for p in root.rglob('*'):
        if p.is_file():z.write(p,str(Path(root.name)/p.relative_to(root)))
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
shutil.copy2(archive,target);assert digest(archive)==digest(target)
print(json.dumps(dict(videos=len(videos),archive=str(target),bytes=target.stat().st_size,sha256=digest(target)),indent=2))
lines=['Brushstroke-aware and directional ARAP, 2026-11-18','',
       'Training deferred at user request. No VOCASET training performed. Mesh archive exists; matched speech audio missing.',
       '45 tests passed. 24 review videos verified with audio, exact expected frame counts, durations within one frame; local HTML links and editor JS syntax checked.',
       'Both new automatic variants: all 882 frames pass geometry/mask gates. Uniform baseline all 441 pass. Authored baseline fails solver convergence on Van Gogh frames 76-78; retained and flagged, no mask retuning, no folds. All frames retain protected pixels and have no holes.',
       'Manual overrides affect scalar stiffness, not image-derived directional confidence. Equal rigidity budget; same targets/audio/teeth/anchors in every arm.',
       'Measured reduction in mean along-stroke RMS strain relative to uniform:']
for report in reports:
    arms=report['variants'];base=arms['uniform']['mean_stroke_strain_rmse']
    values={m:round(100*(1-arms[m]['mean_stroke_strain_rmse']/base),2) for m in ['auto','anisotropic']}
    lines.append(report['portrait']+': '+json.dumps(values))
lines+=['','Directional improves on automatic isotropic for Van Gogh and Rembrandt, but not on Mona Lisa/Vermeer along-strain; it improves tracking relative to automatic on all four. Do not claim a universal aesthetic winner. Strain is a proxy, not human-rated brushstroke fidelity. Static overlays/previews inspected; user motion/appearance review pending.',
        'Verified archive: '+str(target),'SHA256 '+digest(target)]
Path('reports/2026-11-18-brushstroke-ablation.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
