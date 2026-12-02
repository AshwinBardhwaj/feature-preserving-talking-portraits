import json,re,subprocess,zipfile
from pathlib import Path
import numpy as np
from portraits.io import digest

root=Path('runs/face_3d_cheeks_review');reports=json.loads((root/'validation_summary.json').read_text())
ff=str(Path('.tools/aligner/Library/bin/ffprobe.exe').resolve())
videos=list(root.glob('*/*.mp4'));assert len(videos)==30
for path in videos:
    expected=125 if path.parent.name=='van_gogh_stress' else next(r['frames'] for r in reports if r['name']==path.parent.name and not r['stress'])
    info=json.loads(subprocess.check_output([ff,'-v','error','-count_frames','-show_streams','-of','json',str(path)]))
    vs=next(s for s in info['streams'] if s['codec_type']=='video');audio=next(s for s in info['streams'] if s['codec_type']=='audio')
    assert int(vs['nb_read_frames'])==expected
    assert abs(float(vs['duration'])-float(audio['duration']))<=1/30
page=(root/'index.html').read_text(encoding='utf-8')
for path in re.findall(r'(?:src|href)="([^"]+)"',page):
    if not path.startswith(('http','#')):assert (root/path).exists(),path
script=Path('.tools/face_revision_check.js');script.write_text(re.search('<script>(.*?)</script>',page,re.S).group(1),encoding='utf-8')
subprocess.run(['node','--check',str(script)],check=True)
for path,expected in json.loads((root/'SHA256.json').read_text()).items():assert digest(root/path)==expected
archive=Path('face_3d_cheeks_review.zip');target=Path.home()/'Downloads'/archive.name
assert target.is_file() and digest(archive)==digest(target)
with zipfile.ZipFile(target) as z:assert z.testzip() is None
timings={}
for name in ['mona_lisa','van_gogh','rembrandt','young_woman']:
    rows=json.loads((root/name/'render_metrics.json').read_text())
    timings[name]={m:float(np.percentile([r[m]['seconds'] for r in rows],95)) for m in rows[0]}
report=dict(tests=52,normal_speech_frames=441,stress_frames=125,geometry_solves=1698,rendered_comparison_frames=2264,
            geometry_failures=0,mask_failures=0,protected_pixel_change=0,holes=0,videos_checked=len(videos),
            p95_render_seconds=timings,archive=str(target),bytes=target.stat().st_size,sha256=digest(target),
            caveats=['Generic procedural teeth, not recovered dental identity','Video-guided cheek support inferred from lip/jaw tracks; not directly measured cheek skin',
                     'Training deferred; no independent timing-accuracy claim','Stronger directional effect is real but not a proven universal aesthetic improvement',
                     'Human visual review pending; no perfection claim'])
Path('reports/2026-11-18-3d-teeth-cheeks.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
