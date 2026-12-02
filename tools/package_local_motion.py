"""Package the fixed-neck and motion-strength comparisons for user review."""
from pathlib import Path
import json
import shutil
import subprocess
import zipfile
import cv2
import numpy as np
from PIL import Image, ImageDraw
from portraits.io import digest, save_json


def main():
    root = Path('runs/video-motion-pilot-001')
    folders = ['review-synced', 'review-localized', 'review-localized-gain1.5']
    out = root/'local-motion-review'
    out.mkdir(exist_ok=False)
    statuses = [json.loads((root/f/'review_status.json').read_text()) for f in folders]
    assert all(s['geometry_failed_frames'] == 0 and s['holes'] == 0 for s in statuses)
    assert all(s['protected_pixel_max_difference'] == 0 for s in statuses[1:])
    caps = [cv2.VideoCapture(str(root/f/'video_training_comparison.mp4')) for f in folders]
    labels = ['Previous: face/neck can move', 'Fixed surroundings: normal strength', 'Fixed surroundings: 1.5x lip motion']
    writer = cv2.VideoWriter(str(out/'silent.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 30, (1302,568))
    snapshots = []
    for i in range(110):
        panel = Image.new('RGB', (1302,568), (245,245,242))
        for j, cap in enumerate(caps):
            ok, frame = cap.read()
            assert ok
            im = Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)).crop((868,0,1302,568))
            panel.paste(im,(j*434,0))
        draw = ImageDraw.Draw(panel)
        draw.rectangle((0,0,1302,33),fill=(245,245,242))
        for j,label in enumerate(labels): draw.text((j*434+10,12),label,fill='black')
        writer.write(cv2.cvtColor(np.asarray(panel),cv2.COLOR_RGB2BGR))
        if i in (24,36,48,60,72,84): snapshots.append(panel.copy())
    writer.release()
    for cap in caps: cap.release()
    sheet = Image.new('RGB',(1200,334*len(snapshots)),(245,245,242))
    for i,panel in enumerate(snapshots):
        for j,label in enumerate(labels):
            crop = panel.crop((j*434+130,275,j*434+205,331)).resize((400,300))
            sheet.paste(crop,(j*400,i*334+34))
            ImageDraw.Draw(sheet).text((j*400+8,i*334+10),label,fill='black')
    sheet.save(out/'mouth_strength_comparison.jpg',quality=95)
    ffmpeg = str(Path('.tools/aligner/Library/bin/ffmpeg.exe').resolve())
    subprocess.run([ffmpeg,'-v','error','-nostdin','-y','-i',str(out/'silent.mp4'),
        '-i',str(root/folders[2]/'video_training_comparison.mp4'),'-map','0:v:0','-map','1:a:0',
        '-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-c:a','copy','-movflags','+faststart',
        str(out/'before_after_strength.mp4')],check=True)
    shutil.copy2(root/folders[2]/'video_training_comparison.mp4',out/'source_vs_stronger_portrait.mp4')
    save_json(out/'verification.json',dict(variants=statuses,tests_passed=28,
        protected_pixels='exactly unchanged before video encoding',
        changes='Fixed exterior triangle collar and jaw anchors; 1.5x predicted displacement, not retraining',
        code_hashes={str(p):digest(p) for p in [Path('src/portraits/local_motion.py'),Path('tools/render_video_pilot.py')]}))
    (out/'START_HERE.txt').write_text('Play before_after_strength.mp4 with sound.\nLEFT: previous result. CENTER: fixed face/neck, original lip strength. RIGHT: fixed face/neck, 1.5x predicted lip displacement.\n\nsource_vs_stronger_portrait.mp4 compares the real speaker, localized tracked transfer, and stronger learned motion. mouth_strength_comparison.jpg provides enlarged mouth crops.\n\nThe new solver holds a stationary triangle collar around the mouth and fixes the jaw controls. Pixels outside the mouth support are exactly unchanged before video encoding, in all frames of both new variants. Both pass all 220 portrait-frame geometry checks and have no holes. All 28 software tests pass.\n\nThe 1.5x setting is an explicit artistic exaggeration; it does not improve or retrain the predictor. The model remains a two-sentence pilot and perceptual review is still required. This version intentionally removes jaw/chin motion to keep the surrounding painting still.\n\nRAVDESS source/derived content: CC BY-NC-SA 4.0; see experiment_report.txt and artwork_credits.txt.\n',encoding='utf-8')
    archive = Path('local_motion_review.zip')
    assert not archive.exists()
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in out.iterdir():
            if p.name!='silent.mp4': z.write(p,p.name)
        z.write('reports/2026-11-16-video-motion-pilot.txt','experiment_report.txt')
        z.write('proposal_revision/credits/artwork_sources.txt','artwork_credits.txt')
    with zipfile.ZipFile(archive) as z: assert z.testzip() is None
    destination = Path('C:/Users/Joshua Zhou/Downloads/local_motion_review.zip')
    assert not destination.exists()
    shutil.copy2(archive,destination)
    assert digest(archive)==digest(destination)
    print(destination, destination.stat().st_size,'bytes; verified')


if __name__=='__main__': main()
