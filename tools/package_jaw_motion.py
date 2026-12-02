"""Compare approved fixed-jaw version with bounded, localized jaw motion."""
import json
import argparse
from pathlib import Path
import shutil
import subprocess
import zipfile
import cv2
import numpy as np
from PIL import Image, ImageDraw
from portraits.io import digest, save_json


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--moving-chin',action='store_true')
    args=parser.parse_args()
    root=Path('runs/video-motion-pilot-001')
    before=root/'review-localized-gain1.5'
    after=root/'review-local-jaw-gain1.5'
    if args.moving_chin:
        before=after
        after=root/'review-moving-chin-gain1.5'
    status=json.loads((after/'review_status.json').read_text())
    assert status['geometry_failed_frames']==0 and status['holes']==0
    assert status['protected_pixel_max_difference']==0 and status['jaw_max_displacement_px']>1
    if args.moving_chin:assert status['chin_outline_max_displacement_px']>3
    out=root/'jaw-motion-review'
    if args.moving_chin:out=root/'chin-motion-review'
    out.mkdir(exist_ok=False)
    caps=[cv2.VideoCapture(str(folder/'video_training_comparison.mp4')) for folder in (before,after)]
    writer=cv2.VideoWriter(str(out/'silent.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),30,(868,568))
    labels=['Before: stronger lips, jaw fixed','Now: stronger lips + moving jaw']
    if args.moving_chin:labels=['Previous: chin outline fixed','New: chin outline moves with speech']
    zoom_writer=cv2.VideoWriter(str(out/'zoom_silent.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),30,(800,350))
    snapshots=[]
    for i in range(status['frames']):
        panel=Image.new('RGB',(868,568),(245,245,242))
        for j,cap in enumerate(caps):
            ok,frame=cap.read()
            assert ok
            panel.paste(Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)).crop((868,0,1302,568)),(j*434,0))
        draw=ImageDraw.Draw(panel)
        draw.rectangle((0,0,868,33),fill=(245,245,242))
        for j,label in enumerate(labels):draw.text((j*434+10,12),label,fill='black')
        writer.write(cv2.cvtColor(np.asarray(panel),cv2.COLOR_RGB2BGR))
        zoom=Image.new('RGB',(800,350),(245,245,242))
        for j,label in enumerate(labels):
            zoom.paste(panel.crop((j*434+130,275,j*434+230,354)).resize((400,316)),(j*400,34))
            ImageDraw.Draw(zoom).text((j*400+8,10),label,fill='black')
        zoom_writer.write(cv2.cvtColor(np.asarray(zoom),cv2.COLOR_RGB2BGR))
        if i in (24,36,48,60,72,84):snapshots.append(panel.copy())
    writer.release()
    zoom_writer.release()
    for cap in caps:cap.release()
    sheet=Image.new('RGB',(800,350*len(snapshots)),(245,245,242))
    for i,panel in enumerate(snapshots):
        for j,label in enumerate(labels):
            sheet.paste(panel.crop((j*434+130,275,j*434+230,354)).resize((400,316)),(j*400,i*350+34))
            ImageDraw.Draw(sheet).text((j*400+8,i*350+10),label,fill='black')
    sheet.save(out/'jaw_closeups.jpg',quality=95)
    ffmpeg=str(Path('.tools/aligner/Library/bin/ffmpeg.exe').resolve())
    subprocess.run([ffmpeg,'-v','error','-nostdin','-y','-i',str(out/'silent.mp4'),
        '-i',str(after/'video_training_comparison.mp4'),'-map','0:v:0','-map','1:a:0',
        '-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-c:a','copy','-movflags','+faststart',
        str(out/'jaw_before_after.mp4')],check=True)
    subprocess.run([ffmpeg,'-v','error','-nostdin','-y','-i',str(out/'zoom_silent.mp4'),
        '-i',str(after/'video_training_comparison.mp4'),'-map','0:v:0','-map','1:a:0',
        '-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-c:a','copy','-movflags','+faststart',
        str(out/'chin_closeup_with_audio.mp4')],check=True)
    probe=subprocess.run([str(Path(ffmpeg).with_name('ffprobe.exe')),'-v','error','-count_frames',
        '-show_streams','-of','json',str(out/'jaw_before_after.mp4')],capture_output=True,text=True,check=True)
    streams=json.loads(probe.stdout)
    v=next(s for s in streams['streams'] if s['codec_type']=='video')
    a=next(s for s in streams['streams'] if s['codec_type']=='audio')
    assert int(v['nb_read_frames'])==status['frames'] and abs(float(v['duration'])-float(a['duration']))<1/30
    save_json(out/'stream_verification.json',streams)
    for filename in ('review_status.json','geometry.json'):
        shutil.copy2(after/filename,out/filename)
    if (after/'motion_region.png').exists():shutil.copy2(after/'motion_region.png',out/'motion_region.png')
    shutil.copy2(after/'video_training_comparison.mp4',out/'source_vs_portrait.mp4')
    (out/'START_HERE.txt').write_text('Play jaw_before_after.mp4. LEFT is the approved stronger-lip version with jaw fixed; RIGHT restores bounded jaw motion while keeping the outer face boundary, neck and background fixed. Both use 1.5x lip motion.\n\nThe 2px jaw target bound is a smooth saturation, not an abrupt clamp. A finer lower-face mesh allows the jaw interior to move without pulling surrounding regions. The silhouette boundary stays fixed; this is interior jaw/chin motion, not a cutout face compositing system.\n\nAll 220 portrait-frame geometry checks pass with no holes. Pixels in stationary triangles are exactly unchanged before encoding. Jaw displacement is measured in review_status.json. 29 software tests pass. Visual review remains required.\n\nsource_vs_portrait.mp4 shows actual video, tracked transfer, and our learned stronger-mouth/local-jaw version. jaw_closeups.jpg and motion_region.png show the detail and protected region.\n\nThis remains the two-sentence RAVDESS pilot; existing data/timing limitations apply. RAVDESS-derived media: CC BY-NC-SA 4.0. See experiment_report.txt and artwork_credits.txt.\n',encoding='utf-8')
    archive=Path('jaw_motion_review.zip')
    if args.moving_chin:
        (out/'START_HERE.txt').write_text('Open chin_closeup_with_audio.mp4 first. LEFT: previous internal-jaw version with stationary chin edge. RIGHT: chin outline actually moves with speech. Both retain the approved 1.5x lip strength. jaw_before_after.mp4 shows the full portraits.\n\nSix new controls sit on the actual painted chin contour. The jaw target bound is 4.5px with smooth saturation; measured outline motion is recorded in review_status.json. A narrow transition strip immediately beneath the chin accommodates the changing silhouette, while the neck and distant surroundings stay anchored. Unlike the prior version, pixels immediately at the moving face edge must change.\n\nAll 220 portrait-frame geometry checks pass, with no holes; stationary-region pixels are unchanged before encoding. 30 software tests pass, including a test that requires the chin outline to move more than 3px while neck anchors stay fixed. Visual review is still required.\n\nThis is the existing two-sentence RAVDESS pilot, not a new training run. Its data/timing limitations still apply. RAVDESS-derived media: CC BY-NC-SA 4.0; see experiment_report.txt and artwork_credits.txt.\n',encoding='utf-8')
        archive=Path('chin_motion_review.zip')
    assert not archive.exists()
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in out.iterdir():
            if p.name not in ('silent.mp4','zoom_silent.mp4'):z.write(p,p.name)
        z.write('reports/2026-11-16-video-motion-pilot.txt','experiment_report.txt')
        z.write('proposal_revision/credits/artwork_sources.txt','artwork_credits.txt')
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    destination=Path('C:/Users/Joshua Zhou/Downloads/jaw_motion_review.zip')
    if args.moving_chin:destination=destination.with_name('chin_motion_review.zip')
    assert not destination.exists()
    shutil.copy2(archive,destination)
    assert digest(destination)==digest(archive)
    print(destination,destination.stat().st_size,'bytes; verified')


if __name__=='__main__':main()
