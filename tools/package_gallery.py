"""Build an offline review gallery with provenance, audio, and visible motion crops."""
import html,json,shutil,subprocess,zipfile
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw
from portraits.gallery import TITLES,ART_CLIPS,motion
from portraits.io import digest

ROOT=Path('runs/seven_portraits_review')
FFMPEG=str(Path('.tools/aligner/Library/bin/ffmpeg.exe').resolve())
SOURCES={
 'mona_lisa':('Leonardo da Vinci; Louvre reproduction; public domain','https://commons.wikimedia.org/wiki/File:Mona_Lisa.jpg'),
 'van_gogh':('Vincent van Gogh; National Gallery of Art, 1998.74.5; public domain','https://www.nga.gov/artworks/106382-self-portrait'),
 'rembrandt':('Rembrandt; National Gallery of Art; CC0','https://commons.wikimedia.org/wiki/File:Rembrandt_van_Rijn,_Self-Portrait,_1659,_NGA_79.jpg'),
 'young_woman':('Johannes Vermeer; Metropolitan Museum of Art; CC0','https://commons.wikimedia.org/wiki/File:Study_of_a_Young_Woman_MET_DP353256.jpg'),
 'jfk':('Cecil W. Stoughton; White House portrait; public domain','https://commons.wikimedia.org/wiki/File:John_F._Kennedy,_White_House_color_photo_portrait.jpg'),
 'eleanor':('Unknown photographer; Library of Congress cph.3c08091; public domain','https://commons.wikimedia.org/wiki/File:Eleanor_Roosevelt_portrait_1933.jpg'),
 'obama':('Pete Souza; official 2009 portrait; CC BY 3.0, https://creativecommons.org/licenses/by/3.0/','https://commons.wikimedia.org/wiki/File:Official_portrait_of_Barack_Obama.jpg')}
RECORDINGS={
 'jfk':('National Archives / USIA, ARC 51510; government recording, public domain','https://archive.org/details/gov.archives.arc.51510','https://nara-media.s3.amazonaws.com/presidential-libraries/kennedy/POF/JFKPOF-041-018/JFKPOF-041-018.pdf'),
 'eleanor':('FDR Presidential Library, Video 309; archive release CC0; Human Rights Day speech','https://archive.org/details/gov.fdr.309','https://www.fdrlibrary.org/documents/356632/390886/Eleanor%2BRoosevelt%2BTranscript%2Bof%2BSpeech%2Bon%2BHuman%2BRights%2B1951.pdf/7c4b27f5-0512-46f0-8119-8b57f201caa9'),
 'obama':('Original White House weekly address, April 9, 2016; government speech, WITN archive copy; broadcaster intro excluded','https://archive.org/details/witnde-Your_Weekly_Address_-_President_Barack_Obama_-_April_9_2016','https://www.govinfo.gov/content/pkg/PPP-2016-book1/pdf/PPP-2016-book1-doc-pg444.pdf')}

def main():
    ROOT.mkdir(exist_ok=False)
    cards=[];reports=[];credits=[]
    overview=Image.new('RGB',(448*4,600*2),(239,238,232))
    for index,(name,title) in enumerate(TITLES.items()):
        run=Path('runs')/('gallery-002' if name=='jfk' else 'gallery-001')/name
        report=json.loads((run/'run.json').read_text())
        assert not report['geometry_failed_frames'] and not report['mask_failed_frames'],name
        assert report['holes']==0 and report['protected_pixel_max_difference']==0
        dest=ROOT/name;dest.mkdir()
        for file in ['speaking_portrait.mp4','source.png','contact_sheet.jpg','run.json','metrics.json','transcript.txt']:
            shutil.copy2(run/file,dest/file)
        _,_,audio,_=motion(name);shutil.copy2(audio,dest/'speech.wav')
        # Static crop shared across all frames; includes both lips and chin.
        mesh=np.load(run/'mesh.npz');p=mesh['P'][mesh['control_ids']]
        width=np.linalg.norm(p[6]-p[0]);center=(p[0]+p[6])/2
        x0=max(0,int(center[0]-width*1.0));x1=min(448,int(center[0]+width*1.0))
        y0=max(0,int(p[:14,1].min()-width*.4));y1=min(560,int(p[32:,1].max()+width*.4))
        cw=(x1-x0)//2*2;ch=(y1-y0)//2*2
        subprocess.run([FFMPEG,'-v','error','-nostdin','-y','-i',str(dest/'speaking_portrait.mp4'),
            '-vf',f'crop={cw}:{ch}:{x0}:{y0},scale=640:-2','-c:v','libx264','-crf','18','-pix_fmt','yuv420p',
            '-c:a','copy','-movflags','+faststart',str(dest/'mouth_and_chin.mp4')],check=True)
        rows=json.loads((run/'metrics.json').read_text())
        peak=max(rows,key=lambda r:r['closure_gap_pixels'])['frame']
        cap=cv2.VideoCapture(str(dest/'speaking_portrait.mp4'));cap.set(cv2.CAP_PROP_POS_FRAMES,peak)
        ok,frame=cap.read();cap.release();assert ok
        preview=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB));preview.save(dest/'preview.jpg',quality=93)
        overview.paste(preview,((index%4)*448,(index//4)*600))
        compare=Image.new('RGB',(896,600),'white');compare.paste(Image.open(dest/'source.png'),(0,0));compare.paste(preview,(448,0))
        ImageDraw.Draw(compare).text((10,570),'Source | right: animated peak opening',fill='black')
        compare.save(dest/'source_vs_open.jpg',quality=93)
        method='Our trained motion predictor + licensed actor audio' if name in ART_CLIPS else 'Original voice + motion tracked from the speaker video'
        image_credit,image_url=SOURCES[name]
        extra=''
        if name in RECORDINGS:
            audio_credit,audio_url,transcript_url=RECORDINGS[name]
            shutil.copy2(Path('data/gallery/speech')/(name+'.mp4'),dest/'reference_speech.mp4')
            extra=f'<p><a href="{name}/reference_speech.mp4">Original speaker video excerpt</a></p>'
        else:
            audio_credit='Livingstone & Russo, RAVDESS (2018); CC BY-NC-SA 4.0; '+report['provenance']['speaker']
            audio_url='https://zenodo.org/records/1188976';transcript_url=audio_url
        credits.append(f'{title}\nImage: {image_credit}\n{image_url}\nAudio: {audio_credit}\n{audio_url}\nTranscript reference: {transcript_url}\nMethod: {method}\nChanges: image cropped, resized, mesh-animated, mouth interior composited; audio excerpted/encoded.\n')
        cards.append(f'''<article><h2>{html.escape(title)}</h2><p>{html.escape(method)}</p>
<video controls preload="none" poster="{name}/preview.jpg" src="{name}/speaking_portrait.mp4"></video>
<p>{html.escape(report['provenance']['transcript'])}</p>
<p><a href="{name}/mouth_and_chin.mp4">Mouth and chin close-up with audio</a> · <a href="{name}/source_vs_open.jpg">Source vs. open mouth</a> · <a href="{name}/contact_sheet.jpg">Six frames</a> · <a href="{name}/speech.wav">Audio WAV</a></p>{extra}
<details><summary>Credits and checks</summary><p>{html.escape(image_credit)} <a href="{image_url}">Image source</a></p>
<p>{html.escape(audio_credit)} <a href="{audio_url}">Recording source</a></p><p>{report['frames']} frames; geometry and masks pass; protected pixels unchanged before encoding; maximum chin movement {report['chin_max_displacement_px']:.1f}px.</p>
<p><a href="{name}/run.json">Run provenance</a></p></details></article>''')
        reports.append(report)
    overview.save(ROOT/'overview.jpg',quality=93)
    note=('Seven animated portrait demonstrations. Four paintings use our contextual ridge predictor trained from scratch on RAVDESS. '
          'Their audio is four actor recordings of two pilot sentences; these actors occur in training, so these are not held-out generalization results. '
          'Kennedy, Eleanor Roosevelt, and Obama use their original voice recordings and motion measured from the corresponding videos, not audio-only model inference. '
          'The three photographs are animated reconstructions, not original footage. No voice cloning. '
          'MediaPipe provides pretrained visual landmarks; Whisper was used for transcript assistance; MFA supplies phoneme timing. These are distinct from our own motion model. '
          'All seven pass per-frame geometry/mask checks with zero holes and unchanged protected pixels before video compression. '
          'Motion is allowed in a narrow collar around the chin; the distant surroundings remain fixed. '
          'Visual naturalness and independent audio-to-mouth timing accuracy still require review. This gallery does not complete the M2 accuracy gates. '
          'Smiling source photos retain source teeth, and the synthesized interiors are approximations. '
          'JFK uses an opening-coupled jaw descriptor because oblique low-resolution side-jaw measurements produced invalid motion. '
          'All rigs use motion weight 100, calibrated for these new portraits with the original geometry thresholds unchanged.')
    (ROOT/'index.html').write_text('''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Seven speaking portraits</title>
<style>body{font:17px/1.5 system-ui;background:#efeee8;color:#21211f;margin:32px auto;padding:0 24px;max-width:1200px}h1{font-size:36px}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:24px}article{background:white;padding:20px;border-radius:12px}video{width:100%;max-height:600px;background:#111}a{color:#215c91}details{font-size:14px}footer{margin:32px 0}</style>
<h1>Seven speaking portraits</h1><p>Play one video at a time. Each has sound. Open the close-ups to inspect lip closure and chin movement.</p><p><a href="overview.jpg">All seven previews</a> · <a href="CREDITS.txt">Sources and licenses</a></p><main>'''+''.join(cards)+'</main><footer>'+html.escape(note)+'</footer></html>',encoding='utf-8')
    (ROOT/'README.txt').write_text('Open index.html in a browser. All video/audio files are local.\n\n'+note+'\n\nReview: Do the lips close on B/P/M? Is chin movement visible without pulling distant surroundings? Does each mouth match its audio?\n',encoding='utf-8')
    (ROOT/'CREDITS.txt').write_text('\n'.join(credits)+'\nRAVDESS adaptations are supplied under CC BY-NC-SA 4.0: https://creativecommons.org/licenses/by-nc-sa/4.0/\nRAVDESS visual annotations used for training: Swanson, Livingstone & Russo (2019), https://zenodo.org/records/3255102\nImage credits/licenses are separate as listed above. Obama portrait source metadata specifies CC BY 3.0.\nEleanor archive and library transcript disagree about the year; no year is asserted for that excerpt.\n',encoding='utf-8')
    (ROOT/'validation_summary.json').write_text(json.dumps(reports,indent=2),encoding='utf-8')
    metadata=ROOT/'source_metadata';metadata.mkdir()
    for filename in ['rembrandt_source.json','young_woman_source.json','jfk_source.json','obama_source.json','eleanor_portrait_source.json','jfk_cuba_source.json','eleanor_source.json','obama_archive_source.json']:
        shutil.copy2(Path('data/gallery')/filename,metadata/filename)
    hashes={str(p.relative_to(ROOT)).replace('\\','/'):digest(p) for p in ROOT.rglob('*') if p.is_file()}
    (ROOT/'SHA256.json').write_text(json.dumps(hashes,indent=2))
    archive=Path('seven_portraits_review.zip')
    assert not archive.exists()
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in ROOT.rglob('*'):
            if p.is_file():z.write(p,str(Path(ROOT.name)/p.relative_to(ROOT)))
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    target=Path.home()/'Downloads'/archive.name
    assert not target.exists();shutil.copy2(archive,target)
    assert digest(archive)==digest(target)
    print(json.dumps(dict(archive=str(target),bytes=target.stat().st_size,sha256=digest(target),frames=sum(r['frames'] for r in reports)),indent=2))

if __name__=='__main__':main()
