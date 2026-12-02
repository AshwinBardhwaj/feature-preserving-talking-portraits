"""Package matched-time old/new motion playback and encoding diagnostics."""
from pathlib import Path
import json
import subprocess
import zipfile
import numpy as np
import soundfile as sf
from scipy.signal import correlate,correlation_lags
from PIL import Image,ImageDraw

root=Path(__file__).resolve().parents[1]
out=root/'runs/m2-female-smooth-001'
prior=root/'runs/m2-female-speaking-001'
ffmpeg=str(root/'.tools/aligner/Library/bin/ffmpeg.exe')
ffprobe=str(root/'.tools/aligner/Library/bin/ffprobe.exe')
report=json.loads((out/'run.json').read_text())
header=Image.new('RGB',(868,32),'white')
draw=ImageDraw.Draw(header)
draw.text((8,10),'Previous: 25 fps, short phoneme transitions',fill='black')
draw.text((442,10),'Revised: 60 fps, overlapping gestures',fill='black')
header.save(out/'comparison_header.png')
command=[ffmpeg,'-v','error','-nostdin','-y','-i',str(prior/'speaking_portrait.mp4'),
         '-i',str(out/'speaking_portrait.mp4'),'-loop','1','-i',str(out/'comparison_header.png'),
         '-filter_complex','[0:v]fps=60,setpts=PTS-STARTPTS[l];[1:v]setpts=PTS-STARTPTS[r];[l][r]hstack=inputs=2:shortest=1,pad=868:544:0:32:white[v];[v][2:v]overlay=0:0:shortest=1[out]',
         '-map','[out]','-map','1:a:0','-frames:v',str(report['frames']),'-c:v','libx264','-crf','18',
         '-pix_fmt','yuv420p','-c:a','copy','-movflags','+faststart',str(out/'before_after.mp4')]
subprocess.run(command,check=True)
streams=json.loads(subprocess.run([ffprobe,'-v','error','-count_frames','-show_streams','-of','json',str(out/'before_after.mp4')],capture_output=True,text=True,check=True).stdout)['streams']
video=next(s for s in streams if s['codec_type']=='video');audio_stream=next(s for s in streams if s['codec_type']=='audio')
assert int(video['nb_read_frames'])==392
assert abs(float(video['duration'])-float(audio_stream['duration']))<1/60
raw=subprocess.run([ffmpeg,'-v','error','-i',str(out/'speaking_portrait.mp4'),'-vn','-f','f32le','-ac','1','-ar','16000','pipe:1'],capture_output=True,check=True).stdout
decoded=np.frombuffer(raw,dtype='<f4');original,sr=sf.read(root/'data/audio/female_clip/corpus/clip02.wav')
lag=int(correlation_lags(len(decoded),len(original))[np.argmax(correlate(decoded,original,method='fft'))])
assert abs(lag)<160 and np.max(abs(decoded))>.01
checks=dict(decoded_audio_peak_correlation_lag_samples=lag,lag_ms=1000*lag/sr,
    comparison_frames=int(video['nb_read_frames']),video_duration=float(video['duration']),audio_duration=float(audio_stream['duration']),
    note='Prior 25 fps frames are repeated to 60 fps only for side-by-side playback; new video has 392 independently solved frames. Audio is not slowed.')
(out/'comparison_verification.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
stats=root/'data/audio/female_clip/alignment-smooth-001/smoothing_comparison.json'
(out/'smoothing_comparison.json').write_bytes(stats.read_bytes())
(out/'transcript.txt').write_bytes((root/'data/audio/female_clip/corpus/clip02.lab').read_bytes())
(out/'START_HERE.txt').write_text('''SMOOTH SPEECH REVIEW

1. speaking_portrait.mp4: revised 60 fps portrait with the same female recording.
2. before_after.mp4: previous LEFT, revised RIGHT, one shared audio track.
3. speaking_diagnostic.mp4: revised animation with enlarged mouth and phone labels.

The revised clip has 392 independently solved/rendered frames instead of 164.
The soundtrack is unchanged in speed. Motion now uses overlapping contextual
gestures instead of resetting the mouth on every consonant. All five bilabial
closures remain represented; contact paint follows the same smooth closed weight.

Review whether the revised motion feels connected while closures still match
the sound. Smoothing adds anticipation/release around the aligned phone times;
independent phonetic accuracy is not yet measured. Do not interpret numerical
jerk reduction as a completed visual or synchronization gate.

In before_after.mp4 only the old video repeats frames to match 60 fps playback.
The new video solves a distinct target at every new frame. No optical flow or
crossfading of rendered face images is used. See run.json for all frame checks,
smoothing_comparison.json for same-rate target diagnostics, and source credits.
''',encoding='utf-8')
summary=json.loads(stats.read_text())
text=f'''SMOOTH FEMALE SPEECH — November 16, 2026

Replaced short independent phoneme transitions with continuous contextual pose
weights and smooth closure envelopes. Source recording, aligner intervals, mesh,
pose library and motion penalty are retained. Audio is not slowed.

392 frames at 60 fps; {report['accepted_frames']} accepted frames;
failed frame IDs: {report['failed_frames']}. Render p95 {report['render_p95_seconds']:.3f}s.
At matched 60 Hz target sampling, acceleration RMS decreased by
{100*summary['acceleration_rms_reduction_fraction']:.1f}% and jerk RMS by
{100*summary['jerk_rms_reduction_fraction']:.1f}%. All five bilabial holds survive.
These are motion diagnostics, not perceptual quality or alignment accuracy.

19 tests pass. Stream frame count/durations pass; decoded audio offset {lag} samples.
Visual connectedness and lip-sync review remain pending. Original outputs and
raw MFA boundaries are preserved. See README for reproduction commands.
'''
(out/'IMPLEMENTATION_RESULTS.txt').write_text(text,encoding='utf-8')
(root/'reports/2026-11-16-smooth-speech.txt').write_text(text,encoding='utf-8')
archive=root/'m2-female-smooth-001.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for path in sorted(out.iterdir()):
        if path.is_file() and path.name not in {'portrait_silent.mp4','diagnostic_silent.mp4','comparison_header.png'}:z.write(path,path.name)
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
print(json.dumps(dict(archive=str(archive),bytes=archive.stat().st_size,checks=checks),indent=2))
