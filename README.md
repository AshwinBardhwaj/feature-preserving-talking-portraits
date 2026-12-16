# Feature-Preserving Talking Portraits

Classical, controllable portrait animation for CS180/280A. The pipeline aligns speech to phonetic timing, predicts and smooths mouth motion from video-derived tracks, and animates painted portraits with a local mesh. Current experiments include a procedural 3D tooth insert, bounded cheek motion, brushstroke-aware rigidity, and directional ARAP deformation. The project does not train or use a pretrained talking-head generator.

This repository contains source, configuration, tests, and text reports. Downloaded datasets, audio/video, model files, rendered runs, review archives, and the machine-specific implementation handoff are kept out of Git. Follow the dataset and artwork source notes in the reports and proposal source before reproducing experiments.

The gallery assets are tracked with Git LFS. Install Git LFS and use `git lfs pull` after cloning. The video-motion pilot also checks in its prepared RAVDESS motion set and the specific held-out audio/video, mesh, portrait, and fitted contextual model needed for its review render. Install FFmpeg and make `ffmpeg` available on `PATH` if `.tools/aligner/Library/bin/ffmpeg.exe` is absent.

## Reproduce

From the project directory in PowerShell (Python 3.11):

```powershell
py -3.11 -m venv .venv-animation
.\.venv-animation\Scripts\python.exe -m pip install -r requirements-animation.lock.txt
.\.venv-animation\Scripts\python.exe -m pip install -e . --no-deps
.\.venv-animation\Scripts\python.exe -m pytest -q
.\.venv-animation\Scripts\python.exe -m portraits.cli --run-id my-vermeer-test
.\.venv-animation\Scripts\python.exe -m portraits.evaluate runs/my-vermeer-test --benchmark
```

Use a new run ID each time; rendering refuses to overwrite existing runs. No display server is needed. Render settings and proposed thresholds live in `configs/prototype.json`. The evaluator writes `evaluation.json` in the selected run; rerunning evaluation replaces only that evaluation file.

The run folder includes a contact sheet, separate renders and masks, mesh/annotation overlays, source-coordinate mesh vertices, shared targets, solved vertices, solver histories, per-pose CSV metrics, hashes, dependency/hardware metadata, and a configuration snapshot. Empty CSV values mean unmeasured or undefined, not zero. Timings from static poses are not clip p95 measurements.

## Annotation workflow

`data/annotations/girl_pearl.json` contains original-image pixel coordinates, ordered lip rims, jaw points, and provisional eye/nose/pearl polygons. Edit coordinates in that JSON, increment its revision, and record the reviewer/date. Rerender under a new run ID and inspect `mesh_annotations.png` and the enlarged `lip_annotations.png`. Stored transforms use pixel-center-aware resizing. These labels were authored from the actual painting, not proposal schematics; human review is pending.

`neutral` reproduces the source's already-open mouth. `slight` and `wider` add 0.04 and 0.10 rest-mouth-width aperture to the source. `closed` retains a thin positive geometric strip (12% of the source rim separation) and uses an empty cavity mask. This is an experimental closure treatment, not exact anatomical closure. The current flat cavity can look pasted on; numerical validity does not imply visual acceptance.

## Evidence and limitations

See `reports/2026-11-15-first-implementation.md` for results and failures. Run 001 preserves the failed initial targets; run 002 uses corrected source-relative poses. Current settings are development choices, not frozen research settings. The initial motion weight has not undergone the required calibration sweep. Annotation approval, source mesh quality improvement, cavity/seam refinement, mask geometry checks, and complete M0/M1 acceptance remain outstanding.

The dependency lock records the tested Windows/Python 3.11 environment. No Git repository was present when this implementation began; run manifests record source file hashes. Source paintings and their rights/credits are documented in `proposal_revision/credits/artwork_sources.txt` and verified by `data/raw/manifest.json`. Keep the Vermeer credit: **Mauritshuis, The Hague**. No speech audio has been acquired.

## Mouth-interior comparison

User review rejected the flat-filled outputs and preferred the warp-only renders.
The follow-up comparison preserves the exact run-003 deformations and compares
warp-only, old flat fill, and a conservative textured recess. The new treatment
uses a fixed patch derived from painted mouth colors and texture, adds shading,
and blends only within the aperture added relative to the source. It preserves
the existing lip rims. It is authored appearance, not reconstructed anatomy.

```powershell
.\.venv-animation\Scripts\python.exe -m portraits.compare_interiors --run runs/m0-m1-vermeer-A-003 --output runs/interior-comparison-002
```

The first comparison is in `runs/interior-comparison-001`; the root-level ZIP
contains its review sheets, individual renders, masks, patch, provenance and
credits. Open `comparison_full.png` before the enlarged `comparison_mouths_6x.png`.
Columns are warp-only / old flat fill / new textured reveal; rows are slight / wider.
All nine tests pass. The user selected column 3 (textured reveal) as best in this
comparison. New default renders use that treatment; saved configurations without
a compositor field still select the historical flat fill. This preference does
not establish suitability for paintings with no visible interior or complete the
remaining M0/M1 checks.

## M0/M1 motion acceptance review

The next review uses `configs/m1_vermeer.json`: optional-point mesh refinement
(controls/anchors remain fixed), calibrated motion weight 1, and the selected
textured compositor. The logarithmic sweep and all rejected candidates are in
`runs/m1-calibration-001/sweep.json`. The prior prototype config is preserved.

```powershell
.\.venv-animation\Scripts\python.exe -m portraits.cli --config configs/m1_vermeer.json --run-id my-m1-static
.\.venv-animation\Scripts\python.exe -m portraits.milestone --static runs/my-m1-static --output runs/my-m1-review
```

The milestone command generates a silent 10-second, 250-frame preview, a dedicated
100-frame closed/slight benchmark within it, per-frame diagnostics, exact video
frame-count verification, static mask checks, an annotation review image, and a
review ZIP. It uses 10 warm-up renders and previous accepted mesh initialization.
The first measured frame starts from rest. All frames and solver histories remain
on disk; failed frames are logged, never silently discarded. Rendering timings
exclude diagnostic computations and I/O; separate end-to-end wall time includes
PNG files and video output. Windows peak working-set memory is recorded.

Inspect `gate_report.json` for actual status. Automated pass does not authorize
annotation approval or certify visual quality. The video uses authored timing,
contains no audio, and does not satisfy the M2 speech-alignment milestone.

## Acquired speech for M2

`data/audio/corpus/clip01.wav` and `clip01.lab` contain a 6.16-second mono 16 kHz
LibriSpeech recording and its exact supplied transcript. Utterance 6930-75918-0017
is from *Ten Years Later*, read by Nolan Fout. The published CC BY 4.0 license
replaces the original plan to record a consenting team member. Preserve
`data/audio/CREDITS.txt` and the source license with redistributed artifacts.

The corpus FLAC is preserved in `data/audio/source_librispeech`. Preparation uses
lossless PCM decoding without trimming, gain changes or resampling; sample equality
and absence of full-scale samples are checked. Source hashes, selection rationale
and QA measurements are in `data/audio/clip01_manifest.json`. The archive
`m2-speech-clip01.zip` contains the WAV, transcript, attribution and manifest.
Auditory transcript review, forced alignment and synchronization measurements
remain pending. See `src/portraits/prepare_audio.py` for the acquisition workflow.

## Speaking portrait with audio

The first speech render is `runs/m2-speaking-001/speaking_portrait.mp4`.
`speaking_diagnostic.mp4` adds an enlarged mouth and aligned word/phone labels.
Both contain the approved recording. `m2-speaking-001.zip` bundles the review
videos with raw alignment, targets, metrics and source/model credits.

MFA 3.4.3 with the matched `english_us_arpa` acoustic model and dictionary estimates
word and phone times. Our implementation maps ARPAbet phones into seven authored
pose categories, applies bounded 40 ms transitions shortened for brief phones,
and retains at least one sampled closed target for each bilabial. The geometry
uses the accepted Vermeer mesh and calibrated solver. New wide/rounded shapes
are authored extensions and require visual review. No speech model is trained.

Alignment runs in a separate Conda environment (`.tools/aligner`), installed with:

```powershell
$env:MAMBA_ROOT_PREFIX = Join-Path (Get-Location) '.tools/mamba'
$env:MFA_ROOT_DIR = Join-Path (Get-Location) '.tools/mfa'
.\.tools\micromamba\micromamba.exe create -p .tools/aligner -c conda-forge montreal-forced-aligner ffmpeg -y
.\.tools\micromamba\micromamba.exe run -p .tools/aligner python -m montreal_forced_aligner model download acoustic english_us_arpa
.\.tools\micromamba\micromamba.exe run -p .tools/aligner python -m montreal_forced_aligner model download dictionary english_us_arpa
.\tools\align_clip.ps1
```

The Windows launcher wrapper fixes MFA's double-quoted executable path for this
workspace's spaces; it changes no acoustic scoring or model data. Original failure
logs are preserved. Model versions, hashes and license links are recorded in
`data/audio/mfa_model_provenance.json`. The raw TextGrid remains untouched; the
importer explicitly normalizes MFA's `<eps>` word labels to silence, rejects
unknown phones and validates transcript correspondence and interval ordering.

To regenerate targets and animation from the existing alignment, choose unused
output directories:

```powershell
.\.venv-animation\Scripts\python.exe -m portraits.align data/audio/mfa_raw/clip01.TextGrid --output data/audio/alignment-replay
.\.venv-animation\Scripts\python.exe -m portraits.speech_render --alignment data/audio/alignment-replay --output runs/m2-speaking-replay
```

The encoder checks all 154 frames at 25 fps and audio/video duration agreement.
The portrait is padded by one black column for even H.264 width. The original
approved PCM WAV is muxed as AAC without arbitrary trimming or `-shortest`.
Renderer sync checks are not evidence of phonetic timing accuracy. Independent
human boundary marks are still needed for the 50 ms median/100 ms p95 gates;
`timing_audit.csv` deliberately leaves those reference fields blank. M2 is not
declared complete until timing and visual synchronization have been reviewed.

## Articulation refinement review

User feedback on the first speaking clip: vertical timing looked correct, but
the mouth did not form convincing speech gestures. A separate development branch
of the pose representation adds 14 provisional outer-lip controls to the existing
18 inner-lip/jaw controls, permitting lip thickness and corner-width changes.
It creates distinct closure, open, wide, rounded, and lower-lip-raised F/V targets.
The source face's asymmetry is retained; no invisible anatomy is recovered.

```powershell
.\.venv-animation\Scripts\python.exe -m portraits.articulation_review --output runs/articulation-review-replay
```

The initial outputs are in `runs/articulation-review-001`, with a root-level ZIP.
Review `mouth_shape_comparison.png` (old left, new right), the full portraits,
and `articulation_rehearsal.mp4`. The latter holds and transitions through each
new shape without speech audio. The old speech pipeline remains intact pending
visual acceptance. This is a comparison of two mouth representations, not an
isolated A/B/C/D mesh/protection experiment. F/V is a 2D upper-edge contact
approximation, and the new outer-lip landmarks still require review.

The user accepted the open, wide, rounded and F/V appearances, but requested a
more compressed/pursed B/P/M closure. `portraits.closure_review` creates the
focused follow-up in `runs/closure-review-001`. Only the closed target changes:
corners move inward, the target rim separation decreases, and lip thickness is
compressed. A separate contact-paint layer samples adjacent painted lips to hide
the residual interior streak while keeping positive mesh area. Its alpha is a
lip-contact overlay, not an open-cavity mask. The four other target arrays are
verified exactly unchanged. The closed-pose contact layer is still a review
candidate and has not been applied to the saved speech clip.

## Female-voice remake

The user approved proceeding with the revised closure and requested a female
voice. `runs/m2-female-speaking-001` uses LibriSpeech utterance
`2094-142345-0052`, reader **amycsj** (official speaker metadata label F), from
*Adam Bede* by George Eliot. Its 6.53-second recording and supplied transcript
are preserved under `data/audio/female_clip`, with source hashes and CC BY 4.0
credits. No clipping was detected; it was selected before rendering.

This render uses the 32-control articulation mesh and the reviewed distinct
mouth shapes. The closed-pose blend weight activates the compressed contact
paint, avoiding an abrupt always-on replacement of the interior. Old male-voice
outputs and review packages are preserved.

```powershell
.\.venv-animation\Scripts\python.exe -m portraits.align data/audio/female_clip/mfa_raw/clip02.TextGrid --output data/audio/female_clip/alignment-replay --audio data/audio/female_clip/corpus/clip02.wav --mesh runs/articulation-review-001/mesh.npz
.\.venv-animation\Scripts\python.exe -m portraits.speech_render --alignment data/audio/female_clip/alignment-replay --audio data/audio/female_clip/corpus/clip02.wav --mesh runs/articulation-review-001/mesh.npz --audio-credits data/audio/female_clip/CREDITS.txt --model-provenance data/audio/female_clip/model_provenance.json --output runs/m2-female-speaking-replay
```

At 25 fps the video needs 164 frames (6.56 seconds), so the final frame extends
30 ms beyond the 6.53-second source audio. This is within the one-frame duration
gate and does not shift the audio start. Human lip-sync and boundary-timing review
remain separate from stream synchronization and geometry checks.

## Smooth speech transitions

User feedback on the female remake identified disconnected, rapid phoneme
switching. `portraits.smooth_motion` keeps the same audio, MFA intervals, mesh and
authored poses but generates a continuous target trajectory. It samples pose
weights internally at 1 kHz, uses 45 ms symmetric Gaussian smoothing, and allows
generic tongue consonants to retain 75% of nearby vowel context. Explicit smooth
bilabial envelopes have 70 ms attacks, 85 ms releases and a short fully closed
hold; no single-frame snap is inserted. Offline anticipation is disclosed in
the timing configuration and does not shift the audio track.

```powershell
.\.venv-animation\Scripts\python.exe -m portraits.smooth_motion --output data/audio/female_clip/alignment-smooth-replay --fps 60
.\.venv-animation\Scripts\python.exe -m portraits.speech_render --alignment data/audio/female_clip/alignment-smooth-replay --audio data/audio/female_clip/corpus/clip02.wav --mesh runs/articulation-review-001/mesh.npz --audio-credits data/audio/female_clip/CREDITS.txt --model-provenance data/audio/female_clip/model_provenance.json --output runs/m2-female-smooth-replay
```

The new render has 392 solved frames at 60 fps. Geometry is solved and source
texture is warped for every frame; these are not duplicated playback frames or
image crossfades. Closed contact paint and cavity opacity follow pose weights
continuously. The target schedules are compared at equal 60 Hz in
`smoothing_comparison.json`; acceleration/jerk reductions are numerical motion
diagnostics, not evidence of anatomical naturalness or timing accuracy.
Raw MFA output and prior videos remain preserved. Visual review is still needed
because smoothing intentionally spreads pose influence across acoustic boundaries.

## ARAP-conditioned appearance residual pilot

`portraits.hybrid_appearance` is a small feasibility experiment for adding an
appearance stage after the existing ARAP mesh warp. It maps bounded 2-D mesh
log-area strain to a low-amplitude luminance residual, diffuses that scalar
residual spatially for four steps, and autoregressively smooths the residual
between frames. It never feeds rendered pixels back into the next frame, so
the geometry and painterly texture remain those of the existing mesh render.
This is a hand-built diffusion-style denoising operation, not a learned
diffusion model or a lighting estimator.

```powershell
.\.venv-animation\Scripts\python.exe -m portraits.hybrid_appearance --output runs/hybrid-appearance-replay
```

The first pilot processes all 392 frames of `m2-female-smooth-001`. Its
side-by-side review sheet and measurements are in
`runs/hybrid-appearance-001`; the short result is recorded in
`reports/2026-12-02-hybrid-appearance-pilot.md`. Eye, nose, and pearl annotation
polygons are protected from the appearance pass. The speech rig still drives
mouth/jaw/cheek controls only. The available painted portrait has no aligned
head/eye motion targets or reviewed head boundary, so this pilot does not add
head turns or eye animation; doing so would need reviewed controls and a
boundary-aware ARAP stress test to avoid stretching the head silhouette.

## Presentation figures and comparison artifacts

The brushstroke review under `runs/brushstroke_review/` includes stroke
direction/confidence maps, peak-frame comparisons, short clips, and metrics for
Mona Lisa, Rembrandt, Van Gogh, and Young Woman. The Vermeer vector-overlay
triptych and per-frame measurements are in `runs/feature_preserving_review/triptych/`.
Its current baseline is SadTalker; optical-flow strain is a geometric proxy
and should not be described as a diffusion-model result. The ComfyUI EchoMimic
V1 low-VRAM smoke run is in `runs/echomimic-comfyui-v1/`; its four-step face
quality is poor, so it is not a presentation-quality comparison.
