# Project handoff: brushstroke-aware talking portraits

Updated 2026-12-07. Active branch: `mesh-diffusion-prototype`.

## Project goal

Animate painted portraits from speech while keeping the original image's
identity, painted texture, and brushstroke structure. The work has moved from a
basic ARAP portrait rig toward an image-derived directional ARAP method: the
painting supplies local stroke directions and confidence, and those directions
change the ARAP deformation energy. The intended presentation claim is that
brushstroke-aware deformation can reduce directional texture distortion at a
matched motion level.

The strongest story is the brushstroke-aware ARAP method and its controlled
ablations. Appearance residuals, long audio, head motion, and neural animator
comparisons are supporting explorations; they are not yet evidence of a
complete diffusion-versus-mesh result.

## Current project state

- Code and selected figures are on `mesh-diffusion-prototype`. Commit `a0845fc`
  introduced the curated assets; this handoff is a follow-up on the same branch.
- The feature branch tracks `origin/mesh-diffusion-prototype`.
- Main implementation: `src/portraits/brushstroke.py` and
  `src/portraits/arap.py`; speech/head sequence rendering is in
  `src/portraits/speech_head_render.py` and
  `src/portraits/head_motion_sequence.py`.
- Many exploratory run folders remain local and ignored. Selected figures,
  metric summaries, reports, and representative videos are tracked; raw model
  weights, environments, most intermediate meshes, and WAV inputs are not.
- The local ComfyUI/EchoMimic setup is under `.tools/` and is not part of the
  project source or repository.

## Technical method

`structure_field` band-passes the RGB painting, computes image gradients, and
integrates their outer products into a structure tensor. Its low-eigenvalue
eigenvector estimates the local stroke tangent. Coherence and gradient strength
jointly gate confidence, so smooth illumination alone does not receive a strong
directional constraint. Four barycentric samples per triangle estimate the
local tensor in rest-image coordinates.

For directional ARAP, each triangle receives a positive-definite metric
`M = (1-r)I + 2r ddᵀ`, where `d` is the estimated stroke tangent and `r` is
confidence-scaled anisotropy. The metric has equal trace across triangles, so
directionality is isolated from scalar stiffness budget. The eigenvalue of `M`
along the stroke tangent is `1+r` and across it is `1-r`, so the energy
*stiffens* the stroke axis: stretching or compressing a stroke along its length
is penalized more, and deformation is accommodated more readily across strokes
(see `runs/brushstroke_review/METHODS.txt` and
`test_directional_energy_is_rigid_invariant_and_penalizes_stroke_stretch`). The
penalty is quadratic and symmetric; it is not a one-sided compression law. The
field is fixed in the painting's rest coordinates across frames. This is a hand-designed geometric method, not a learned deformation
network and not a diffusion model.

The solver retains positive-area checks, determinant line search, exact
anchors, and convergence gates. The brushstroke evaluation uses strain and
tracking diagnostics. These are geometric proxies; they are not ground-truth
brushstroke correspondence or human-rated appearance.

## Milestones and outcomes

### 1. Static mesh and ARAP foundation — 2026-11-15 onward

Built asset checks, portrait transforms, provisional landmarks, mesh/connectivity
validation, weighted triangle ARAP, inverse barycentric rendering, compositing,
and numerical geometry checks. Initial Vermeer mesh: 510 vertices and 940
triangles on a 433 × 512 working canvas. The first static numerical gates passed
for the accepted poses, but the mouth interior and appearance gate did not; the
early flat cavity looked pasted on. Failed initial closed-mouth solves and
interior variants were preserved rather than silently replaced.

See `reports/2026-11-15-first-implementation.md` and
`reports/2026-11-15-interior-comparison.md`.

### 2. Mouth articulation, teeth, and audio-driven speech — 2026-11-15 to 11-16

Expanded the mouth rig, added distinct closure/open/wide/rounded/F-V targets,
procedural teeth and a painted contact treatment for closure. User feedback
selected a more compressed B/P/M closure. A female-voice Vermeer clip was then
made with MFA phone alignment mapped to authored visemes. The timing and anatomy
remain approximations; the closed target retains a small positive gap to avoid
mesh collapse.

See `reports/2026-11-16-articulation-refinement.txt`,
`reports/2026-11-16-smooth-speech.txt`, and
`reports/2026-11-16-female-speaking-portrait.txt`. Review packages are under
`runs/articulation-review-001`, `runs/closure-review-001`, and
`runs/m2-female-speaking-001`.

Procedural teeth V2 added separate upper/lower crowns and jaw-coupled lower
teeth; it passed the saved geometry/mask checks but is generic 2.5-D dental
geometry, not recovered dental anatomy. A later 3-D cheek-support experiment
added lower-cheek controls inferred from lip/jaw tracks. Its 1,698 solves and
2,264 rendered comparison frames had zero geometry or mask failures, but the
cheek signal is inferred rather than directly measured skin motion. These
experiments support rig development; they do not establish anatomical
naturalness. See `reports/2026-11-16-procedural-teeth-v2.txt` and
`reports/2026-11-18-3d-teeth-cheeks.json`.

### 3. Learned motion and long-duration speech pilots — 2026-11-16 to 12-02

Implemented data preparation and phoneme/context regression plans. A pilot used
72 training, 8 validation, and 16 test clips, but only two sentences; held-out
actors said the same text as training speakers, and several phonemes had no
training examples. Its reductions versus a phone-only model are comparisons to
tracker estimates, not independent ground truth. No broad speech-motion
generalization claim is supported. Dataset access/licensing also blocked a
broader VOCASET/NVIDIA training run.

Speech pose weights were later smoothed over time to reduce abrupt phoneme
switching. A 50.27-second Robert Browning cylinder demo used denoised audio,
transcript-to-MFA phone alignment, smoothed viseme weights, and graded B/P/M
closure. Maximum target displacement change fell 67.1%; 95th-percentile target
acceleration fell 88.4%. These are smoothness diagnostics, not proof of
lip-sync accuracy; transcript/alignment and moustache-region appearance need
review.

See `reports/2026-11-16-learned-motion-plan.txt`,
`reports/2026-11-16-video-motion-pilot.txt`, and
`reports/2026-12-02-browning-long-duration-demo.txt`. The Browning outputs are
under `runs/browning_1889/speaking-010/`.

A seven-portrait gallery also established that the pipeline can batch-render
painted and photographic examples with geometry/mask gates. Across 1,191
frames, those gates passed, but four painted examples used in-training RAVDESS
actors and three photographic examples used video-guided motion. It is a
visual feasibility gallery, not held-out audio-only generalization evidence.
See `reports/2026-11-16-seven-portrait-gallery.txt` and
`runs/seven_portraits_review/`.

### 4. Brushstroke-aware ARAP ablation — 2026-11-18

Added automatic isotropic and directional stiffness variants plus an authored
mask comparison. Every arm used the same targets, anchors, speech/audio,
compositing, and area-weighted rigidity budget. Across four portraits, automatic
isotropic weighting reduced mean along-stroke RMS strain versus uniform ARAP by
1.56–11.20%. Directional ARAP reduced it by 4.10–7.67% in Van Gogh, Rembrandt,
and Young Woman, and by 7.36% in Mona Lisa. (The percentages are reductions;
the detailed per-arm values are in `runs/brushstroke_review/metrics.csv`.)
Directional ARAP improved tracking relative to automatic isotropic weighting
on all four in that run. The user-authored mask variant failed convergence on
three Van Gogh frames; those frames remain flagged and included in the saved
results. No folds were reported in accepted automatic variants.

**Directional versus automatic isotropic (same scalar budget).** The fair test
of the direction term is directional against automatic isotropic, not against
uniform. On along-stroke strain, directional beats automatic only on Van Gogh
(−4.10% vs −1.56%) and Rembrandt (−6.00% vs −2.35%). Automatic is better on
Mona Lisa (−11.20% vs −7.36%) and Young Woman (−9.53% vs −7.67%). Across-stroke
strain is higher for directional than automatic on all four (Van Gogh 0.114 vs
0.110, Rembrandt 0.051 vs 0.048, Mona Lisa 0.111 vs 0.107, Young Woman 0.180 vs
0.167). That is the expected cost of stiffening one axis. Directional tracks the
targets better than automatic on all four. Most of the gain over uniform ARAP
may come from confidence weighting rather than direction. Do not present
"directional beats uniform" as evidence that direction causes the gain. The
Phase 1 shear/angle re-scoring below tests this further.

These results support a technically meaningful, non-universal geometric
effect. They do not establish perceptual quality. The automatic and manual
masks are not a human study, and detected image edges can include facial
contours as well as brushstrokes.

See `reports/2026-11-18-brushstroke-ablation.txt` and
`runs/brushstroke_review/METHODS.txt`. Curated images, direction/confidence
maps, metric summaries, and short clips for Mona Lisa, Rembrandt, Van Gogh, and
Young Woman are under `runs/brushstroke_review/`.

### 5. Speech, cheek support, and directional-vector triptychs — 2026-12-02

The Vermeer mesh speech clip was compared with SadTalker using a matched source
crop and audio, with brushstroke-direction vectors overlaid. In the blue turban,
mean along-stroke RMS from optical flow was 0.03761 for the mesh and 0.05230 for
SadTalker (39.1% higher for SadTalker); whole-head values were 0.05925 and
0.06709 (13.2% higher). The metric uses dense optical flow from synthesized
frames, so shading and synthesis changes can affect it. Treat this as a
preliminary geometric proxy, not definitive texture-fidelity evidence.

The triptych's mesh motion is a smooth reversing head roll of about ±2.52°.
SadTalker is a learned portrait animator, not a diffusion model. This result
must not be described as evidence that a diffusion model shears brushstrokes.

See `reports/2026-12-02-brushstroke-triptych.txt`,
`runs/feature_preserving_review/triptych/`, and
`runs/sadtalker-comparison-001/`.

### 6. Eye and head motion; ARAP boundary checks — 2026-12-02

Added small, smooth head rotation with eyes attached to the head, plus separate
gaze and blink controls. Lighting was dropped after the in-plane motion failed
to produce real surface-normal changes and a visible oval shading boundary.
The final 6.53-second sequence has 164 frames at 25 fps, head roll about
−2.519° to +2.519°, no foldovers, minimum eye-triangle determinant 0.917, and
minimum mesh determinant 0.166. Maximum head-collar strain was 0.307; the run
status is `REVIEW_REQUIRED`, so the boundary still needs visual review. Gaze
motion is deliberately reduced (maximum 0.45 px in the saved metrics) to limit
eye stretching; blink is separately controlled.

See `runs/m2-female-head-004/summary.json`, `metrics.csv`, and
`vermeer_speech_head.mp4`, plus the exploratory sequences under
`runs/head-motion-sequence-*` and `runs/head-motion-pilot-*`.

### 7. Appearance-residual pilot — 2026-12-02

Added a small post-warp scalar residual driven by bounded ARAP log-area strain,
spatially diffused, then autoregressively smoothed. It does not re-synthesize
pixels or estimate physical lighting. All 392 frames processed; protected
feature regions changed by 0 pixels; mean absolute change was 0.040 on an
8-bit channel scale; average changed-pixel fraction was 1.73%. The effect is
subtle and does not yet demonstrate improved realism. It is a hand-built
diffusion-style operation, not a trained diffusion model.

See `reports/2026-12-02-hybrid-appearance-pilot.md` and
`runs/hybrid-appearance-001/comparison_contact_sheet.png`. Keep this as an
appendix unless a future version creates a clear, controlled visual gain.

### 8. EchoMimic V1 ComfyUI low-VRAM smoke run — 2026-12-07

On the Windows RTX 2060 6 GB machine, ComfyUI EchoMimic V1 completed a
512 × 512, 25 fps, 163-frame run on the 6.52-second Vermeer audio with
sequential CPU offload. The tested four-step preview took about 5 minutes
28 seconds and visibly destroyed facial detail; it confirms execution and
offload only. A 20-step run was stopped after the first step took about
82 seconds. The four-step output must not be used as a quality comparator.

See `reports/2026-12-07-echomimic-v1-comfyui-pilot.md` and
`runs/echomimic-comfyui-v1/echomimic_v1_vermeer_quick4.mp4`. Checkpoints were
not added to Git. The local environment and compatibility changes under
`.tools/` were not added either.

### 9. Phase 0–1: corrections, stroke shear metrics, three-model figure — 2026-12-07

Added `src/portraits/stroke_metrics.py` (stroke stretch, cross-axis shear,
stroke angle change with the region's best-fit rigid rotation removed) and
synthetic tests. Re-solving the four-painting ablation reproduces the saved
strain values exactly. On the new 95th-percentile measures, directional ARAP
has lower stroke stretch than both uniform and automatic isotropic weighting on
all four paintings (−3.4% to −6.8% versus uniform), and lower shear and angle
change than uniform on all four. Automatic isotropic weighting has lower shear
than directional on all four. Margins are small, n = 4, and the scoring field
is the one the directional arm optimizes; the random-direction control is
still required.

A flow-versus-exact check found that optical flow overstates the mesh's turban
distortion by roughly 50× (stretch p95 0.077 from flow, 0.0014 from mesh
vertices). Flow-based cross-model numbers carry that noise floor.

The three-model figure (source, mesh, SadTalker, EchoMimic V1) is under
`runs/feature_preserving_review/triptych_three_model/`. Its EchoMimic panel is
the four-step smoke test and is labeled as not quality-valid in the figure.

See `reports/2026-12-07-phase1-stroke-metrics.md`,
`runs/brushstroke_review/phase1/`, and the triptych folder's `README.txt`.

### 10. Stroke-unit arm, methods figure, restyled figures — 2026-12-07

A `stroke_units` stiffness mode (watershed stroke units, stiff interiors, soft
seams, directional metric kept) was run as a fourth ablation arm on the four
gallery paintings. Distortion inside stroke units falls 13–34% (stretch) and
10–30% (shear) versus uniform, but strain moves into the seams and whole-paint
shear is worse than uniform on all four paintings; Young Woman fails the
geometry gates on 3 of 107 frames. It is a redistribution, not a net gain. See
`reports/2026-12-07-stroke-units.md`.

Figures now follow the figures4papers style
(github.com/ChenLiu-1996/figures4papers): `tools/plot_methods_figure.py`
(`runs/figures/methods_overview`), `tools/plot_stroke_units.py`
(`runs/stroke-units-001/figures/`), `tools/plot_phase1_ablation.py`, and
`tools/plot_three_model_comparison.py`.

The 63-second head/gaze/blink render (`runs/m2-female-long-head-001`, 1904
frames at 30 fps, head period 6.52 s, blink period 2.8 s) has 0 foldovers and a
minimum determinant of 0.166. From exact mesh correspondences the turban
stroke-stretch p95 averages 0.13% and shows no trend across 10-second windows
(`drift_report.json`, `drift_over_time.png`, `tools/plot_long_run_drift.py`).

EchoMimic V1 was re-rendered on Modal at the repository defaults (30 steps,
`runs/echomimic-modal-v1`, `tools/modal/echomimic_app.py`) and the three-model
figure rebuilt; read the caveats in
`runs/feature_preserving_review/triptych_three_model/README.txt`.

## Presentation figure plan

### Core slide sequence

1. **Method and painting.** Show a painting crop, its structure-tensor stroke
   field/confidence, and the per-triangle directional stiffness ellipses. Add a
   small ARAP diagram showing increased resistance along the stroke tangent
   (strokes keep their length) and reduced resistance across it.
2. **Controlled visual ablation.** Use the same source, mesh, audio, pose
   trajectory, and motion amplitude for uniform ARAP, confidence-weighted
   isotropic ARAP, and full directional ARAP. Show full frame plus two enlarged
   high-confidence stroke regions. Advect the same sampled stroke vectors in
   each panel.
3. **Directional distortion plot.** The existing `||Jt|| - 1` metric is
   along-stroke stretch, not shear. Add actual cross-axis shear
   `|nᵀ J t|`, stroke-angle change, and tangential stretch as separate measures.
   Remove the intended rigid head transform before scoring so head rotation
   itself is not counted as texture distortion. Report median and 95th
   percentile by ROI and painting.
4. **Motion-strength tradeoff.** Sweep matched head poses (for example ±2°,
   ±4°, ±6°) and plot directional distortion against pose amplitude, with
   foldovers, min determinant, control error, and boundary strain alongside.
   This shows whether preservation holds as motion grows.
5. **Generalization and time.** Summarize several paintings as per-painting
   points/distributions, not millions of pixels treated as independent samples.
   Add a short sequence strip and a time curve of the distortion measure to
   reveal popping or drift.

### Experimental targets

- Use at least four visually distinct paintings with reviewed ROIs and report
  results for each; keep Van Gogh or another high-directionality painting as a
  visually clear example, and retain Vermeer for continuity with the talking
  portrait demo.
- Hold geometry, motion, anchors, audio, resolution, and rigidity budget fixed
  across ARAP arms. Freeze parameters before evaluating the final comparison.
- Capture exact mesh correspondences for our renderer. For generated baselines,
  use a documented dense correspondence/flow method and report its confidence;
  do not imply the two correspondence sources have equal certainty.
- Use a matched visible motion range and crop. Report geometry/foldover gates
  and boundary strain in addition to stroke metrics.
- If adding a learned-video baseline, label the model accurately. SadTalker is
  not diffusion. Use Hallo2 or EchoMimic only after producing a quality-valid
  run with sufficient inference steps and a comparable crop/audio/motion setup.
- Separate quantitative geometric claims from aesthetic claims. A claim that
  brushwork “looks better” needs blind paired human review or carefully
  qualified expert review; proxy metrics alone do not establish it.

### Recommended next work

1. Make a **same-motion, three-arm ARAP triptych**. This is the cleanest causal
   test of the novel brushstroke-aware term and avoids cross-model motion
   differences.
2. Replace the current strain-only headline with stroke tangent angle,
   cross-axis shear, and tangential stretch plots. Verify rigid-transform
   invariance with synthetic deformations before evaluating paintings.
3. Produce one presentation-ready hero page: full painting, stroke field,
   matched close-ups, vector overlays, and a compact per-painting result plot.
4. Add a short temporal clip only after inspecting foldovers, eye attachment,
   collar strain, and visible popping throughout the whole sequence.
5. Return to a diffusion comparison after acquiring a usable Hallo2/EchoMimic
   output. A 30-step EchoMimic V1 render now exists (`runs/echomimic-modal-v1`, Modal); it re-poses the head and loses the source brushwork on this painting, so read its stroke numbers with the triptych README.

## Artifact index

| Purpose | Main files |
|---|---|
| Multi-painting brushstroke method review | `runs/brushstroke_review/index.html`, `METHODS.txt`, `metrics.csv`, per-painting `peak_comparison.jpg`, `stroke_directions.jpg`, `automatic_confidence.jpg`, and `comparison.mp4` |
| Vermeer stroke-vector triptych | `runs/feature_preserving_review/triptych/brushstroke_triptych_sadtalker.mp4`, `brushstroke_triptych_peak.png`, `metrics.json`, `per_frame_strain.csv` |
| Mesh/SadTalker paired output | `runs/sadtalker-comparison-001/triptych.png`, `sadtalker_vermeer_audio.mp4`, `comparison.json` |
| Head/gaze/blink mesh result | `runs/m2-female-head-004/vermeer_speech_head.mp4`, `summary.json`, `metrics.csv` |
| Hybrid appearance-residual review | `runs/hybrid-appearance-001/comparison_contact_sheet.png`, `experiment.json`, `metrics.csv` |
| EchoMimic low-VRAM smoke output | `runs/echomimic-comfyui-v1/echomimic_v1_vermeer_quick4.mp4`, `reports/2026-12-07-echomimic-v1-comfyui-pilot.md` |
| Earlier mouth, alignment, and long-duration work | `runs/articulation-review-001/`, `runs/m2-female-speaking-001/`, `runs/m2-female-smooth-001/`, `runs/browning_1889/speaking-010/`; see dated reports under `reports/` |
| Teeth/cheek and portrait-gallery gates | `runs/painted_teeth_v2_review/`, `runs/face_3d_cheeks_review/`, `runs/seven_portraits_review/` |

## Reproduction and review notes

- Windows project root used in the current environment:
  `C:\Users\Joshua Zhou\Documents\CS180FinalProject`.
- Python render environment: `.venv-animation`; lockfile is
  `requirements-animation.lock.txt`. The EchoMimic/ComfyUI environment and
  model downloads were separate and live under ignored `.tools/`.
- The report and selected media are in Git; most raw run intermediates and
  audio inputs remain ignored. Check each run's JSON/CSV metadata before
  treating frames or comparisons as controlled measurements.
- Tests described in dated reports belong to those earlier changes. No tests
  were run while preparing this handoff.
- Review the video and ROI crops at normal presentation size. Enlarged or
  difference-amplified images are diagnostic views and should be labeled as
  such.

## Prior reports

The dated reports in `reports/` retain detailed methods, decisions, failed
experiments, user feedback, and reproduction notes. Particularly relevant:

- `2026-11-15-first-implementation.md`
- `2026-11-15-interior-comparison.md`
- `2026-11-16-articulation-refinement.txt`
- `2026-11-16-learned-motion-plan.txt`
- `2026-11-16-video-motion-pilot.txt`
- `2026-11-18-brushstroke-ablation.txt`
- `2026-12-02-browning-long-duration-demo.txt`
- `2026-12-02-brushstroke-triptych.txt`
- `2026-12-02-hybrid-appearance-pilot.md`
- `2026-12-07-echomimic-v1-comfyui-pilot.md`
