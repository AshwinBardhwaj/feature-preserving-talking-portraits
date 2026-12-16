# Stroke dabs, speech-coupled motion, more painting styles (2026-12-07)

Follow-up to `2026-12-07-stroke-units.md`. All measures are geometric proxies; nothing here is a perceptual or diffusion claim, and no playback was watched by a person.

## 1. Stroke dabs (`stroke_dabs` mode, `src/portraits/brushstroke.py`)
The old `stroke_units` mode is unchanged. `stroke_dabs` smooths colour along the structure-tensor tangent (median), over-segments, merges pieces while the unit stays one stroke wide, and marks a unit *resolved* only if it is elongated and stands out from its neighbours. It runs on a 3-4x copy cut from the full-resolution scan: on the working canvas a Van Gogh stroke is 2-3 px wide (14% resolved there, 62% on the scan).

| Painting | Resolved area | Verdict |
|---|---|---|
| Van Gogh 1889 | 62% | individual strokes resolved |
| Van Gogh 1887 | 57% | individual strokes resolved |
| Renoir, Jeanne Samary | 26% | some resolved; much blended |
| Mona Lisa | 18% | none to find (passing units follow craquelure and shading edges) |
| Modigliani | 15% | none to find |
| Girl with a Pearl Earring / Sharaku print / Browning | 10% | none to find |
| Young Woman / Rembrandt | 4-5% | none to find (Rembrandt's tone-on-tone impasto is missed: the test needs a colour step) |

Figures: `runs/stroke-dabs-001/` (`tools/stroke_dab_study.py`). Ablation re-run: `runs/stroke-dab-arm-001/` (`tools/stroke_dab_experiment.py`). Only Van Gogh has enough resolved strokes for the arm to mean anything: stretch inside dabs -32%, shear at seams +8%, all moving triangles stretch -3% / shear +8% (p95 vs uniform); only 8.5% of moving triangles lie inside a dab. The deck now cites these and no longer the four-painting numbers of `runs/stroke-units-001`.

## 2. Speech-coupled motion (`src/portraits/speech_motion.py`, `expressive_render.py`, `tools/render_expressive_portrait.py`)
Head pose, nods, brows, blinks, glances, jaw and cheeks are deterministic functions of the audio (loudness, pitch), its alignment (pauses, stressed syllables) and a seed; per-frame curves are saved as `controls.csv` + `controls_events.json` in each run. Authored rules, not measured from a speaker. The blink is a partial lid closure (0.72): a mesh warp cannot paint a lid over the eye.

| Run | Frames | Foldovers | Min det | Head-fade (collar) strain | Notes |
|---|---|---|---|---|---|
| `runs/m2-female-expressive-001` (Vermeer 6.5 s) | 164 | 0 | 0.168 | 0.309 | all frames pass |
| `runs/m2-female-long-expressive-001` (63 s) | 1904 | 0 | 0.168 | 0.419 | 4 frames over the 0.4 limit (old run: 0.438) |
| `runs/browning_1889/expressive-001` (37 s) | 1110 | 0 | 0.059 | 0.231 | 105 frames where the lip solve stopped at the determinant margin; strain counting lips/jaw in the band is 0.61 |
| `runs/expressive-styles-001/*` (six paintings) | 756 | 0 | 0.131 | 0.248 | 23 line-search stops (Van Gogh 17) |

## 3. Styles
New public-domain works (Wikimedia Commons, `data/styles/CREDITS.txt`): Van Gogh Self-Portrait 1887, Renoir Jeanne Samary, Modigliani Jeanne Hebuterne, Sharaku woodblock print. Van Gogh 1887 and Renoir are animated; the face detector failed on Sharaku and misplaced the mouth on Modigliani, so those two have stroke analysis only.

## Not verified
Playback naturalness, lip-sync, whether the blink rate (about 28-31 per minute on the long clips) reads as natural, and the deck's rendering in PowerPoint (no renderer on this machine).
