# Phase 0–1: handoff corrections and stroke shear metrics — 2026-12-07

## Phase 0

- HANDOFF.md described the directional stiffness backwards. `M = (1-r)I + 2r ddᵀ`
  has eigenvalue `1+r` along the stroke and `1-r` across it, so the method resists
  stretching strokes along their length. METHODS.txt, the code and the tests were
  already correct. The method paragraph and the slide-1 diagram note are fixed.
- HANDOFF.md now states the directional-versus-automatic comparison explicitly.
- Tests: `tests/test_brushstroke.py` and `tests/test_geometry.py`, 13 passed.

## Phase 1 metrics

`src/portraits/stroke_metrics.py`, for a Jacobian `J`, source tangent `t`, normal `n`:

| Measure | Definition | Rigid motion |
|---|---|---|
| Stroke stretch | `‖Jt‖ − 1` | invariant |
| Cross-axis shear | `asin(|cos∠(Jt, Jn)|)`, degrees | invariant |
| Stroke angle change | `|∠(RᵀJt, t)|`, degrees, `R` = region's best-fit rotation | invariant once `R` is removed |

The handoff proposed `|nᵀJt|` for shear. After removing `R` that quantity equals
`‖Jt‖·sin(angle change)`, so it is reported as the angle change. The shear measure
here is the loss of perpendicularity between the stroke axis and its normal, which
needs no rotation estimate. Summaries are area × confidence weighted medians and
95th percentiles per frame, then averaged over frames.

Synthetic checks (`tests/test_stroke_metrics.py`, 5 passed): rotations up to 170°
score zero; stretch along the stroke appears only in the stretch measure; stretch
across the stroke scores zero on all three; two known shears return `atan(k)`;
Procrustes recovers a 4° roll from a noisy flow field.

## Re-scored ablation (four paintings, 2026-11-18 setup)

`tools/rescore_brushstroke_ablation.py` re-solves every frame with the original
setup (gain 4, anisotropy 0.8, same targets, anchors, budget, warm starts). The
recomputed along-stroke strain RMS matches `runs/brushstroke_review/metrics.csv`
to the last digit for all 16 painting/arm pairs, so the re-solve reproduces the
earlier run. Outputs: `runs/brushstroke_review/phase1/` (`summary.csv`, per-frame
CSVs, `phase1_change_vs_uniform.png`).

Change versus uniform ARAP, 95th percentile averaged over frames:

| Painting | Stretch: auto / directional | Shear: auto / directional | Angle: auto / directional |
|---|---|---|---|
| Van Gogh | −1.1% / **−4.0%** | **−8.0%** / −6.0% | −1.3% / −1.5% |
| Rembrandt | −4.6% / **−6.8%** | **−5.8%** / −4.4% | −1.4% / **−2.9%** |
| Mona Lisa | −0.0% / **−3.4%** | **−4.0%** / −3.5% | −6.0% / −5.8% |
| Young Woman | +4.7% / **−5.5%** | **−9.8%** / −0.9% | +1.6% / **−5.3%** |

What this supports:

- Directional ARAP lowers the 95th-percentile stroke stretch relative to both
  uniform and automatic isotropic weighting on all four paintings. The earlier
  RMS metric had automatic ahead on Mona Lisa and Young Woman; RMS is dominated
  by a few large-strain triangles, and the percentile view separates the arms.
  The same holds for the median.
- Directional also lowers shear and angle change relative to uniform on all four.
- Automatic isotropic weighting has lower shear than directional on all four.
  Stiffening the stroke axis trades shear for stretch.
- Margins are a few percent on four paintings, with no significance test. The
  direction field used for scoring is the same field the directional arm
  optimizes, which favours it. The Phase 2 random-direction control is still
  needed before claiming the direction term is the cause.

## Flow-measured numbers have a large noise floor

For the Vermeer head clip (`runs/m2-female-head-004`), exact mesh correspondences
give a blue-turban stretch p95 of about 0.0014 and shear p95 of about 0.16°. Dense
optical flow on the rendered video of the same run gives 0.077 and 4.75°. Flow and
compression noise therefore dominate the mesh's flow-measured values. Any
mesh-versus-generated-video comparison made with flow understates the mesh and
carries the same noise in the other model's number.

## Three-model comparison

See `runs/feature_preserving_review/triptych_three_model/README.txt`. The EchoMimic
row comes from the 4-step smoke test and is not usable evidence.
