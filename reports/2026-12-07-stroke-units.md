# Stroke-unit rigidity arm — 2026-12-07

## What was run

`tools/stroke_unit_experiment.py` adds a fourth arm to the matched-motion ablation.
The `stroke_units` mode of `portraits.brushstroke.triangle_stiffness` segments the
painting into stroke-like units by watershed (seeds at local minima of gradient
energy), stiffens triangles that lie wholly inside one unit by that unit's texture
confidence, and leaves triangles that straddle a unit border ("seams") at base
stiffness. It keeps the directional metric. All arms share one mesh (half the
2026-11-18 spacing, so units span several triangles), targets, anchors, control
weight and area-weighted rigidity budget on moving triangles (gain 4, anisotropy 0.8).

Outputs: `runs/stroke-units-001/<painting>/` (`summary.json`, `per_frame.csv`,
`peak_closeups.png`) and `runs/stroke-units-001/figures/` (`tools/plot_stroke_units.py`).

## Results

Change in 95th-percentile distortion versus uniform ARAP, mean over frames
(directional / stroke units):

| Painting | Interior stretch | Seam stretch | All stretch | Interior shear | Seam shear | All shear |
|---|---|---|---|---|---|---|
| Van Gogh | −6% / **−34%** | −6% / +23% | −2% / +6% | +4% / **−30%** | −3% / +33% | +3% / +30% |
| Rembrandt | −14% / **−22%** | −12% / +10% | −12% / −5% | −4% / **−10%** | −4% / +30% | −5% / +17% |
| Mona Lisa | −5% / **−20%** | −7% / +6% | −6% / +3% | −1% / **−26%** | −6% / +13% | −5% / +9% |
| Young Woman | +1% / **−13%** | −7% / +9% | −8% / +7% | +2% / **−20%** | −2% / +43% | −7% / +41% |

- Stroke units do what they were designed to do: distortion inside stroke units
  falls by 13–34% (stretch) and 10–30% (shear) on all four paintings, well beyond
  the directional arm.
- The deformation is moved into the seams, where stretch rises 6–23% and shear
  13–43%. Over all evaluated paint the arm is worse than directional on every
  painting, and worse than uniform on shear on every painting.
- Young Woman fails the geometry gates on 3 of 107 frames with stroke units
  (minimum determinant 0.050, against 0.29–0.35 for the other arms). The other
  twelve painting/arm runs have no failed frames.
- Interior triangles are 61–65% of moving triangles but only 36–49% of the
  evaluation weight, which is why the whole-paint numbers follow the seams.

## Reading

The arm is a redistribution, not a net reduction: it protects stroke interiors by
concentrating strain between strokes. Whether that trade looks better is a
perceptual question these geometric proxies do not answer. The same caveats as
Phase 1 apply: four paintings, no significance test, and the scoring field is the
one the directional metric optimizes. The watershed units are image regions
bounded by paint edges, not recovered strokes. Directional ARAP remains the
method used in the talking-portrait renders.
