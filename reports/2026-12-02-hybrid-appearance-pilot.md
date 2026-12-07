# ARAP-conditioned appearance residual pilot

This branch tests one limited part of the proposed mesh/autoregressive/diffusion
hybrid on the existing 392-frame, 60 fps Vermeer speech render.

## Method

The ARAP mesh and speech render are unchanged. Per triangle, the experiment
computes bounded log-area strain from the saved 2-D mesh vertices, rasterizes
that scalar into image space, applies four spatial heat-diffusion steps, and
blends it with the preceding frame's scalar residual (retention 0.72). The
result modulates luminance at strength 0.45. It does not feed rendered frames
back into the state. Eye, nose, and pearl regions from the existing provisional
annotations are excluded from appearance changes.

This is not a trained diffusion model, a 3-D normal/shading solution, or a
comparison against Hallo2. In this 2-D mesh, area strain is only a proxy for
appearance change; it does not determine true surface lighting.

## Result

Run: `runs/hybrid-appearance-001`

- All 392 frames processed; mesh topology hash matched the motion run.
- Maximum change in protected feature regions: 0 pixel values.
- Mean absolute pixel change: 0.040 on an 8-bit channel scale.
- Average changed-pixel fraction: 1.73%; maximum channel delta: 13/255.
- Full-frame comparison appears subtle. These measurements show the residual
  stays bounded and the feature masks work; they do not demonstrate improved
  realism or temporal quality.
- Four focused unit tests pass. A two-frame end-to-end hash-validation run also
  completed successfully.

Review `comparison_contact_sheet.png` before using the appearance variant.

## Scope boundary

The saved speech targets move mouth/jaw/cheek controls. The eye polygons are
protection masks, not tracked eye landmarks. No aligned head-turn or eye-motion
targets, reviewed head silhouette, or 3-D surface is available for this
painting. The experiment therefore does not add head or eye movement. Extending
the rig there needs reviewed eye/head controls and an ARAP test that measures
foldovers, feature deformation, and strain at the head boundary before adding
such motion to the speech render.
