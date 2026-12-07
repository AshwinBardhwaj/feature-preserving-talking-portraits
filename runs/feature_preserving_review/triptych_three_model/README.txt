Three-model Vermeer brushstroke comparison, 2026-12-07 (EchoMimic re-rendered)

Panels: source stroke tangents; brushstroke-aware mesh ARAP (runs/m2-female-head-004,
gain 4, anisotropy 0.97, head roll about +/-2.52 degrees); SadTalker; EchoMimic V1.
Same source image, audio, 163 frames at 25 fps.
Tools: tools/render_three_model_brushstroke_triptych.py (video, poster, metrics) and
tools/plot_three_model_comparison.py (three_model_comparison.png/.pdf).

EchoMimic V1: runs/echomimic-modal-v1 (Modal A10G, tools/modal/echomimic_app.py),
repository defaults: 30 DDIM steps, cfg 2.5, seed 420, fp16, 512x512, audio-driven
checkpoint. The face crop was disabled so the output keeps the source framing. One
seed. This replaces the earlier 4-step low-VRAM smoke test.

Blue-turban patch, mean over frames (optical flow from the source to each frame;
each patch's best-fit rigid rotation removed before the angle measure):

                          mesh ARAP   SadTalker   EchoMimic V1
Along-stroke strain RMS   0.0376      0.0523      0.2747
Stroke stretch, p95       0.077       0.109       0.572
Cross-axis shear, p95     4.75 deg    6.63 deg    36.88 deg
Stroke angle change, p95  2.15 deg    2.77 deg    20.61 deg
Flow fwd/back agreement   100%        100%        39%
Flow appearance residual  3.6         5.3         26.5   (8-bit gray levels)

READ BEFORE USING
1. EchoMimic re-synthesises the image: it turns the three-quarter head towards
   frontal, changes the face, and loses facial detail in parts of the clip. The fixed
   turban patch therefore no longer contains the same paint, and optical flow agrees
   with itself on only 39% of it. Its bars show that the source brushwork is not
   retained; they are not a precise strain measurement. This is one seed of one
   diffusion model on one painting, not a statement about diffusion models.
2. The flow method has a large noise floor. For the same mesh video, exact mesh
   correspondences give a turban stroke-stretch p95 of about 0.0014 and shear p95 of
   about 0.16 degrees, against 0.077 and 4.75 degrees from flow. The mesh/SadTalker
   gap is real in direction but its size is uncertain.
3. All values are geometric proxies, not perceptual scores.
