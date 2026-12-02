# Mouth-interior comparison

User feedback: warp-only slight/wider look good; the filled versions look bad.
The earlier apparent approval of the filled outputs was clarified and superseded.

Implemented a separate comparison command using the immutable geometry from
`runs/m0-m1-vermeer-A-003`. No deformation, annotations, targets or mesh changed.
The prior flat compositor is retained for reproducibility.

The new fixed 256x96 patch samples the original painted mouth, suppresses bright
highlights, retains low-amplitude color variation and adds upper/corner shading.
The mask represents a conservative center strip within the extra aperture relative
to the source; original lip bands are preserved. This is a 2D authored heuristic,
not a physically inferred visibility model. No AI generation or new anatomy is used.

Results: `runs/interior-comparison-001/comparison_full.png` and
`comparison_mouths_6x.png`. Standalone outputs have explicit variant names to avoid
confusion between warped and composited images. All variants have identical scale
and crop, and enlarged comparisons use nearest-neighbor pixels without smoothing.

The old filled images were reproduced exactly before comparison. The new treatment
changes 47 pixels in slight and 90 in wider, with no changes outside its alpha
support. These counts describe support, not appearance quality. Geometry metrics
are unchanged. Nine tests pass, including neutral/closed identity and preservation
outside the new aperture mask. The archive was checked for integrity.

Visual inspection: the new treatment retains the existing highlights and painted
lip texture, unlike the old full fill. It adds a narrow dark recess below the
original highlight; in the wider crop this can still read as a dark line. User
review is pending. Warp-only remains a viable preferred treatment. Neither
physical correctness nor a completed M1 appearance gate is claimed.

This is the first compositor refinement comparison. Do not infer successful
animation or generalization to a fully closed-mouth painting from these static
Vermeer outputs. The next decision is based on user preference at normal viewing
size, followed by mouth-crop inspection; only then consider a further refinement.
