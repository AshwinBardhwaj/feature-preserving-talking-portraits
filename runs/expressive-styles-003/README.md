# Layered full head and eye speech animation

Fresh rerenders from `tools/render_expressive_portrait.py`, seed 7, 30 fps. A GrabCut sitter matte is warped with the portrait while the painting is composited over a fixed background plate. `mask-previews/` contains the binary masks, overlays, and plates used for each portrait.

| Portrait | Frames | Foldovers | Uncovered pixels | Solver failures | Max background change (8-bit levels) |
|---|---:|---:|---:|---:|---:|
| Van Gogh, Self-Portrait (1889) | 124 | 0 | 0 | 17 | 1 |
| Rembrandt, Self-Portrait (1659) | 108 | 0 | 0 | 3 | 0 |
| Leonardo, Mona Lisa | 99 | 0 | 0 | 0 | 0 |
| Vermeer, Study of a Young Woman | 106 | 0 | 0 | 0 | 1 |

The background metric compares pixels outside the base and moved matte against the original painting. Each frame has at least 305,872 such pixels; the maximum reported difference is one 8-bit intensity level. Videos and frame images are lossy encodings, so inspect the per-frame metrics for the pre-encoding measurement. Runs remain `REVIEW_REQUIRED`; lip timing and visual naturalness have not received human review.

Each portrait folder contains the speaking and silent MP4s, rendered frames, per-frame metrics, motion controls/events, and summary. Attribution is in `CREDITS.txt`.
