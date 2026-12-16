# Full head and eye speech animation

Fresh rerenders from `tools/render_expressive_portrait.py`, seed 7, 30 fps:

| Portrait | Frames | Foldovers | Uncovered pixels | Solver failures |
|---|---:|---:|---:|---:|
| Van Gogh, Self-Portrait (1889) | 124 | 0 | 0 | 17 |
| Rembrandt, Self-Portrait (1659) | 108 | 0 | 0 | 3 |
| Leonardo, Mona Lisa | 99 | 0 | 0 | 0 |
| Vermeer, Study of a Young Woman | 106 | 0 | 0 | 0 |

Each portrait folder contains the speaking MP4, silent render, rendered frames, per-frame metrics, motion curves/events, and summary. The summaries retain the `REVIEW_REQUIRED` status: timing and visual naturalness have not had human review. Attribution and audio sources are listed in `CREDITS.txt`.

Reproduce from the repository root with the Windows Python 3.11 environment and FFmpeg:

```powershell
.\.venv-animation\Scripts\python.exe tools/render_expressive_portrait.py van_gogh --output runs/expressive-styles-002/van_gogh
.\.venv-animation\Scripts\python.exe tools/render_expressive_portrait.py rembrandt --output runs/expressive-styles-002/rembrandt
.\.venv-animation\Scripts\python.exe tools/render_expressive_portrait.py mona_lisa --output runs/expressive-styles-002/mona_lisa
.\.venv-animation\Scripts\python.exe tools/render_expressive_portrait.py young_woman --output runs/expressive-styles-002/young_woman
```
