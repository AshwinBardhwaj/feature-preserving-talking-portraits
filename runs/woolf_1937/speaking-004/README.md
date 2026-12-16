# Virginia Woolf, layered expressive portrait

This 40.2-second render uses the Roger Fry portrait and Woolf's 1937 BBC talk, with a moving figure over a fixed background plate. The fixed-background check reports zero pixel-level change in the visible background in all 1,206 frames. The run also reports zero foldovers, zero uncovered pixels, zero solver line-search stops, and no frames over the head-fade strain gate.

The summary remains `REVIEW_REQUIRED`: speech timing and visual naturalness have not received independent human review. The silhouette and fixed plate preview are in `../expressive-preview/`. Source notes, credits, rights caveats, and checksums are in `../SOURCES.txt`; the original recording is not included as a standalone source file.

Reproduction entry point: `tools/render_woolf_expressive.py`. The source recording and download instructions are documented in `../SOURCES.txt` and `configs/woolf_1937.json`; `tools/prepare_woolf_1937.py` reacquires and prepares the listed source files. The render also uses `data/woolf_1937/mouth_annotation.json` and the aligned TextGrid.
