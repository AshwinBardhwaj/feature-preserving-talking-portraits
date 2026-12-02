# First implementation — November 15, 2026

Status: **M0 partial; M1 development evidence only.** No audio alignment or contour-aware work started. Original proposal assets are preserved. There is no Git metadata; run manifests record code hashes instead of a revision.

Implemented modules: asset verification and transforms, provisional annotations, standard mesh and connectivity checks, weighted triangle ARAP solver (uniform arm exposed), static targets, inverse barycentric rendering, initial cavity compositing, saved-run evaluation, CLI and numerical tests. The separate `.venv-animation` environment is recorded in `requirements-animation.lock.txt`.

## Commands and artifacts

```powershell
.\.venv-animation\Scripts\python.exe -m portraits.cli --run-id m0-m1-vermeer-A-003
.\.venv-animation\Scripts\python.exe -m portraits.evaluate runs/m0-m1-vermeer-A-002 --benchmark
.\.venv-animation\Scripts\python.exe -m pytest -q
```

Latest render: `runs/m0-m1-vermeer-A-003/contact_sheet.png`. Numerical metrics and provenance: `metrics.csv`, `run.json`, individual solver logs, meshes and targets in that folder. Run 003 adds explicit mesh connectivity validation to run 002's unchanged geometry/poses. The measured 100-frame benchmark belongs to run 002, not run 003. Seven tests pass; the saved test log is in run 002. Test coverage includes coordinate roundtrips, rigid/identity deformation, reflection correction, inverse-warp coverage and mapping, foldover rejection, anchor constraints, unit-weight equivalence, and invalid connectivity.

## Measurements

All three artwork hashes and dimensions matched the handoff. The Vermeer working canvas is 433 × 512, with 510 vertices and 940 triangles.

| Check | Observed in run 002 | Status |
|---|---:|---|
| Neutral image MAE | 0 | PASS |
| Interior pixels exceeding 3/255 | 0% | PASS |
| Uncovered pixels | 0 | PASS |
| Coordinate roundtrip maximum | 0 pixels | PASS |
| Neutral warp | 0.136 seconds | PASS against 2-second budget |
| Mesh construction | 0.042 seconds | PASS against 10-second budget |
| Minimum source angle | 6.843 degrees | BELOW preferred 15-degree target |
| Maximum source edge-matrix condition | 9.818 | Below 1,000 target |
| Largest static anchor displacement | 1.42e-14 pixels | PASS |
| Static foldovers | 0 in all four poses | PASS |
| Lowest static determinant | 0.11067, closed | PASS above 0.05 |
| Largest static normalized control RMSE | 1.173e-5 | PASS below 0.02 |
| Largest static normalized control error | 1.548e-5 | PASS below 0.05 |
| Slight aperture / jaw ratios | 0.999959 / 0.999961 | PASS |
| Linear residual | <3e-16 | PASS |
| 100-frame cycle p95 | 0.175 seconds/frame | PASS against 2-second budget |
| Maximum cycle iterations | 9 | PASS against 30-iteration cap |
| Cycle line-search failures | 0 | PASS |
| Peak process RAM | Not measured | NOT_MEASURED |
| Human annotation and appearance review | Not performed | NOT_MEASURED |

The benchmark uses 10 warm-up frames, then 100 measured closed/slight interpolations, rest initialization each frame, and includes solve, warp and compositing. It excludes factorization, encoding and disk output. It is not the later 250-frame end-to-end clip benchmark. Raw frame timings and platform information are saved in run 002's `evaluation.json`. CPU thread settings were not fully controlled; these are initial development timings.

## Failures and decisions

Run 001 requested coincident corner targets and absolute small gaps despite a source mouth that is already open. All three solves eventually hit line-search failure near the determinant floor. Those renders, metrics, and logs are retained as failed development evidence.

Run 002 changed the pose definition: slight/wider add 0.04/0.10 times rest mouth width to the existing source aperture. Closed retains 12% of the source lip-strip separation, with an empty authored opening mask. All three solves converge. This is a documented development calibration change; no comparative weight arms or frozen experiment exist yet. Closed still has a 0.658-pixel central geometric gap and must not be described as exact lip contact.

Direct inspection of the saved contact sheet shows that the dark flat cavity looks pasted on, particularly in wider and slight poses. **The M1 appearance gate is not passed.** The current compositor does not yet implement the authored narrow lip-strip seam layer or polygon self-intersection validation. Small source triangles near the required lip samples also fall below the preferred minimum angle; adjust optional sampling while preserving required landmarks.

Annotations were created by Codex inspecting the actual image and enlarged mouth crop. They are explicitly provisional; no named human reviewer is recorded. The eye/nose/pearl masks are stored but not used as stiffness constraints yet. Motion weight 1000 is an initial setting, not the result of the required logarithmic calibration sweep. Full per-feature distortion, mask-boundary accuracy and an exploratory viewer study remain pending.

## Next smallest test

Refine the provisional inner lip boundaries and source mesh sampling; inspect overlays. Then improve the cavity/lip seam on a slight pose while retaining the same geometry diagnostics. Apply the handoff's two-iteration appearance timebox before changing portrait or narrowing motion. Do not start speech synchronization until a slight opening passes the appearance review. M0/M1 cannot be declared complete solely because the numerical tests pass.
