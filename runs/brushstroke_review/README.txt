Open index.html. Play one video at a time. Each comparison has the same audio once.

BRUSHSTROKE-AWARE AND DIRECTIONAL ARAP ABLATION

Training is deferred at the user's request. All variants use the same existing ridge speech predictor, audio, 30 fps timestamps, corrected portrait meshes, mouth targets, anchors, V2 teeth and compositing. Painted portraits only. This changes deformation, not speech alignment.

Automatic stiffness: RGB image is band-passed (Gaussian sigma 0.8 minus 3.2 pixels), differentiated, and local gradient outer products are averaged (sigma 2.2). J = average(gradient * gradient^T). Coherence = (lambda_max-lambda_min)/(lambda_max+lambda_min). Confidence also multiplies a strength term s/(s+s80), preventing smooth illumination from becoming stiff through coherence alone. The smaller-eigenvalue eigenvector is the stroke tangent. Tensor components are averaged at four barycentric samples per triangle before eigendecomposition. Rest-image fields are fixed across frames.

Authored baseline: explicitly recorded image-space polygons select painted contours/hair/beard/cheek regions; masks are feathered by 2px. These masks were authored by the implementing agent before seeing scores, not supplied by a human participant. This is an automatic-vs-authored ablation, not a user study.

Raw scalar stiffness = 1 + 4*confidence (or authored mask value). We divide by its area-weighted mean over moving triangles so ALL variants have the same rigidity budget. Thus smooth regions may be softer than the uniform baseline. Motion control weight remains 100 for every arm. Automatic and directional variants share scalar weights exactly.

Directional energy per triangle:
E_t = a_t * w_t * trace((F_t-R_t) M_t (F_t-R_t)^T)
M_t = (1-r_t) I + 2 r_t (d_t d_t^T), r_t=0.8*confidence_t.
Along-stroke eigenvalue is 1+r; across-stroke is 1-r. Equal trace 2 isolates directionality from scalar stiffness. M is positive definite. This quadratic penalty allows both compression AND extension more readily across strokes; it is not a one-sided compression law.
Correct local minimizer R=polar(F M), not polar(F). Global matrix uses C M C^T; RHS uses C M R^T. Existing exact anchors, determinant line search and convergence/iteration limits remain unchanged. Tests cover rigid invariance, directional response, correct local rotations, descending energy and identity-metric equivalence.

Evaluation: same image-derived texture confidence and triangle areas weight every arm's along-stroke strain RMS, using moving triangles outside the source mouth. Fixed background is excluded. Per-frame RMS values are averaged over clips. Along-strain = ||F d||-1; across-strain uses its perpendicular. These are deformation proxies, not semantic brushstroke or aesthetic ground truth. Natural facial contours and image edges may also be detected as texture. The maps and actual videos are provided for review. No claim of improvement on every portrait or human-rated naturalness.

All original geometry/mask gates remain enforced for accepted outputs. Van Gogh's authored-mask baseline stalls at the determinant safety margin on frames 76-78; those frames are retained and explicitly flagged, not replaced or counted as passes. No folds occur, but the solver convergence criterion fails. That manually weighted variant is an experimental failure, not an accepted result; aggregate scores include its failed frames. No manual masks were retuned after seeing this outcome. Render timings include concurrent CPU execution and are not a controlled benchmark. The fixed exterior collar is unchanged. Appearance differences may be subtle at full view; use the close-ups. The 8x difference image is an explicitly amplified diagnostic, not the actual output.

Manual override: open override_editor.html, select a painting, paint Stiffen/Soften, or erase back to automatic. Download an RGBA PNG. Red encodes desired stiffness score (white=1, black=0), alpha selects override support (transparent=automatic). The same override affects scalar stiffness in both automatic arms; directional confidence stays image-derived so painting on a smooth region cannot invent a stroke direction. Run on Windows, replacing the example paths:
.venv-animation/Scripts/python.exe -m portraits.brushstroke_review van_gogh --output brushstroke-custom-001 --override-mask "C:/Users/Joshua Zhou/Downloads/van_gogh_override.png"
The output directory must be new. The editor only exports a mask; it does not rerender videos in the browser.

References:
OpenCV structure tensor theory: https://docs.opencv.org/4.x/d4/d70/tutorial_anisotropic_image_segmentation_by_a_gst.html
Sorkine & Alexa (2007), ARAP background: https://igl.ethz.ch/projects/ARAP/arap_web.pdf
The directional rest-metric implementation and ablation in this package are our project code; no pretrained deformation model.
