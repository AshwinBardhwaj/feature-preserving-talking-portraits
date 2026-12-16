"""Painterly mouth interior: individually shaped teeth in the painting's palette.

Drop-in replacement for ``dental.fit_dental_model`` / ``render_dental_interior``.
The 3-D crowns in ``dental3d`` read as a row of identical bright tiles. Here each
visible tooth is drawn one by one from frontal-view proportions measured on a
reference photograph of a real smile (central incisor = widest, laterals
narrower, shorter and rounder, canines pointed and foreshortened by the arch
curve, premolars and molars receding into the cheek shadow):

* per-tooth width, incisal height, cervical taper, mesial/distal corner rounding
  or cusp, so incisal embrasures open into small V notches toward the back;
* soft seams between teeth, not dark gaps; convex shading across each crown,
  a slightly translucent incisal edge, and a lip shadow at the top;
* a buccal corridor: teeth darken toward the mouth corners;
* narrower, flat lower incisors, dim and only shown when the mouth opens wide;
* colours from the painting itself (muted lit skin for enamel, warm dark brown
  for the cavity) and the painting's own brush texture carried through.

The opening is the same lip-contour region the 3-D renderer uses, but its edge
is feathered and shaded like the inner rim of a lip, so it stays within the
mask check's 1 px tolerance without a hard cut. The upper teeth are fixed in mouth
coordinates from the source lips (they hang from the skull, not the lip); the
lower teeth ride on the lower lip. Texture is sampled at fixed image pixels, so
nothing shimmers. Appearance is authored, not recovered anatomy.
"""
import cv2
import numpy as np
from .dental_v2 import fit_dental_model as _fit_frame

# Frontal view, per side from the midline outward. Widths are fractions of the
# mouth (corner-to-corner) width; incisal offsets are fractions of the central
# crown height (negative = higher). Measured on a frontal smile photograph:
# central:lateral:canine visible widths about 1 : 0.68 : 0.5, lateral edges about
# 0.14 crown heights above the centrals, canine tip close to central level.
# (name, width, incisal offset, crown height, cervical taper,
#  mesial corner radius, distal corner radius, cusp depth, brightness)
UPPER = [
    ('central', .147, .00, 1.00, .06, .10, .30, .00, 1.00),
    ('lateral', .100, -.14, .86, .10, .26, .48, .00, .93),
    ('canine', .073, -.06, .95, .14, .00, .00, .20, .84),
    ('premolar1', .046, -.24, .78, .14, .00, .00, .11, .68),
    ('premolar2', .033, -.34, .72, .14, .00, .00, .09, .55),
    ('molar1', .024, -.44, .66, .14, .40, .40, .00, .42),
]
LOWER = [
    ('central', .080, .00, .80, .05, .14, .20, .00, .62),
    ('lateral', .086, -.02, .82, .07, .16, .28, .00, .58),
    ('canine', .068, -.08, .90, .10, .00, .00, .16, .52),
    ('premolar1', .048, -.16, .74, .12, .00, .00, .10, .44),
    ('premolar2', .036, -.24, .70, .12, .00, .00, .08, .36),
]
CROWN = 0.19  # central crown height as a fraction of mouth width
# Real dentitions are not mirror-perfect: each tooth gets a small fixed offset in
# width, edge height and value (seeded, so identical in every frame and run).
IRREGULARITY = dict(width=.05, edge=.03, value=.04)


def _lab(rgb):
    rgb = np.asarray(rgb, np.float32)
    return cv2.cvtColor(rgb.reshape(-1, 1, 3) / 255, cv2.COLOR_RGB2LAB).reshape(rgb.shape)


def _rgb(lab):
    lab = np.asarray(lab, np.float32)
    return np.clip(cv2.cvtColor(lab.reshape(-1, 1, 3), cv2.COLOR_LAB2RGB).reshape(lab.shape) * 255, 0, 255)


def _smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def _local(points, model):
    return (np.asarray(points, float) - model['center']) @ model['basis']


def fit_dental_model(source, controls, allow_observed_enamel=False, envelope=None):
    """Palette, texture and fixed tooth line for one painting.

    Same signature as ``dental.fit_dental_model``; ``allow_observed_enamel`` and
    ``envelope`` are accepted for compatibility and not needed here.
    """
    source = np.asarray(source)
    p = np.asarray(controls, float)
    model = _fit_frame(source, p)  # centre, basis (x along mouth, y down), width
    width = model['width']
    h, w = source.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    xy = _local(np.stack([xx, yy], -1).reshape(-1, 2), model).reshape(h, w, 2) / width
    u, v = xy[..., 0], xy[..., 1]
    r = np.hypot(u, v / 0.6)
    lips = np.zeros((h, w), np.uint8)
    rim = p[:32] if len(p) >= 32 else p[:14]
    cv2.fillPoly(lips, [cv2.convexHull(np.round(rim).astype(np.int32))], 1)
    lips = cv2.dilate(lips, np.ones((5, 5), np.uint8)) > 0
    lab = _lab(source)
    L = lab[..., 0]
    # Lit skin around (not on) the mouth: teeth are a muted, darker version of
    # it, so they stay in the painting's key instead of being its brightest spot.
    ring = (r > 0.7) & (r < 1.6) & ~lips
    if ring.sum() < 50:
        raise ValueError('Too little skin around the mouth to fit a palette')
    Lr = L[ring]
    lit = lab[ring][(Lr >= np.percentile(Lr, 60)) & (Lr <= np.percentile(Lr, 92))].mean(0)
    shadow = lab[ring][Lr <= np.percentile(Lr, 12)].mean(0)
    # Lips: the most saturated pixels close to the mouth.
    near = (r < 0.9) & ~(r < 0.25)
    chroma = np.hypot(lab[..., 1], lab[..., 2])[near]
    lip = lab[near][chroma >= np.percentile(chroma, 75)].mean(0)
    teeth = np.array([0.84 * lit[0], 0.62 * lit[1], 0.62 * lit[2] + 2])
    cavity = np.array([max(8., min(0.24 * lit[0], 0.45 * shadow[0])), 0.45 * lip[1] + 4, 0.40 * lip[2] + 3])
    tongue = cavity + [5, 5, 2]
    # Inner rim of the lips rolling into the mouth: lip colour in shadow.
    lip_shadow = np.array([0.50 * lip[0], 0.80 * lip[1], 0.75 * lip[2]])
    gray = source.astype(np.float32) @ np.array([.299, .587, .114], np.float32)
    detail = gray - cv2.GaussianBlur(gray, (0, 0), 2.2)
    # Fixed upper incisal line in mouth pixels: a parabola through the source's
    # upper inner lip, lowered by 14% of the mouth width.
    src = _local(p[:14], model)
    coef = np.polyfit(src[:7, 0], src[:7, 1], 2)
    coef[-1] += 0.14 * width
    # Dental midline under the middle of the upper lip; each side's teeth are
    # scaled to its own half-span, which foreshortens the far side of a
    # three-quarter view.
    left, right = min(src[0, 0], src[7, 0]), max(src[6, 0], src[13, 0])
    mid = float(np.clip(src[3, 0], left + .3 * (right - left), right - .3 * (right - left)))
    scales = np.clip([(mid - left) / (.5 * width), (right - mid) / (.5 * width)], .6, 1.4)
    model.update(style='painted', teeth=_rgb(teeth), cavity=_rgb(cavity), tongue=_rgb(tongue), lip_shadow=_rgb(lip_shadow),
                 texture=detail.astype(np.float32), incisal=coef, midline=mid, side_scales=scales,
                 irregularity=np.random.default_rng(180).uniform(-1, 1, (2, 2, len(UPPER), 3)),
                 texture_gain=1.0)
    return model


def _tooth_row(x, y, edge, table, model, upper):
    """Coverage and shading of one row of individually shaped teeth.

    x, y: mouth pixels (x along the mouth, y down). edge: incisal reference
    line (y of the central incisors' edge) at each pixel.
    """
    width = model['width']; mid = model['midline']
    cover = np.zeros_like(x); shade = np.zeros_like(x)
    jitter = model['irregularity'][0 if upper else 1]
    for k, (side, scale) in enumerate(zip((-1, 1), model['side_scales'])):
        start = 0.
        for i, (_, wf, offset, hf, taper, r_mesial, r_distal, cusp, bright) in enumerate(table):
            jw, je, jv = jitter[k, i] * [IRREGULARITY['width'], IRREGULARITY['edge'], IRREGULARITY['value']]
            wf = wf * (1 + jw); offset = offset + je; bright = bright * (1 + jv)
            tw = wf * width * scale; hw = tw / 2; c = mid + side * (start + hw); start += tw
            slot = np.abs(x - c) <= hw + .5
            if not slot.any():
                continue
            H = CROWN * width * hf
            e = edge + offset * CROWN * width * (1 if upper else -1)
            s = (x - c) / hw * side  # -1 mesial (towards midline) .. +1 distal
            a = np.abs(s)
            d = (e - y) if upper else (y - e)  # px from the incisal edge into the crown
            t = 1 - d / H  # 0 at the cervical (hidden) end, 1 at the incisal edge
            halfw = 1 - taper * np.clip(1 - t, 0, 1) ** 2
            if cusp > 0:  # canine and premolars: pointed cusp, tip slightly mesial
                retract = cusp * H * np.abs(s + .15) ** 1.2
            else:  # incisors and molar: rounded incisal corners
                rr = np.where(s < 0, r_mesial, r_distal) * hw
                excess = np.clip(a * hw - (hw - rr), 0, None)
                retract = np.where(rr > 0, rr - np.sqrt(np.clip(rr ** 2 - excess ** 2, 0, None)), 0)
            cov_y = _smoothstep(-.5, .5, d - retract)
            cov_x = _smoothstep(-.5, .5, (halfw - a) * hw)
            # Soft seams between neighbours: a shared border keeps ~80% enamel.
            cov = cov_y * (.72 + .28 * cov_x) * slot
            convex = 1 - .30 * np.clip(a, 0, 1) ** 2
            # Soft vertical light on the mesial half of the labial face.
            convex = convex * (1 + .07 * np.exp(-((s + .25) / .3) ** 2) * _smoothstep(.15, .6, t))
            translucent = 1 - .14 * _smoothstep(.80, 1., t)
            value = bright * convex * translucent
            take = cov > cover
            cover = np.where(take, cov, cover); shade = np.where(take, value, shade)
    return cover, shade


def render_dental_interior(warped, solved_controls, model, closure=0.):
    """Paint the open mouth behind the solved lips.

    Returns (image, opening alpha, tooth coverage) like ``dental.render_dental_interior``.
    """
    if not 0 <= closure <= 1:
        raise ValueError('closure must lie in [0,1]')
    h, w = warped.shape[:2]
    alpha = np.zeros((h, w), float)
    teeth_cover = alpha.copy()
    if closure == 1:
        return warped.copy(), alpha, teeth_cover
    p = np.asarray(solved_controls, float)
    width = model['width']
    local = _local(p[:14], model)
    if np.any(np.diff(local[:7, 0]) <= 0) or np.any(np.diff(local[7:14, 0]) <= 0):
        raise ValueError('Nonmonotone lips')
    x0 = max(0, int(np.floor(p[:14, 0].min())) - 2); x1 = min(w, int(np.ceil(p[:14, 0].max())) + 3)
    y0 = max(0, int(np.floor(p[:14, 1].min())) - 2); y1 = min(h, int(np.ceil(p[:14, 1].max())) + 3)
    if x1 <= x0 or y1 <= y0:
        return warped.copy(), alpha, teeth_cover
    yy, xx = np.mgrid[y0:y1, x0:x1]
    xy = _local(np.stack([xx, yy], -1).reshape(-1, 2), model).reshape(yy.shape + (2,))
    x, y = xy[..., 0], xy[..., 1]  # mouth pixels: x along the mouth, y down
    top = np.interp(x, local[:7, 0], local[:7, 1])
    bottom = np.interp(x, local[7:14, 0], local[7:14, 1])
    if np.any(bottom < top - 1e-6):
        raise ValueError('Crossed lip contours')
    # Feathered opening: instead of the 3-D renderer's sub-pixel step, the
    # interior fades in over 1.4 px + 2.5% of the mouth width (at most 3.5 px), starting just
    # outside the lip contour (at most 0.6 px, inside the mask check's 1 px).
    edge = np.minimum(y - top, bottom - y)
    feather = min(1.4 + 0.025 * width, 3.5)
    a = _smoothstep(-.6, feather, edge)
    a *= _smoothstep(-.6, feather, x - max(local[0, 0], local[7, 0]))
    a *= _smoothstep(-.6, feather, min(local[6, 0], local[13, 0]) - x)
    a *= 1 - closure
    if not a.any():
        return warped.copy(), alpha, teeth_cover
    height = np.maximum(bottom - top, 0)
    u = (x - model['midline']) / width
    corner = 1 - 0.95 * _smoothstep(0.10, 0.45, np.abs(u))
    # Cavity: warm dark brown, a little lighter toward the tongue, darker in
    # the buccal corridors.
    depth = _smoothstep(0, 1, (y - top) / np.maximum(height, 1))[..., None]
    base = model['cavity'] * (1 - 0.5 * depth) + model['tongue'] * (0.5 * depth)
    base = base * (0.75 + 0.25 * corner[..., None])
    # Lower teeth ride on the lower lip; dim, and only when the mouth is open wide.
    lower, lshade = _tooth_row(x, y, bottom - 0.06 * width, LOWER, model, upper=False)
    lower *= _smoothstep(0.10 * width, 0.18 * width, height)
    lshade *= 0.70 + 0.30 * _smoothstep(0, 0.05 * width, bottom - y)
    base = base * (1 - lower[..., None]) + model['teeth'] * lshade[..., None] * lower[..., None]
    # Upper teeth hang from the fixed incisal line and overlap the lower ones.
    upper, ushade = _tooth_row(x, y, np.polyval(model['incisal'], x), UPPER, model, upper=True)
    ushade *= 0.62 + 0.38 * _smoothstep(0, 0.08 * width, y - top)
    base = base * (1 - upper[..., None]) + model['teeth'] * ushade[..., None] * upper[..., None]
    # The lips' inner rim curls into the mouth: a soft lip-coloured shadow just
    # inside the opening, so lip and interior meet in a gradient, not a cut.
    rim = (1 - _smoothstep(0, 2.5 * feather, edge))[..., None]
    base = base * (1 - .55 * rim) + model['lip_shadow'] * .55 * rim
    # Soften like paint, then carry the painting's own brush texture through.
    base = cv2.GaussianBlur(base.astype(np.float32), (0, 0), 0.6)
    tex = np.clip(model['texture'][y0:y1, x0:x1] * model['texture_gain'], -14, 14)
    base = base + tex[..., None] * (0.5 + 0.5 * np.maximum(upper, lower)[..., None])
    result = warped.copy()
    patch = warped[y0:y1, x0:x1].astype(float)
    result[y0:y1, x0:x1] = np.clip(np.round(patch * (1 - a[..., None]) + base * a[..., None]), 0, 255).astype(np.uint8)
    alpha[y0:y1, x0:x1] = a
    teeth_cover[y0:y1, x0:x1] = a * np.maximum(upper, lower)
    return result, alpha, teeth_cover
