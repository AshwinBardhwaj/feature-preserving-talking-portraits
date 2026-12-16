import numpy as np
from portraits import dental, painted_dental
from portraits.painted_dental import fit_dental_model, render_dental_interior
from portraits.validation import validate_mask


def fixture(seed=0):
    x = np.linspace(20, 100, 7); profile = np.sin(np.linspace(0, np.pi, 7))
    controls = np.vstack([np.column_stack((x, 60 - profile)), np.column_stack((x, 61 + profile)),
                          [[30, 100], [50, 105], [70, 105], [90, 100]]]).astype(float)
    rng = np.random.default_rng(seed)
    # Warm, varnished-looking skin with paint texture.
    image = np.clip(np.array([190, 135, 70]) + rng.normal(0, 8, (140, 120, 1)), 0, 255).astype(np.uint8)
    return image, controls


def opened(p, up=6, down=14):
    q = p.copy(); q[1:6, 1] -= up; q[8:13, 1] += down
    return q


def test_feathered_opening_stays_in_mask_tolerance_and_untouched_outside():
    image, p = fixture(); q = opened(p)
    new, alpha, teeth = render_dental_interior(image, q, fit_dental_model(image, p))
    _, old_alpha, _ = dental.render_dental_interior(image, q, dental.fit_dental_model(image, p))
    assert validate_mask(alpha, q)['mask_pass'] and teeth.sum() > 0
    np.testing.assert_array_equal(new[alpha == 0], image[alpha == 0])
    # Same opening, softer edge: a gentler ramp than the 3-D renderer's sub-pixel step.
    assert abs(alpha.sum() - old_alpha.sum()) < .35 * old_alpha.sum()
    ramp = lambda m: np.abs(np.diff(m, axis=0)).max()
    assert ramp(alpha) < .75 * ramp(old_alpha)


def test_deterministic_and_closure_returns_source():
    image, p = fixture(); q = opened(p); m = fit_dental_model(image, p)
    np.testing.assert_array_equal(render_dental_interior(image, q, m)[0], render_dental_interior(image, q, m)[0])
    closed, a, t = render_dental_interior(image, q, m, 1)
    np.testing.assert_array_equal(closed, image); assert a.sum() == t.sum() == 0
    half = render_dental_interior(image, q, m, .5)[1]
    np.testing.assert_allclose(half, render_dental_interior(image, q, m)[1] * .5)


def test_teeth_are_in_the_paintings_key_not_brighter_than_its_skin():
    image, p = fixture(); m = fit_dental_model(image, p)
    skin = image.reshape(-1, 3).mean(0)
    # Teeth darker than the lit skin, warm (R > B), and the cavity warm dark brown.
    assert m['teeth'] @ [.299, .587, .114] < skin @ [.299, .587, .114]
    assert m['teeth'][0] > m['teeth'][2]
    assert m['cavity'].max() < 90 and m['cavity'][0] > m['cavity'][2]
    # The 3-D renderer's enamel is brighter and cooler than this.
    old = dental.fit_dental_model(image, p)['enamel']
    assert old[0] - old[2] > 0 and (old[0] - old[2]) / old.mean() < (m['teeth'][0] - m['teeth'][2]) / m['teeth'].mean()


def test_upper_tooth_line_is_fixed_while_lips_move():
    image, p = fixture(); m = fit_dental_model(image, p)
    a = opened(p, 8, 16); b = opened(p, 10, 22)
    ta = render_dental_interior(image, a, m)[2]; tb = render_dental_interior(image, b, m)[2]
    col = 60
    def incisal(t):  # last row of the upper band in the centre column
        rows = np.nonzero(t[:, col] > .5)[0]
        return rows[rows < 62].max()
    assert incisal(ta) == incisal(tb)


def test_dropped_into_comparison_renderer():
    from portraits.brushstroke_review import TEETH
    assert TEETH['painted'] is painted_dental and TEETH['3d'] is dental


def _big_mouth():
    image = np.full((300, 700, 3), [170, 120, 70], np.uint8)
    x = np.linspace(50, 650, 7)
    p = np.vstack([np.column_stack((x, np.full(7, 100.))), np.column_stack((x, np.full(7, 101.))),
                   [[200, 250], [300, 260], [400, 260], [500, 250]]])
    q = p.copy(); q[1:6, 1] -= 10; q[8:13, 1] += 150
    return image, p, q


def test_teeth_are_individual_anatomical_crowns_not_a_uniform_row():
    from portraits.painted_dental import UPPER, CROWN
    image, p, q = _big_mouth(); m = fit_dental_model(image, p)
    _, _, teeth = render_dental_interior(image, q, m)
    width = m['width']; mid = m['center'][0] + m['midline']  # image x (mouth is level)
    # Measured frontal proportions: central > lateral > canine > premolars.
    widths = [row[1] for row in UPPER]
    assert all(a > b for a, b in zip(widths, widths[1:]))
    # Lateral incisal edges sit higher than the centrals (the canine tip comes back down).
    def lowest_tooth_row(xc):
        col = teeth[:205, int(round(xc))]  # above the lower teeth
        return np.nonzero(col > .5)[0].max()
    c = mid + UPPER[0][1] * width / 2
    l = mid + (UPPER[0][1] + UPPER[1][1] / 2) * width
    assert lowest_tooth_row(c) - lowest_tooth_row(l) > .08 * CROWN * width
    # Incisal embrasure: a notch between central and lateral, softer seam between them.
    border = mid + UPPER[0][1] * width
    assert lowest_tooth_row(border) < lowest_tooth_row(c) - 2


def test_irregularity_is_fixed_across_frames_and_models():
    image, p, q = _big_mouth()
    a = render_dental_interior(image, q, fit_dental_model(image, p))[0]
    b = render_dental_interior(image, q, fit_dental_model(image, p))[0]
    np.testing.assert_array_equal(a, b)
