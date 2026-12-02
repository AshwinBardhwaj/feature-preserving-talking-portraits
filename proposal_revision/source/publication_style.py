"""Adapted from Chen Liu's figures4papers scientific-figure-making conventions.

Upstream: https://github.com/ChenLiu-1996/figures4papers
Commit: e78584f4c1432fb9f9a10f021a2e3f8fa4dfcb15
License: CC BY-NC 4.0; see ../credits/figures4papers_LICENSE.txt.
Changes: US Letter sizing, 10 pt labels, fixed page bounds (no tight cropping),
muted protection blue, motion-control coral, SVG text and embedded images.
"""
from dataclasses import dataclass
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PALETTE = {
    'blue_main': '#0F4D92', 'blue_secondary': '#3775BA',
    'red_1': '#F6CFCB', 'red_2': '#E9A6A1', 'red_strong': '#B64342',
    'neutral': '#CFCECE', 'charcoal': '#272727',
    'protection': '#547D9B', 'motion': '#C95E50',
}

@dataclass(frozen=True)
class FigureStyle:
    font_size: float = 10
    axes_linewidth: float = 0.8
    use_tex: bool = False
    font_family: tuple = ('Arial', 'DejaVu Sans', 'sans-serif')

def apply_publication_style(style=None):
    style = style or FigureStyle()
    plt.rcParams.update({
        'font.family': list(style.font_family), 'font.size': style.font_size,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.linewidth': style.axes_linewidth, 'legend.frameon': False,
        'text.usetex': style.use_tex, 'svg.fonttype': 'none',
        'svg.image_inline': True, 'pdf.fonttype': 42, 'ps.fonttype': 42,
        'savefig.facecolor': 'white', 'figure.facecolor': 'white',
    })

def finalize_figure(fig, out_path, formats=None, dpi=300, close=True, **kwargs):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    saved = []
    # Fixed paper size is intentional: tight bounding-box export changes margins.
    for ext in formats or ['png', 'pdf', 'svg']:
        path = out_path.with_suffix('.' + ext)
        fig.savefig(path, dpi=dpi, facecolor='white', bbox_inches=None, **kwargs)
        saved.append(path)
    if close:
        plt.close(fig)
    return saved
