"""Unified plotting style for prx_revision2 figures.

Anchored strictly on the main-text palette in utils/plotting_utils/style.py
(thesis_red, thesis_blue, ifisc_green, mycmap) and Fig. 6's ABLATION_COLORS,
avoiding the extra amber/purple colors from analysis/prx_revision/_plot_style.py.
"""
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from analysis.prx_revision._plot_style import ABLATION_COLORS, paper_rc, pct_str
from utils.plotting_utils.style import ifisc_green, mycmap, thesis_blue, thesis_red

# Neutral accents matching the paper's gray/charcoal annotations
CHARCOAL = (0.24, 0.24, 0.28)
GRAY = (0.42, 0.42, 0.45)

# IFISC green shades for legible lines on white backgrounds (same hue family)
IFISC_GREEN_LINE = (0.58, 0.68, 0.01)
IFISC_GREEN_DARK = (0.26, 0.38, 0.02)

# Consistent single-column (7.0 in wide) PRX typography across all revision2 figures
SINGLE_COL_WIDTH = 7.0


def revision2_rc(**overrides):
    rc = paper_rc(
        **{
            "font.size": 18,
            "axes.titlesize": 20,
            "axes.labelsize": 18.5,
            "xtick.labelsize": 16,
            "ytick.labelsize": 16,
            "legend.fontsize": 13.0,
        }
    )
    rc.update(overrides)
    return rc


LEGEND_KW = dict(
    frameon=True,
    facecolor="white",
    framealpha=1.0,
    edgecolor="#cccccc",
    borderpad=0.38,
    labelspacing=0.30,
)
