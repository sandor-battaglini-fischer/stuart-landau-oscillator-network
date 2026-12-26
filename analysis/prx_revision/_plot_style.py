"""Shared paper plotting style for PRX revision figures."""
import os
import shutil
import sys

import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.plotting_utils.style import RC_PARAMS, apply_style, ifisc_green, mycmap, thesis_blue, thesis_red

# Harmonized palette anchored on repo colors (thesis_red, thesis_blue, ifisc_green)
PALETTE = {
    "red": thesis_red,
    "blue": thesis_blue,
    "green": (0.28, 0.56, 0.22),
    "ifisc": ifisc_green,
    "amber": (0.82, 0.48, 0.08),
    "purple": (0.44, 0.32, 0.62),
    "gray": (0.38, 0.38, 0.40),
}

ABLATION_COLORS = [
    thesis_red,
    (0.85, 0.45, 0.5),
    thesis_blue,
    (0.45, 0.65, 0.88),
    (0.6, 0.8, 0.55),
    ifisc_green,
]


def has_latex():
    return shutil.which("latex") is not None


def pct_str():
    return r"\%" if has_latex() else "%"


def paper_rc(base_rc=None, **overrides):
    rc = dict(RC_PARAMS if base_rc is None else base_rc)
    if not has_latex():
        rc.update({
            "text.usetex": False,
            "font.family": "serif",
            "font.serif": ["DejaVu Serif"],
            "mathtext.fontset": "stix",
        })
        rc.pop("text.latex.preamble", None)
    rc.update(overrides)
    return rc


def save_prx_figure(fig, png_path, extra_png_path=None, png_dpi=300):
    for p in (png_path, extra_png_path):
        if p:
            os.makedirs(os.path.dirname(p), exist_ok=True)
            fig.savefig(p, dpi=png_dpi, bbox_inches="tight", transparent=True)
    plt.close(fig)


def beyond_ipc_r2_map(r2_pct):
    """Unified lenient R^2 (%) -> [0, 1] scale for Beyond-IPC full-range heatmaps.

    Keeps 0-85% nearly linear (black -> blue -> green, no excessive black),
    turns warm orange around 90-95%, reddish by 97-99%, and shades smoothly
    from bright red (99.0%) to deep crimson (99.9%) so high-R^2 linear regions
    remain visibly reddish while still resolving 99.0-99.9% structure.
    """
    import numpy as np
    xp = np.array([0.0, 45.0, 75.0, 90.0, 95.0, 99.0, 99.6, 99.9], dtype=np.float64)
    fp = np.array([0.00, 0.42, 0.70, 0.84, 0.91, 0.955, 0.982, 1.00], dtype=np.float64)
    a = np.asarray(r2_pct, dtype=np.float64)
    out = np.interp(np.clip(a, 0.0, 99.9), xp, fp)
    return np.where(np.isfinite(a), out, np.nan)


BEYOND_IPC_R2_TICK_VALS = [0.0, 25.0, 50.0, 75.0, 90.0, 99.0]
BEYOND_IPC_R2_TICK_LABELS = ["0", "25", "50", "75", "90", "99"]
