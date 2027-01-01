"""
Standard graph formatting for FinancePy examples.
"""

import re
import shutil
import subprocess

import matplotlib as mpl
from cycler import cycler


COLORS = [
    "#4477AA",
    "#EE6677",
    "#228833",
    "#CCBB44",
    "#66CCEE",
    "#AA3377",
    "#BBBBBB",
]

LINESTYLES = [
    "-",
    "--",
    "-.",
    ":",
    "-",
    "--",
    "-.",
]

PLOT_CYCLER = cycler(color=COLORS) + cycler(linestyle=LINESTYLES)


# What matplotlib needs to draw text with LaTeX in this style. It loads the first
# three packages itself and the others are in the preamble below.
LATEX_PROGRAMS = ("latex", "dvipng", "kpsewhich")
LATEX_PACKAGES = (
    "type1cm.sty",
    "type1ec.sty",
    "underscore.sty",
    "bera.sty",
    "amsmath.sty",
    "amssymb.sty",
)


def _latex_is_installed():
    """Check that LaTeX is there with the programs and packages a plot needs."""
    if not all(shutil.which(name) for name in LATEX_PROGRAMS):
        return False

    # kpsewhich is part of LaTeX and fails if one of the packages is missing
    try:
        search = subprocess.run(
            ["kpsewhich", *LATEX_PACKAGES],
            stdin=subprocess.DEVNULL,
            capture_output=True,
        )
    except OSError:
        return False

    return search.returncode == 0


def percent_label(label):
    """Escape the percent signs of a plot label if LaTeX draws the text.

    A percent sign starts a comment in LaTeX, so the rest of the label is lost.
    """
    if mpl.rcParams["text.usetex"]:
        return re.sub(r"(?<!\\)%", r"\\%", label)
    return label


def set_plot_style():
    """Apply the standard FinancePy plotting style.

    The text is drawn with LaTeX if everything it needs is installed. This runs
    when FinancePy is imported, so without the check every plot of the user would
    fail on a machine that doesn't have LaTeX or misses one of the packages.
    """

    mpl.rcParams.update(
        {
            #            "text.usetex": True,
            #            "font.family": "DejaVu Sans",
            #            "font.family": "serif",
            #            "font.serif": ["Computer Modern Roman"],

            # Typography
            "text.usetex": _latex_is_installed(),
            "font.family": "serif",
            "text.latex.preamble": r"""
                \usepackage[T1]{fontenc}
                \usepackage{bera}
                \usepackage{amsmath}
                \usepackage{amssymb}
            """,

            "mathtext.fontset": "dejavusans",
            "font.size": 10,

            "figure.figsize": (5, 3),  # inches
            "figure.dpi": 150,
            "figure.constrained_layout.use": True,

            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "axes.labelsize": 10,
            "axes.titlesize": 10,
            "axes.titlepad": 6,
            "axes.prop_cycle": PLOT_CYCLER,
            "axes.grid": True,

            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,

            "grid.linewidth": 0.5,
            "grid.alpha": 0.25,

            "legend.frameon": False,
            "legend.fontsize": 10,

            "lines.linewidth": 1.5,
            "lines.markersize": 4,

            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,

            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def set_small_plot_style():
    """Apply the FinancePy style for side-by-side figures."""

    set_plot_style()

    mpl.rcParams.update(
        {
            "figure.figsize": (2.65, 2.2),
            "font.size": 9,

            "axes.labelsize": 8,
            "axes.titlesize": 9,
            "axes.titlepad": 4,

            "xtick.labelsize": 7,
            "ytick.labelsize": 7,

            "legend.fontsize": 7,
            "legend.handlelength": 1.5,
            "legend.labelspacing": 0.3,

            "lines.linewidth": 1.2,
            "lines.markersize": 3,
            "grid.linewidth": 0.4,

            "figure.constrained_layout.use": True,
            "figure.constrained_layout.h_pad": 0.04,
            "figure.constrained_layout.w_pad": 0.04,

            "savefig.bbox": None,

        }
    )
