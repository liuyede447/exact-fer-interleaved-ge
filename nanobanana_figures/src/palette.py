"""Unified scientific visualization design system for the refactored figure suite.

Design standards:
- Elsevier Physical Communication (CAS double-column 176.5 mm) & Nature / IEEE TCOM (180 mm)
- Colorblind-safe editorial palette (Okabe-Ito inspired, high luminance contrast in grayscale)
- Strict semantic color binding across all 9 figures + graphical abstract:
    EXACT   (#006D77)  Exact joint FER / lumped algorithm / deep interleaving winner
    APPROX  (#C84B31)  Independence approximation / overestimation / error / penalty
    AMBER   (#D48817)  Shallow intra-frame optimum (D = F) / backoff wait window
    COMP    (#5254A3)  Competing methods (chronological recursion, GRAND list decoder)
    SLATE   (#5C6770)  Reference baselines, bad-state channel intervals, secondary ink
"""
from __future__ import annotations

from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter, NullLocator
import numpy as np

# --------------------------------------------------------------------------- paths
SRC_DIR = Path(__file__).resolve().parent
NB_ROOT = SRC_DIR.parent
REPO_ROOT = NB_ROOT.parent
RES_DIR = REPO_ROOT / "results"
CODE_DIR = REPO_ROOT / "code"
FIG_DIR = NB_ROOT / "figures"
AUDIT_DIR = NB_ROOT / "audit_contact_sheets"

# --------------------------------------------------------------------------- semantic palette
EXACT = "#006D77"      # deep petrol teal
EXACT_DK = "#00464D"
EXACT_MD = "#459AA3"
EXACT_LT = "#CFE7EA"
EXACT_BG = "#EDF6F7"

APPROX = "#C84B31"     # vermillion terracotta
APPROX_DK = "#8C2C18"
APPROX_MD = "#DE8470"
APPROX_LT = "#F6DDD6"
APPROX_BG = "#FCF2EF"

AMBER = "#D48817"      # warm ochre amber (D=F regime, wait window)
AMBER_DK = "#8F5706"
AMBER_MD = "#E7B463"
AMBER_LT = "#FBE9CC"
AMBER_BG = "#FDF6EA"

COMP = "#5254A3"       # slate indigo (chronological DP, GRAND list decoder)
COMP_DK = "#333573"
COMP_LT = "#E2E3F4"
COMP_BG = "#F2F3FA"

INK = "#1B2024"
INK2 = "#55606A"
SLATE = "#8C98A2"
SLATE_LT = "#CBD4DA"
GRID = "#E7ECEF"
SURFACE = "#F6F8FA"
WHITE = "#FFFFFF"

# Print dimensions (inches) at 100% scale
MM_TO_IN = 1.0 / 25.4
W_DOUBLE = 180.0 * MM_TO_IN   # 7.087 in (Nature / CAS full width)
W_SINGLE = 88.0 * MM_TO_IN    # 3.465 in

# Perceptually ordered colormaps
CMAP_ERROR = LinearSegmentedColormap.from_list(
    "nb_error", ["#FBF4F1", "#F2C5B6", "#DE7A60", "#B83B22", "#6A1809"]
)
CMAP_PHASE = LinearSegmentedColormap.from_list(
    "nb_phase",
    [AMBER_DK, AMBER, AMBER_LT, "#F8F9FA", EXACT_LT, EXACT, EXACT_DK],
)


def apply_style() -> None:
    """Configure publication-grade Matplotlib defaults (at 100% print width)."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "font.size": 8.0,
        "axes.titlesize": 8.2,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "legend.fontsize": 7.3,
        "axes.linewidth": 0.7,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.minor.width": 0.45,
        "ytick.minor.width": 0.45,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.minor.size": 1.6,
        "ytick.minor.size": 1.6,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.55,
        "axes.axisbelow": True,
        "lines.linewidth": 1.65,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "legend.frameon": False,
        "legend.handlelength": 2.2,
        "legend.columnspacing": 1.4,
        "legend.handletextpad": 0.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.facecolor": WHITE,
        "figure.facecolor": WHITE,
    })


def panel_label(ax, letter: str, title: str = "", x: float = 0.0, y: float = 1.04,
                title_offset: float = 0.0) -> None:
    """Nature-style lowercase bold panel tag + crisp regular subtitle."""
    if title:
        ax.set_title(rf"$\mathbf{{{letter}}}$  {title}", loc="left", pad=5.5,
                     x=x, fontsize=8.2, color=INK)
    else:
        ax.text(x, y, letter, transform=ax.transAxes, fontsize=9.5,
                fontweight="bold", color=INK, va="bottom", ha="left")


def fmt_log_y(ax, subs=(1, 2, 5)) -> None:
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=subs))
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(1, 10)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())


def fmt_log_x(ax, subs=(1, 2, 5)) -> None:
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=subs))
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(1, 10)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())


def fmt_pow10_y(ax) -> None:
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1,)))
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda v, _: f"$10^{{{int(round(np.log10(v)))}}}$" if v > 0 else "")
    )
    ax.yaxis.set_minor_formatter(NullFormatter())


def save_figure(fig, stem: str) -> None:
    """Export editable PDF, editable-text SVG, and 600 DPI PNG."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf", facecolor=WHITE)
    fig.savefig(FIG_DIR / f"{stem}.svg", facecolor=WHITE)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=600, facecolor=WHITE)
    plt.close(fig)
    print(f"Saved {stem}.{{pdf,svg,png}}")
