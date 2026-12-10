"""Shared print-sized figure styles and reproducible export."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PathCollection
from matplotlib.text import Text
from matplotlib.ticker import NullLocator
from matplotlib.transforms import Bbox
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "figures"
WIDTH = 176.5
INK = "#212326"
MUTED = "#505258"
EXACT = "#2866A4"
ACCENT = "#BC4F46"
SHALLOW = "#7756A1"  # D=F, the shallow endpoint
SECONDARY = "#288172"
RULE = "#C9C9C8"
GRID = "#E7E7E5"
PALE = "#F3F6FA"
BAD = "#F2D3C9"
FRAME_TINT = "#ECF4FB"

plt.rcParams.update({
    "font.family": "Arial", "font.size": 8, "text.color": INK,
    "axes.labelcolor": INK, "axes.edgecolor": MUTED, "axes.linewidth": .6,
    "axes.titlesize": 9, "axes.titleweight": "normal", "axes.titlepad": 7,
    "axes.spines.right": False, "axes.spines.top": False,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.major.width": .6, "ytick.major.width": .6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "legend.frameon": False,
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.facecolor": "white",
})

def rows(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

def values(records, key):
    return np.array([float(record[key]) for record in records])

def fig_mm(height, width=WIDTH):
    return plt.figure(figsize=(width / 25.4, height / 25.4))

def axes_mm(fig, x, y, width, height):
    w, h = fig.get_size_inches() * 25.4
    return fig.add_axes([x / w, y / h, width / w, height / h])

def title(ax, letter, label):
    ax.set_title(rf"$\bf{{{letter}}}$  {label}", loc="left")

def ticks(ax, vals, direction="x", labels=None):
    axis = getattr(ax, f"{direction}axis")
    axis.set_minor_locator(NullLocator())
    getattr(ax, f"set_{direction}ticks")(vals, [f"{v:g}" for v in vals] if labels is None else labels)

def grid(ax, direction="y"):
    ax.set_axisbelow(True)
    ax.grid(axis=direction, color=GRID, lw=.55)

def curve(ax, x, y, color, marker="o", ls="-", **kwargs):
    return ax.plot(x, y, color=color, marker=marker, ls=ls, lw=1.35,
                   ms=4, mec="white", mew=.55, **kwargs)[0]

def check_plot_labels(fig, name):
    """Check visible plot markers against legend and annotation text bounds."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    pixel_per_pt = fig.dpi/72
    for ax in fig.axes:
        labels = [(Text.get_window_extent(text, renderer), text.get_text())
                  for text in ax.texts if text.get_text()]
        legend = ax.get_legend()
        if legend is not None:
            labels.append((legend.get_window_extent(renderer), "legend"))
        if not labels:
            continue
        markers = []
        for series in ax.collections:
            if not isinstance(series, PathCollection) or not len(series.get_sizes()):
                continue
            points = series.get_offset_transform().transform(series.get_offsets())
            radii = .5*pixel_per_pt*np.sqrt(np.resize(series.get_sizes(), len(points)))
            markers.extend(zip(points, radii))
        for line in ax.lines:
            if line.get_marker() not in (None, "", "None", " "):
                points = line.get_transform().transform(line.get_xydata())
                markers.extend((point, .5*pixel_per_pt*line.get_markersize()) for point in points)
        for (x, y), radius in markers:
            if not ax.bbox.contains(x, y):
                continue
            point_box = Bbox.from_bounds(x-radius, y-radius, 2*radius, 2*radius)
            for bounds, text in labels:
                assert not bounds.overlaps(point_box), (name, "label touches a plotted marker", text)

def export(fig, name):
    check_plot_labels(fig, name)
    OUT.mkdir(exist_ok=True)
    for suffix in ("pdf", "svg", "png"):
        fig.savefig(OUT / f"{name}.{suffix}", dpi=600)
    plt.close(fig)
