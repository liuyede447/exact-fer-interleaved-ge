"""Data figures 3-7 of the manuscript (figures 1-2 are TikZ, see ../manuscript/figs).

Every number plotted is read from ../results or recomputed by the exact solvers in this
folder; nothing is typed in by hand.  Sizes are the printed sizes in the Elsevier CAS
double-column layout (176.5 mm text width), so the figures are included at 100 %.

Colour semantics, fixed across all figures (validated for colour-vision deficiency):
  EXACT  #00897B  the exact FER / the method of this paper
  APPROX #C4472F  the independence approximation and its consequences
  AUX    #5B5FC7  other methods (chronological recursion, list decoder)
  REF    grey     reference information
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm, TwoSlopeNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
OUT = HERE.parent / "results" / "figs_previous"  # superseded set; the manuscript figures come from image2.6/ and fig6_unified.py
OUT.mkdir(exist_ok=True)
if not OUT.parent.exists():  # stand-alone code release: write to ../figures
    OUT = HERE.parent / "figures"
sys.path.insert(0, str(HERE))

EXACT, EXACT_DK, EXACT_LT = "#00897B", "#00574E", "#BFE3DD"
APPROX, APPROX_LT = "#C4472F", "#F3D3CC"
AUX = "#5B5FC7"
REF, REF_DK = "#B7C2C6", "#8A979C"
INK, INK2, GRID, AXIS = "#1A1A1A", "#5F6B70", "#E6E9EA", "#9AA5AA"

COL1, COL2 = 3.35, 6.84  # inch; COL2 = cas-dc 	extwidth (494.5 pt), so figures print at 100 %

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7.5,
    "axes.linewidth": 0.6, "axes.edgecolor": AXIS, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "xtick.major.size": 3, "ytick.major.size": 3,
    "xtick.minor.size": 1.6, "ytick.minor.size": 1.6, "xtick.direction": "out", "ytick.direction": "out",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.5,
    "axes.axisbelow": True, "lines.linewidth": 1.6, "lines.solid_capstyle": "round",
    "legend.frameon": False, "legend.handlelength": 2.4, "legend.columnspacing": 1.6,
    "savefig.dpi": 300, "pdf.fonttype": 42,
})


# --------------------------------------------------------------------------- helpers
def panel(ax, letter, title="", x=0.0):
    ax.set_title(rf"$\bf{{{letter}}}$  {title}", loc="left", pad=5, x=x)


def logy(ax, subs=(1, 2, 5)):
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=subs))
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(1, 10)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())


def logx(ax, subs=(1, 2, 5)):
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=subs))
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(1, 10)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)


def rows(name):
    return list(csv.DictReader(open(RES / name, encoding="utf-8")))


def depth_polys():
    """{(code, L_B): (F, lam, A)} from depth_coeffs.csv."""
    out = {}
    for r in rows("depth_coeffs.csv"):
        out[(r["code"], float(r["L_B"]))] = (int(r["F"]), float(r["lam"]), np.array(json.loads(r["A"])))
    return out


def fer_of_D(F, lam, A, Ds):
    return 1 - np.polyval(A[::-1], lam ** (np.asarray(Ds, float) - F + 1))


# --------------------------------------------------------------------------- Fig. 3
def fig_runtime():
    data = rows("runtime.csv")
    codes = [("Hamming(7,4)", 1), ("BCH(15,7)", 2), ("Golay(23,12)", 3), ("BCH(31,21)", 2), ("BCH(63,51)", 2)]
    fig, axs = plt.subplots(2, 3, figsize=(COL2, 4.1))
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.095, top=0.875, wspace=0.26, hspace=0.62)
    axs = axs.ravel()
    for k, (ax, letter, (code, t)) in enumerate(zip(axs, "abcde", codes)):
        rr = [r for r in data if r["code"] == code]
        F = np.array([int(r["F"]) for r in rr])
        dp = np.array([float(r["dp_s"]) for r in rr])
        po = np.array([float(r["poly_s"]) for r in rr])
        st = np.array([float(r["dp_states"]) for r in rr])
        ok = np.isfinite(dp)
        ax.plot(F[ok], np.maximum(dp[ok], 1e-4), color=AUX, marker="o", ms=3.6, mec="white", mew=0.5, lw=1.4)
        ax.plot(F, po, color=EXACT, marker="s", ms=3.4, mec="white", mew=0.5, lw=1.6)
        for f, s_ in zip(F[~ok], st[~ok]):
            ax.plot([f], [1.2e3], marker="x", ms=4.5, mew=1.1, color=AUX, clip_on=False)
            e = int(np.floor(np.log10(s_)))
            ax.annotate(rf"${s_ / 10 ** e:.1f}\times10^{{{e}}}$", (f, 1.2e3), xytext=(0, -5),
                        textcoords="offset points", ha="center", va="top", fontsize=7, color=AUX)
        ax.set_yscale("log"); logy(ax, subs=(1,))
        ax.set_ylim(5e-4, 1.5e3)
        ax.set_xlim(0, F.max() * 1.15)
        ax.set_xlabel("frame size $F$")
        if k % 3 == 0:
            ax.set_ylabel("running time (s)")
        panel(ax, letter, f"{code}, $t={t}$")
    # (f) scaling with the code length at F = 8
    ax = axs[5]
    ns = rows("n_scaling.csv")
    n = np.array([int(r["n"]) for r in ns]); sec = np.array([float(r["seconds"]) for r in ns])
    ax.plot(n, sec, color=EXACT, marker="s", ms=3.4, mec="white", mew=0.5, lw=1.6)
    ref = sec[-2] * (n / n[-2]) ** 7
    ax.plot(n, ref, color=REF_DK, lw=0.9, ls=(0, (3, 2)))
    ax.text(44, sec[-2] * (40 / n[-2]) ** 7 * 0.7, r"$\propto n^7$", fontsize=7, color=INK2, ha="left", va="top")
    for r_, x, y in zip(ns, n, sec):
        if int(r_["n"]) in (63, 127):
            ax.annotate(f"{float(r_['peak_mb']):.0f} MB", (x, y), xytext=(-4, 3), textcoords="offset points",
                        ha="right", va="bottom", fontsize=7, color=INK2)
    ax.set_xscale("log"); ax.set_yscale("log"); logy(ax, subs=(1,))
    ax.set_xticks([7, 15, 31, 63, 127]); ax.set_xticklabels(["7", "15", "31", "63", "127"])
    from matplotlib.ticker import NullLocator
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_ylim(2e-3, 5e3)
    ax.set_xlabel("code length $n$")
    panel(ax, "f", "lumped method, $F=8$")
    keys = [Line2D([], [], color=EXACT, marker="s", ms=3.4, mec="white", lw=1.6, label="lumped method (this paper)"),
            Line2D([], [], color=AUX, marker="o", ms=3.6, mec="white", lw=1.4,
                   label=r"chronological recursion, $2(t+1)^F$ states"),
            Line2D([], [], color=AUX, marker="x", ls="none", ms=4.5, mew=1.1,
                   label="recursion not executed (states needed)")]
    fig.legend(handles=keys, loc="upper center", ncol=3, bbox_to_anchor=(0.53, 1.0))
    save(fig, "fig3_runtime")


# --------------------------------------------------------------------------- Fig. 4
def fig_indep():
    from matplotlib.gridspec import GridSpec
    grid = rows("indep_grid.csv")
    fig = plt.figure(figsize=(COL2, 2.55))
    gs = GridSpec(1, 6, figure=fig, width_ratios=[2.35, 0.62, 1, 1, 1, 1], left=0.07, right=0.915,
                  bottom=0.17, top=0.86, wspace=0.12)
    # (a) curves for the extreme case
    ax = fig.add_subplot(gs[0, 0])
    import advanced_compute as ac
    from poly_exact import fer_poly_stride
    n, t, F, L = 7, 1, 32, 1024
    Ds = np.unique(np.round(np.geomspace(F, 64 * F, 60) / F).astype(int) * F)
    ex = 100 * np.array([fer_poly_stride(n, t, D, F, 1, L) for D in Ds])
    ind = 100 * np.array([1 - (1 - ac.exact_cwer_dp(n, t, D, ac.PG_BASE, ac.PB_BASE, ac.PBAR_BASE, L)) ** F
                          for D in Ds])
    ax.fill_between(Ds, ex, ind, color=APPROX_LT, lw=0, zorder=1)
    ax.plot(Ds, ind, color=APPROX, lw=1.6, ls=(0, (4, 1.8)), zorder=3)
    ax.plot(Ds, ex, color=EXACT, lw=1.8, zorder=4)
    i_ex, i_ind = int(np.argmin(ex)), int(np.argmin(ind))
    ax.plot([Ds[i_ex]], [ex[i_ex]], "o", ms=4.5, color=EXACT, mec="white", mew=0.7, zorder=5)
    ax.plot([Ds[i_ind]], [ind[i_ind]], "o", ms=4.5, color=APPROX, mec="white", mew=0.7, zorder=5)
    ax.annotate(f"exact best: $D={Ds[i_ex]}$", (Ds[i_ex], ex[i_ex]), xytext=(4, -9), textcoords="offset points",
                fontsize=7, color=EXACT_DK)
    ax.annotate(f"estimate's best: $D={Ds[i_ind]}$", (Ds[i_ind], ind[i_ind]), xytext=(2, -9),
                textcoords="offset points", fontsize=7, color=APPROX, ha="right")
    ax.annotate("", (Ds[0], ind[0]), (Ds[0], ex[0]),
                arrowprops=dict(arrowstyle="<->", color=INK2, lw=0.7, shrinkA=1, shrinkB=1))
    ax.text(Ds[0] * 1.12, np.sqrt(ind[0] * ex[0]), f"{ind[0] / ex[0]:.1f}$\\times$", fontsize=8, color=INK,
            va="center", weight="bold")
    ax.text(Ds[2], ind[2] * 1.1, r"estimate $1-(1-\mathrm{CWER})^F$", fontsize=7, color=APPROX,
            ha="left", va="bottom")
    ax.text(Ds[-1], ex[-1] / 1.12, "exact FER", fontsize=7, color=EXACT_DK, ha="right", va="top")
    ax.set_xscale("log"); ax.set_yscale("log"); logy(ax); logx(ax)
    ax.set_xlim(Ds[0] / 1.1, Ds[-1] * 1.1); ax.set_ylim(4, 90)
    ax.set_xlabel("interleaving depth $D$"); ax.set_ylabel("frame error rate (%)")
    panel(ax, "a", f"Hamming(7,4), $F={F}$, $L_B={L}$")
    # (b-e) overestimate factor over (D/F, L_B)
    cmap = LinearSegmentedColormap.from_list("approx", ["#FBEEEA", "#EBA493", APPROX, "#6E1E10"])
    norm = LogNorm(1, 12)
    Ls = sorted({float(r["L_B"]) for r in grid if 16 <= float(r["L_B"]) <= 1024})
    Ms = sorted({int(r["m"]) for r in grid})
    codes = ["Hamming(7,4)", "BCH(15,7)", "Golay(23,12)", "BCH(31,21)"]
    for k, (code, letter) in enumerate(zip(codes, "bcde")):
        ax = fig.add_subplot(gs[0, 2 + k])
        Z = np.full((len(Ls), len(Ms)), np.nan)
        for r in grid:
            if r["code"] == code and float(r["L_B"]) in Ls:
                Z[Ls.index(float(r["L_B"])), Ms.index(int(r["m"]))] = float(r["ratio"])
        Fc = next(int(r["F"]) for r in grid if r["code"] == code)
        im = ax.imshow(Z, origin="lower", aspect="auto", cmap=cmap, norm=norm, interpolation="nearest")
        ax.grid(False)
        ax.set_xticks(range(len(Ms))); ax.set_xticklabels([str(m) if m in (1, 4, 16, 64) else "" for m in Ms])
        ax.set_yticks(range(len(Ls)))
        ax.set_yticklabels([f"{L:g}" if L in (16, 64, 256, 1024) else "" for L in Ls] if k == 0 else [])
        ax.tick_params(length=2)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xlabel("$D/F$")
        if k == 0:
            ax.set_ylabel("mean burst length $L_B$")
            ax.add_patch(plt.Rectangle((-0.5, Ls.index(1024.0) - 0.5), 1, 1, fill=False, ec=INK, lw=1.0))
        hi = np.nanmax(Z)
        ax.set_title(rf"$\bf{{{letter}}}$ {code}" + "\n" + rf"$F={Fc}$, max {hi:.1f}$\times$", loc="left",
                     pad=4, fontsize=7.5)
    cax = fig.add_axes([0.93, 0.17, 0.012, 0.69])
    cb = fig.colorbar(im, cax=cax, ticks=[1, 2, 4, 8, 12])
    cb.ax.set_yticklabels(["1", "2", "4", "8", "12"]); cb.outline.set_visible(False)
    cb.ax.tick_params(length=2, labelsize=7)
    cb.set_label("overestimate factor (estimate / exact)", fontsize=7.5)
    save(fig, "fig4_indep")


# --------------------------------------------------------------------------- Fig. 5
def fig_depth():
    from matplotlib.gridspec import GridSpec
    polys = depth_polys()
    fig = plt.figure(figsize=(COL2, 2.75))
    gs = GridSpec(1, 6, figure=fig, width_ratios=[2.1, 1.12, 1, 1, 1, 1], left=0.07, right=0.905,
                  bottom=0.16, top=0.85, wspace=0.12)
    # (a) the mechanism: Hamming(7,4), F = 32
    ax = fig.add_subplot(gs[0, 0])
    code, F = "Hamming(7,4)", 32
    Ds = np.arange(F, 2049)
    shades = {64.0: "#7CC3B8", 256.0: EXACT, 1024.0: EXACT_DK}
    ends = []
    for L, col in shades.items():
        _, lam, A = polys[(code, L)]
        f = 100 * fer_of_D(F, lam, A, Ds)
        ax.plot(Ds, f, color=col, lw=1.7)
        im = int(np.argmax(f))
        if 0 < im < len(Ds) - 1:
            ax.plot([Ds[im]], [f[im]], marker="v", ms=4.2, color=col, mec="white", mew=0.5, zorder=5)
        for i in (0, -1):
            ax.plot([Ds[i]], [f[i]], "o", ms=4.5, color=col, mec="white", mew=0.7, zorder=6)
        best = 0 if f[0] < f[-1] else -1
        ax.plot([Ds[best]], [f[best]], "o", ms=7.5, mfc="none", mec=col, mew=1.0, zorder=6)
        ends.append((f[-1], L, col))
    ends.sort()
    ys = [e[0] for e in ends]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + 0.62)
    for (y0, L, col), yl in zip(ends, ys):
        ax.annotate(f"$L_B={int(L)}$", (2048, y0), xytext=(2048 * 1.32, yl), textcoords="data", va="center",
                    fontsize=7, color=INK, annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.8, shrinkA=0, shrinkB=4))
    ax.set_xscale("log"); logx(ax)
    ax.set_xlim(F / 1.12, 2048 * 1.12); ax.set_ylim(4.5, 10.8)
    ax.set_xlabel("interleaving depth $D$  ($D_{\\max}=2048$)"); ax.set_ylabel("frame error rate (%)")
    ax.text(0.03, 0.04, "$\\bullet$ endpoints  $\\bigcirc$ optimum  $\\blacktriangledown$ interior maximum",
            transform=ax.transAxes, fontsize=7, color=INK2)
    panel(ax, "a", "Hamming(7,4), $F=32$")
    # (b-e) which endpoint wins, over (D_max, L_B)
    cmap = LinearSegmentedColormap.from_list("ends", [AUX, "#C9CAEE", "#F4F5F5", "#A9D8D0", EXACT])
    norm = TwoSlopeNorm(0, -2, 2)
    codes = [("Hamming(7,4)", 32), ("BCH(15,11)", 12), ("BCH(15,7)", 18), ("Golay(23,12)", 11)]
    Ls = sorted({L for (c, L) in polys})
    for k, ((code, F), letter) in enumerate(zip(codes, "bcde")):
        ax = fig.add_subplot(gs[0, 2 + k])
        Dm = np.unique(np.round(np.geomspace(F + 1, 2048, 70)).astype(int))
        Z = np.zeros((len(Ls), len(Dm)))
        for i, L in enumerate(Ls):
            _, lam, A = polys[(code, L)]
            allD = np.arange(F, 2049)
            f = fer_of_D(F, lam, A, allD)
            for j, d in enumerate(Dm):
                seg = f[: d - F + 1]
                # sanity: the minimum over F..D_max is attained at an endpoint (certified in results)
                assert seg.min() >= min(seg[0], seg[-1]) - 1e-15
                Z[i, j] = np.log2(seg[0] / seg[-1])  # > 0: deep end better
        Xe = np.concatenate([[F], np.sqrt(Dm[:-1] * Dm[1:]), [2048 * 1.05]])
        Ye = np.concatenate([[Ls[0] / 2 ** 0.25], np.sqrt(np.array(Ls[:-1]) * np.array(Ls[1:])), [Ls[-1] * 2 ** 0.25]])
        mesh = ax.pcolormesh(Xe, Ye, Z, cmap=cmap, norm=norm, shading="flat", rasterized=True)
        ax.contour(Dm, Ls, Z, levels=[0], colors=INK, linewidths=0.8)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.grid(False)
        ax.set_xticks([10, 100, 1000]); ax.set_xticklabels(["10", "100", "1000"])
        ax.xaxis.set_minor_formatter(NullFormatter())
        from matplotlib.ticker import NullLocator
        ax.xaxis.set_minor_locator(NullLocator()); ax.yaxis.set_minor_locator(NullLocator())
        ax.set_yticks([8, 64, 512, 4096])
        ax.set_yticklabels(["8", "64", "512", "4096"] if k == 0 else [])
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(length=2)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xlabel("$D_{\\max}$")
        if k == 0:
            ax.set_ylabel("mean burst length $L_B$")
        ax.set_title(rf"$\bf{{{letter}}}$ {code}" + "\n" + f"$F={F}$", loc="left", pad=4, fontsize=7.5)
    cax = fig.add_axes([0.925, 0.16, 0.012, 0.69])
    cb = fig.colorbar(mesh, cax=cax, ticks=[-2, -1, 0, 1, 2])
    cb.ax.set_yticklabels(["$-2$", "$-1$", "0", "+1", "+2"]); cb.outline.set_visible(False)
    cb.ax.tick_params(length=2, labelsize=7)
    cb.set_label(r"$\log_2[\mathrm{FER}(F)/\mathrm{FER}(D_{\max})]$", fontsize=7.5)
    cb.ax.text(2.6, 1.02, "$D=D_{\\max}$\nbest", transform=cb.ax.transAxes, fontsize=7, color=EXACT_DK,
               ha="center", va="bottom")
    cb.ax.text(2.6, -0.02, "$D=F$\nbest", transform=cb.ax.transAxes, fontsize=7, color=AUX, ha="center", va="top")
    save(fig, "fig5_depth")


# --------------------------------------------------------------------------- Fig. 6
def fig_design():
    rr = [r for r in rows("crosslayer_design.csv")
          if float(r["fer_true_at_indep"]) > 1.01 * float(r["fer_exact"])]
    short = {"Hamming(7,4)": "Hamming(7,4)", "BCH(15,11)": "BCH(15,11)", "BCH(15,7)": "BCH(15,7)",
             "Golay(23,12)": "Golay(23,12)"}
    labels, prev = [], None
    for r in rr:
        c = short[r["code"]]
        labels.append((c if c != prev else "") + f"  $L_B$={r['L_B']}, $D_{{\\max}}$={r['D_max']}")
        prev = c
    y = np.arange(len(rr))[::-1]
    fe = np.array([100 * float(r["fer_exact"]) for r in rr])
    ft = np.array([100 * float(r["fer_true_at_indep"]) for r in rr])
    fp = np.array([100 * float(r["fer_pred_indep"]) for r in rr])
    lat = np.array([float(r["latency_ratio"]) for r in rr])
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(COL2, 2.75), gridspec_kw=dict(width_ratios=[2.2, 1]))
    fig.subplots_adjust(left=0.235, right=0.985, bottom=0.15, top=0.83, wspace=0.08)
    for yi, a, b, c in zip(y, fe, ft, fp):
        ax.plot([a, b], [yi, yi], color=REF, lw=2.4, solid_capstyle="butt", zorder=1)
        ax.plot([b, c], [yi, yi], color=APPROX, lw=0.7, ls=(0, (1.5, 1.5)), zorder=1)
    ax.plot(fe, y, "o", ms=5.5, color=EXACT, mec="white", mew=0.7, zorder=3)
    ax.plot(ft, y, "o", ms=5.5, color=APPROX, mec="white", mew=0.7, zorder=3)
    ax.plot(fp, y, "D", ms=4.0, mfc="white", mec=APPROX, mew=1.0, zorder=3)
    for yi, a, b in zip(y, fe, ft):
        ax.text(b * 1.06, yi + 0.32, f"{b / a:.2f}$\\times$", fontsize=7, color=APPROX, va="center")
    ax.set_xscale("log"); logx(ax)
    ax.set_xlim(4, 70)
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=7)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.5); ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("frame error rate (%)")
    panel(ax, "a", "FER: exact optimum vs. the depth the estimate picks", x=-0.02)
    bx.barh(y, lat, height=0.5, color=APPROX, alpha=0.85, zorder=2)
    for yi, v in zip(y, lat):
        bx.text(v * 1.12, yi, f"{v:g}$\\times$", va="center", fontsize=7, color=INK)
    bx.set_xscale("log"); bx.set_xlim(1, 900)
    bx.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    bx.set_yticks(y); bx.set_yticklabels([]); bx.tick_params(axis="y", length=0)
    bx.grid(axis="x", color=GRID, lw=0.5); bx.grid(axis="y", visible=False)
    bx.spines["left"].set_visible(False)
    bx.set_xlabel(r"interleaving delay, $D_{\mathrm{ind}}/D_{\mathrm{ex}}$")
    panel(bx, "b", "extra delay")
    keys = [Line2D([], [], color=EXACT, marker="o", ls="none", ms=5.5, mec="white", label="exact optimum"),
            Line2D([], [], color=APPROX, marker="o", ls="none", ms=5.5, mec="white",
                   label="true FER at the estimate's depth"),
            Line2D([], [], color=APPROX, marker="D", ls="none", ms=4, mfc="white", mew=1.0,
                   label="FER predicted by the estimate")]
    fig.legend(handles=keys, loc="upper center", ncol=3, bbox_to_anchor=(0.6, 1.0))
    save(fig, "fig6_design")


# --------------------------------------------------------------------------- Fig. 7
def fig_grand():
    fig, axs = plt.subplots(1, 2, figsize=(COL2, 2.6))
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.165, top=0.78, wspace=0.2)
    solid = [r for r in rows("grand_solid_results.csv") if r["code"] == "BCH(63,45)"]
    soft = [r for r in rows("grand_pb_sweep.csv") if float(r["p_b"]) == 0.3 and float(r["p_g"]) == 1e-3]
    vd = [r for r in rows("grand_verdicts.csv") if r["code"] == "BCH(31,21)" and float(r["p_b"]) == 0.3 and float(r["p_g"]) == 1e-3]
    assert all(r["vs_DF"] == "-" for r in vd)  # ideal decoder certified worse everywhere
    assert [r["L_B"] for r in rows("grand_bounds_solid.csv") if r["code"] == "BCH(63,45)" and r["vs_best"] == "+"][:2] == ["8", "16"]
    series = [("gk", "likelihood-ordered list decoder, no interleaver", AUX, "-", "o", 1.8),
              ("fer_bd_d1", "BD decoding, no interleaver", REF_DK, (0, (1, 1.5)), "s", 1.3),
              ("fer_bd_dF", "BD decoding, $D=F$", EXACT, (0, (4, 1.8)), "^", 1.5),
              ("fer_bd_best", r"BD decoding, best $D\leq2048$", EXACT_DK, "-", "D", 1.5)]
    specs = [(axs[0], soft, "a", "soft bursts: BCH(31,21), $F=6$, $p_B=0.3$", "fer_list_all"),
             (axs[1], solid, "b", "solid bursts: BCH(63,45), $F=3$, $p_B=1$", "fer_Kall")]
    for ax, rr, letter, title, gk in specs:
        L = np.array([float(r["L_B"]) for r in rr])
        for key, lab, col, ls, mk, lw in series:
            yv = np.array([100 * float(r[gk if key == "gk" else key]) for r in rr])
            ax.plot(L, yv, color=col, ls=ls, lw=lw, marker=mk, ms=3.8 if mk != "D" else 3.2,
                    mec="white", mew=0.5, label=lab, zorder=4 if key == "gk" else 3)
        ax.set_xscale("log", base=2); ax.set_yscale("log"); logy(ax)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))
        ax.set_xlim(L[0] / 1.25, L[-1] * 1.25)
        ax.set_xlabel("mean burst length $L_B$")
        panel(ax, letter, title)
    ax = axs[0]
    ax = axs[1]
    ax.axvspan(8 / 1.25, 16 * 2 ** 0.5, color="#EEEEFA", lw=0, zorder=0)
    ax.set_ylim(0.5, 30)
    ax.text(7.0, 4.6, "list decoder\nbest", fontsize=7, color=AUX, va="center", ha="left")
    axs[0].set_ylabel("frame error rate (%)")
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    save(fig, "fig7_grand")


if __name__ == "__main__":
    which = sys.argv[1:] or ["runtime", "indep", "depth", "design", "grand"]
    for w in which:
        globals()[f"fig_{w}"]()
    print("ok")
