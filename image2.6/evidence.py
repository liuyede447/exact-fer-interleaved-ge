"""Figures 3–6. Every axis uses frozen source data or the saved depth polynomials."""
import json

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm, TwoSlopeNorm
from matplotlib.lines import Line2D
from math import floor, log10
from matplotlib.patches import Rectangle

from figure_style import (
    ACCENT, EXACT, INK, MUTED, RULE, SECONDARY, SHALLOW,
    axes_mm, curve, export, fig_mm, grid, rows, ticks, title, values,
)

CODES = ["Hamming(7,4)", "BCH(15,7)", "Golay(23,12)", "BCH(31,21)", "BCH(63,51)"]

def runtime():
    data = rows("runtime.csv")
    fig = fig_mm(78)
    a = axes_mm(fig, 15, 20, 44, 43)
    b = axes_mm(fig, 96, 20, 31, 43)
    c = axes_mm(fig, 145, 20, 27, 43)
    rr = [r for r in data if r["code"] == CODES[0]]
    f, chrono, lumped = [values(rr, k) for k in ("F", "dp_s", "poly_s")]
    p = curve(a, f, lumped, EXACT, "s", label="Lumped evaluation")
    q = curve(a, f, chrono, SECONDARY, "o", "--", label="Chronological recursion")
    a.set(yscale="log", ylabel="Measured time (s)", xlabel=r"Frame size $F$", xlim=(6, 34), ylim=(.0007, 170))
    ticks(a, [8, 16, 24, 32])
    ticks(a, [.001, .01, .1, 1, 10, 100], "y", ["0.001", "0.01", "0.1", "1", "10", "100"])
    title(a, "a", "Hamming(7,4)")
    grid(a)

    b.axvline(1, color=MUTED, lw=.75)
    for i, code in enumerate(CODES):
        group = [r for r in data if r["code"] == code and np.isfinite(float(r["dp_s"]))]
        speedup = values(group, "dp_s") / values(group, "poly_s")
        offsets = np.linspace(-.17, .17, len(group))
        b.scatter(speedup, i+offsets, c=np.where(speedup > 1, EXACT, SECONDARY), s=15,
                  edgecolor="white", linewidth=.4, zorder=3)
    b.set(xscale="log", xlim=(1e-4, 2e4), ylim=(4.55, -.55),
          xlabel=r"Time ratio $t_{\rm chrono}/t_{\rm lumped}$")
    ticks(b, [1e-3, 1, 1e3], labels=[r"$10^{-3}$", "1", r"$10^{3}$"])
    b.set_yticks(range(len(CODES)), CODES)
    b.spines["left"].set_visible(False)
    b.tick_params(axis="y", length=0)
    grid(b, "x")
    title(b, "b", "All timed pairs")

    scaling = [r for r in rows("n_scaling.csv") if r["completed"] == "True"]
    n, seconds = values(scaling, "n"), values(scaling, "seconds")
    guide = np.geomspace(26, n[-1], 100)
    c.plot(guide, seconds[-2]*(guide/n[-2])**7, color=MUTED, ls=":", lw=1)
    curve(c, n, seconds, EXACT, "s")
    c.set(xscale="log", yscale="log", xlim=(6, 155), ylim=(.0022, 4e3),
          xlabel=r"Code length $n$", ylabel="Time (s)")
    ticks(c, [7, 15, 31, 63, 127])
    ticks(c, [.01, .1, 1, 10, 100, 1000], "y")
    c.text(28, .017, r"$n^7$ guide", fontsize=7.5, color=MUTED)
    for row, length, elapsed in zip(scaling[-2:], n[-2:], seconds[-2:]):
        c.annotate(f"{float(row['peak_mb']):.1f} MiB",
                   (length, elapsed), xytext=(-5, 7), textcoords="offset points", ha="right",
                   fontsize=7.5, color=EXACT)
    title(c, "c", r"Lumped, $F=8$")
    grid(c)

    fig.legend(handles=[p, q], loc="upper center", ncol=2, bbox_to_anchor=(.50, .986))
    skipped = [r for r in data if not np.isfinite(float(r["dp_s"]))]
    required = [float(r["dp_states"]) for r in skipped]
    powers = [floor(log10(v)) for v in required]
    counts = "    ·    ".join(
        rf"{r['code']}  $F={r['F']}$: ${v/10**p:.1f}\times10^{{{p}}}$"
        for r, v, p in zip(skipped, required, powers)
    )
    fig.text(.018, .098, "Chronological runs skipped   /   required state counts",
             fontsize=7.5, fontweight="bold", color=SECONDARY)
    fig.text(.018, .037, counts, fontsize=7.5, color=MUTED)
    assert np.nanmax(values(data, "rel")) < 1e-11
    export(fig, "Figure_03_solver_cost")

def pair_data():
    rr = rows("indep_grid.csv")
    case = [r for r in rr if r["code"] == CODES[0] and float(r["L_B"]) == 1024]
    return rr, sorted(case, key=lambda r: int(r["D"]))

def edges(centres):
    gap = np.diff(centres)/2
    return np.r_[centres[0]-gap[0], centres[:-1]+gap, centres[-1]+gap[-1]]

def heat_axes(fig):
    return [axes_mm(fig, x, y, 32.5, 25.5) for y in (58, 22) for x in (94, 133)]

def heat_labels(ax, i, x_ticks, y_ticks, x_format=None, y_format=None):
    ticks(ax, x_ticks, labels=x_format if x_format is not None else None)
    ticks(ax, y_ticks, "y", y_format)
    if i < 2:
        ax.tick_params(labelbottom=False, bottom=False)
    if i % 2:
        ax.tick_params(labelleft=False, left=False)
    for spine in ax.spines.values():
        spine.set_visible(False)

def independence():
    data, case = pair_data()
    fig = fig_mm(97)
    a = axes_mm(fig, 13, 22, 66, 61.5)
    x, exact, est = [values(case, key) for key in ("D", "fer_exact", "fer_indep")]
    exact, est = 100*exact, 100*est
    p = curve(a, x, exact, EXACT, "o", label="Exact FER")
    q = curve(a, x, est, ACCENT, "D", "--", label="Independence estimate")
    for y, col, ha, dxy, label in [
        (exact, EXACT, "left", (5, -11), "Exact minimum"),
        (est, ACCENT, "right", (-6, -13), "Estimate minimum"),
    ]:
        k = int(np.argmin(y))
        a.scatter(x[k], y[k], s=62, facecolor="none", edgecolor=col, lw=1, zorder=5)
        a.annotate(label, (x[k], y[k]), xytext=dxy, textcoords="offset points", fontsize=7.5,
                   color=col, ha=ha)
    assert np.argmin(exact) == 0 and np.argmin(est) == len(est)-1
    a.set(xscale="log", yscale="log", ylim=(3.9, 105), xlim=(25, 2700),
          ylabel="Frame error rate (%)", xlabel=r"Interleaving depth $D$")
    ticks(a, [32, 128, 512, 2048])
    ticks(a, [5, 10, 20, 40, 80], "y")
    grid(a)
    ratio = est[0]/exact[0]
    a.annotate("", (x[0], est[0]), (x[0], exact[0]),
               arrowprops={"arrowstyle": "<->", "color": ACCENT, "lw": .85, "shrinkA": 6, "shrinkB": 6})
    a.text(x[0]*1.24, np.sqrt(est[0]*exact[0]), f"{ratio:.1f}×", color=ACCENT, fontsize=10,
           fontweight="bold", va="center")
    a.legend(handles=[p, q], loc="upper right", borderaxespad=.15)
    title(a, "a", r"Hamming(7,4), $F=32$, $L_B=1024$")

    cm = LinearSegmentedColormap.from_list("FER ratio", ["#FFF8F3", "#F5C9BA", "#DC8875", "#A44339"])
    norm = LogNorm(1, 13)
    for i, (ax, code) in enumerate(zip(heat_axes(fig), CODES[:4])):
        group = [r for r in data if r["code"] == code]
        mul = sorted({int(r["m"]) for r in group})
        lengths = sorted({float(r["L_B"]) for r in group})
        idx = {(int(r["m"]), float(r["L_B"])): float(r["ratio"]) for r in group}
        z = np.array([[idx[(m, L)] for m in mul] for L in lengths])
        xe, ye = edges(np.log2(mul)), edges(np.log2(lengths))
        mesh = ax.pcolormesh(xe, ye, z, cmap=cm, norm=norm, edgecolors="white", lw=.20)
        heat_labels(ax, i, [0, 2, 4, 6], [3, 6, 9, 12], ["1", "4", "16", "64"],
                    ["8", "64", "512", "4096"])
        title(ax, "bcde"[i], f"{code}  $F={group[0]['F']}$")
        if i == 0:
            j = lengths.index(1024)
            ax.add_patch(Rectangle((xe[0], ye[j]), xe[1]-xe[0], ye[j+1]-ye[j],
                                   fill=False, edgecolor=INK, lw=1.15, clip_on=False))
    fig.text(.735, .116, r"Depth relative to frame size $D/F$", ha="center")
    fig.text(.466, .51, r"Mean bad-state duration $L_B$", rotation=90, va="center")
    bar = axes_mm(fig, 94, 3.2, 43, 2.4)
    cb = fig.colorbar(mesh, cax=bar, orientation="horizontal", ticks=[1, 2, 4, 8, 13])
    ticks(cb.ax, [1, 2, 4, 8, 13])
    cb.ax.xaxis.set_ticks_position("top")
    cb.solids.set_rasterized(False)
    cb.outline.set_visible(False)
    fig.text(.797, .043, "Estimate / exact FER", fontsize=7.5, va="center")
    export(fig, "Figure_04_independence_bias")

def fer_at(f, lam, coeff, d):
    return 1-np.polynomial.polynomial.polyval(lam**(np.asarray(d, dtype=float)-f+1), coeff)

def depth():
    coeffs = {(r["code"], float(r["L_B"])): (int(r["F"]), float(r["lam"]), json.loads(r["A"]))
              for r in rows("depth_coeffs.csv")}
    fig = fig_mm(97)
    a = axes_mm(fig, 13, 22, 66, 61.5)
    for L, ls, col in [(64, "--", "#6198C2"), (256, "-.", "#3D7FAF"), (1024, "-", EXACT)]:
        f, lam, coeff = coeffs[(CODES[0], L)]
        ds = np.arange(f, 2049)
        y = 100*fer_at(f, lam, coeff, ds)
        a.plot(ds, y, color=col, ls=ls, lw=1.5, label=rf"$L_B={L}$")
        a.scatter(ds[[0,-1]], y[[0,-1]], s=19, c=col, zorder=4, edgecolor="white", lw=.5)
        k = int(np.argmin(y))
        a.scatter(ds[k], y[k], s=62, facecolors="none", edgecolors=col, lw=1, zorder=4)
        k = int(np.argmax(y))
        if 0 < k < len(ds)-1:
            a.scatter(ds[k], y[k], s=23, marker="v", c=col, zorder=4)
    a.set(xscale="log", xlim=(26, 2400), ylim=(4.6, 10.7),
          xlabel=r"Interleaving depth $D$", ylabel="Exact FER (%)")
    ticks(a, [32, 128, 512, 2048])
    ticks(a, [5, 6, 7, 8, 9, 10], "y")
    title(a, "a", r"Hamming(7,4), $F=32$, $D_{\max}=2048$")
    a.legend(loc="upper right", ncol=1, borderaxespad=.3)
    fig.text(.075, .071, "○ optimal depth    ▼ interior maximum", color=MUTED, fontsize=7.5)
    grid(a)

    cm = LinearSegmentedColormap.from_list("endpoint", [SHALLOW, "#C9B7DD", "#FAFAFC", "#AACCE8", EXACT])
    norm = TwoSlopeNorm(0, -2, 2)
    options = [CODES[0], "BCH(15,11)", CODES[1], CODES[2]]
    for i, (ax, code) in enumerate(zip(heat_axes(fig), options)):
        lengths = sorted(L for name,L in coeffs if name == code)
        f = coeffs[(code, lengths[0])][0]
        dmax = np.unique(np.rint(np.geomspace(f+1, 2048, 56)).astype(int))
        z = []
        for L in lengths:
            params = coeffs[(code, L)]
            full = fer_at(*params, np.arange(f, 2049))
            endpoints = np.minimum(full[0], full[dmax-f])
            assert np.all(np.minimum.accumulate(full)[dmax-f] >= endpoints-1e-14)
            z.append(np.log2(full[0]/full[dmax-f]))
        xe, ye = edges(np.log2(dmax)), edges(np.log2(lengths))
        mesh = ax.pcolormesh(xe, ye, np.clip(z, -2, 2), cmap=cm, norm=norm, shading="flat")
        ax.contour(np.log2(dmax), np.log2(lengths), z, levels=[0], colors=[MUTED], linewidths=.7)
        heat_labels(ax, i, [5, 7, 9, 11], [3, 6, 9, 12], ["32", "128", "512", "2048"],
                    ["8", "64", "512", "4096"])
        ax.set_xlim(np.log2(10), xe[-1])
        title(ax, "bcde"[i], f"{code}  $F={f}$")
    fig.text(.735, .116, r"Maximum admissible depth $D_{\max}$", ha="center")
    fig.text(.466, .51, r"Mean bad-state duration $L_B$", rotation=90, va="center")
    bar = axes_mm(fig, 96, 2.4, 39.5, 2.4)
    cb = fig.colorbar(mesh, cax=bar, orientation="horizontal", ticks=[-2, 0, 2])
    ticks(cb.ax, [-2, 0, 2], labels=["≤−2", "0", "≥2"])
    cb.ax.xaxis.set_ticks_position("top")
    cb.solids.set_rasterized(False)
    cb.outline.set_visible(False)
    fig.text(.782, .038, r"$\log_2[\mathrm{FER}(F)/\mathrm{FER}(D_{\max})]$", fontsize=7.5)
    fig.text(.54, .941, r"Shallow end   $D=F$", color=SHALLOW, fontsize=7.5)
    fig.text(.785, .941, r"Deep end   $D=D_{\max}$", color=EXACT, fontsize=7.5)
    export(fig, "Figure_05_endpoint_depth")

def design():
    data = rows("crosslayer_design.csv")
    ratios = values(data, "fer_true_at_indep")/values(data, "fer_exact")
    delay = values(data, "latency_ratio")
    same = values(data, "D_exact") == values(data, "D_indep")
    above = ratios > 1.01
    assert (len(data), int(sum(~same)), int(sum(above))) == (24, 13, 10)
    fig = fig_mm(75)
    a = axes_mm(fig, 16, 18, 73, 45)
    a.axhline(1, color=MUTED, lw=.6, ls=":")
    a.axvline(1, color=MUTED, lw=.6, ls=":")
    marks = {"Hamming(7,4)":"o", "BCH(15,11)":"s", "BCH(15,7)":"^", "Golay(23,12)":"D"}
    for k, (code, marker) in enumerate(marks.items()):
        use = np.array([r["code"] == code for r in data]) & ~same
        a.scatter(delay[use], ratios[use], marker=marker, s=37, facecolors=ACCENT,
                  edgecolor="white", lw=.6, zorder=4, label=code)
    a.scatter(1, 1, c=EXACT, s=51, edgecolor="white", zorder=6)
    a.annotate(f"{int(sum(same))} identical choices", (1, 1), (1.46, 1.70),
               color=EXACT, fontsize=7.5, arrowprops={"arrowstyle": "-", "color": EXACT,
                                                    "lw": .65, "shrinkB": 5})
    a.set(xscale="log", xlim=(.65, 235), ylim=(.93, 2.9),
          xlabel=r"Depth ratio $D_{\mathrm{ind}}/D_{\mathrm{ex}}$",
          ylabel="True FER / exact optimum")
    ticks(a, [1, 4, 16, 64, 170])
    ticks(a, [1, 1.5, 2, 2.5], "y")
    title(a, "a", "All 24 latency-budget designs")
    grid(a)
    a.legend(ncol=2, loc="upper left", fontsize=7.1, borderaxespad=.35, handletextpad=.15, columnspacing=.8)
    worst = int(np.argmax(ratios))
    a.add_patch(Rectangle((delay[worst]*.92, ratios[worst]-.07), delay[worst]*.17, .14,
                          fill=False, edgecolor=INK, lw=.8))
    b = axes_mm(fig, 125, 23, 45, 35)
    selected = [worst, int(np.argmax(values(data, "fer_pred_indep")))]
    chosen = selected[1]
    a.scatter(delay[chosen], ratios[chosen], s=87, facecolor='none', edgecolor=INK, lw=.75, zorder=6)
    assert len(set(selected)) == len(selected)
    ledger = [data[i] for i in selected]
    keys = ["fer_exact", "fer_true_at_indep", "fer_pred_indep"]
    colors = [EXACT, ACCENT, ACCENT]
    markers = ["o", "o", "D"]
    for yi, r in enumerate(ledger):
        fer = [100*float(r[k]) for k in keys]
        b.plot(fer, [yi]*3, color=RULE, lw=1.4)
        for k, (v, col, mk) in enumerate(zip(fer, colors, markers)):
            b.scatter(v, yi, s=32, edgecolor=col, facecolor=col if k < 2 else "white",
                      lw=.85, marker=mk, zorder=3)
        b.text(.02, yi-.31, rf"$D$  {r['D_exact']} → {r['D_indep']}$\;$", transform=b.get_yaxis_transform(),
               fontsize=7.5, color=MUTED)
    b.set(ylim=(1.57, -.60), xlim=(0, 59), xlabel="Frame error rate (%)")
    ticks(b, [0, 15, 30, 45, 60])
    b.set_yticks([0, 1], [
        f"{r['code']}\n" + rf"$L_B={r['L_B']}$, $D_{{\max}}={r['D_max']}$" for r in ledger
    ])
    b.spines["left"].set_visible(False)
    b.tick_params(axis="y", length=0, pad=4)
    grid(b, "x")
    title(b, "b", "Two cases in detail")
    entries = [
        Line2D([], [], color=EXACT, marker="o", ls="none", ms=4.5, label="Exact optimum"),
        Line2D([], [], color=ACCENT, marker="o", ls="none", ms=4.5, label="True FER at estimate’s depth"),
        Line2D([], [], color=ACCENT, marker="D", mfc="white", ls="none", ms=4.5, label="Predicted FER at that depth"),
    ]
    b.legend(handles=entries, bbox_to_anchor=(1.05, -.33), loc="upper right", borderaxespad=0,
             fontsize=7.3, handletextpad=.2, labelspacing=.36)
    fig.text(.093, .045, f"{int(sum(above))} choices incur >1% relative FER penalty. Three differ with <1% change.", color=MUTED, fontsize=7.5)
    export(fig, "Figure_06_design_regret")

if __name__ == "__main__":
    runtime()
    independence()
    depth()
    design()
