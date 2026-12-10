"""Reconstruct the paper's worked examples as editable vector drawings."""
import json
from math import comb, prod

from matplotlib.patches import Rectangle
from figure_style import (
    ACCENT, BAD, DATA, EXACT, FRAME_TINT, INK, MUTED, RULE, SECONDARY, SHALLOW,
    axes_mm, curve, export, fig_mm, grid, rows, ticks, values,
)

TYPE_COLORS = {"S": EXACT, "M": SHALLOW, "E": SECONDARY, "F": MUTED}

def canvas(height, width=176.5):
    fig = fig_mm(height, width)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, width), ylim=(height, 0))
    ax.set_axis_off()
    return fig, ax

def label(ax, x, y, text, size=8, color=INK, **kwargs):
    ax.text(x, y, text, fontsize=size, color=color, va="center", **kwargs)

def rule(ax, x0, y0, x1, y1, color=RULE, width=.65, ls="-"):
    ax.plot([x0, x1], [y0, y1], color=color, lw=width, ls=ls, solid_capstyle="butt")

def tile(ax, x, y, w, h, face="white", edge=RULE, lw=.55):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=face, edgecolor=edge, lw=lw))

def heading(ax, x, y, letter, text):
    label(ax, x, y, letter, 9, EXACT, fontweight="bold")
    label(ax, x+5, y, text, 9)

def example():
    return json.loads((DATA / "worked_examples.json").read_text(encoding="utf-8-sig"))

def states(case):
    return ({t for lo, hi in case["bad_intervals"] for t in range(lo, hi+1)}, set(case["bit_errors"]))

def burst_grid(ax, x, y, w, h, case, selected_only=False):
    D, n = case["D"], case["n"]
    selected = case["frame_rows"]
    indices = selected if selected_only else list(range(D))
    bad, errors = states(case)
    for ri, r in enumerate(indices):
        for j in range(n):
            t = D*j+r
            color = BAD if t in bad else FRAME_TINT if r in selected else "white"
            tile(ax, x+j*w, y+ri*h, w, h, color)
            if t in errors:
                label(ax, x+(j+.5)*w, y+(ri+.5)*h, r"$\times$", 8, ACCENT, ha="center")
        if not selected_only:
            label(ax, x-2.3, y+(ri+.5)*h, str(r), 7.5,
                  EXACT if r in selected else MUTED, ha="right")
    ri = indices.index(selected[0])
    tile(ax, x, y+ri*h, n*w, len(selected)*h, "none", EXACT, .95)

def model():
    case = example()["burst"]
    fig, ax = canvas(81)
    heading(ax, 3, 4.8, "a", "Transmission order")
    label(ax, 173, 4.8, r"Hamming(7,4)  ·  $D=8$, $F=3$, $t=1$", ha="right", color=MUTED)
    D, n = case["D"], case["n"]
    x0, s = 4, 2.98
    bad, errors = states(case)
    for j in range(n):
        label(ax, x0+(j+.5)*D*s, 10.7, rf"$j={j}$", 7.5, ha="center")
        for r in range(D):
            t = D*j+r
            xt = x0+t*s
            tile(ax, xt, 13.4, s, 4.5, BAD if t in bad else "white")
            if t in errors:
                label(ax, xt+s/2, 15.65, r"$\times$", 7.5, ACCENT, ha="center")
            if r in case["frame_rows"]:
                tile(ax, xt+.24, 18.6, s-.48, 1, EXACT, "none")
        rule(ax, x0+j*D*s, 13.1, x0+j*D*s, 18, MUTED)
    rule(ax, x0+n*D*s, 13.1, x0+n*D*s, 18, MUTED)
    label(ax, 4, 24.4, r"Send column by column  ·  $\tau=jD+r$", color=MUTED)
    tile(ax, 83, 22.9, 3, 3, BAD)
    label(ax, 88, 24.4, "Bad state", color=MUTED)
    label(ax, 108, 24.4, r"$\times$", 9, ACCENT)
    label(ax, 112, 24.4, "Bit error", color=MUTED)
    tile(ax, 132, 23.9, 3, 1, EXACT, "none")
    label(ax, 137, 24.4, "Selected frame bits", color=MUTED)
    rule(ax, 3, 29.1, 173, 29.1)
    heading(ax, 3, 34.4, "b", "The same states in the interleaver")
    x, y, w, h = 13, 43, 7.6, 3.6
    for j in range(n):
        label(ax, x+(j+.5)*w, 40.8, str(j), 7.5, MUTED, ha="center")
    burst_grid(ax, x, y, w, h, case)
    label(ax, 4.8, 57.5, "Codeword row", 7.5, MUTED, rotation=90, ha="center")
    label(ax, 13, 76, "Outlined rows 2–4 form one frame", 7.5, EXACT)
    heading(ax, 78, 34.4, "c", "Frame decision")
    for px, txt in [(79, "Row"), (91, "Bad-state bits"), (117, "Errors"), (135, "BD decision")]:
        label(ax, px, 41.2, txt, 7.5, MUTED)
    rule(ax, 78, 44, 172, 44)
    for k, r in enumerate(case["frame_rows"]):
        yr = 48 + 5.6*k
        nbad = sum(j*D+r in bad for j in range(n))
        nerr = sum(j*D+r in errors for j in range(n))
        failed = nerr > case["t"]
        rule(ax, 78, yr+2.8, 172, yr+2.8, width=.45)
        for px, txt in [(79, r), (91, nbad), (117, nerr)]:
            label(ax, px, yr, str(txt))
        label(ax, 135, yr, "Fail" if failed else "Pass", color=ACCENT if failed else EXACT,
              fontweight="bold")
    label(ax, 79, 65, "Frame fails", 9, ACCENT, fontweight="bold")
    label(ax, 105, 65, "Delivery requires every row to decode.", 8, MUTED)
    label(ax, 79, 75, r"$\mathrm{FER}=1-\mathbb{E}\left[\prod_{i=0}^{F-1}h(K_i)\right]$", 10)
    export(fig, "Figure_01_burst_geometry")

def algorithm():
    case = example()["algorithm"]
    n, kept = case["n"], case["kept_links"]
    types = {(False, True): "S", (True, True): "M", (True, False): "E", (False, False): "F"}
    columns = [types[(j-1 in kept, j in kept)] for j in range(n)]
    order = "SMEF"
    counts = tuple(columns.count(k) for k in order)
    bad_counts = tuple(sum(columns[j] == k for j in case["bad_columns"]) for k in order)
    m, c = len(kept), columns.count("S")
    multiplicity = comb(m-1, c-1) * comb(n-m, c)
    fig, ax = canvas(98)
    heading(ax, 3, 5, "a", "Expand the wrap transition")
    heading(ax, 91, 5, "b", "Read column type from its endpoints")
    rule(ax, 87, 2.8, 87, 49)
    label(ax, 3, 13, r"$P^g=\mathbf{1}\boldsymbol{\pi}+\lambda^g\,\mathbf{r}\boldsymbol{\ell}^{\top}$", 13)
    rule(ax, 4, 21, 11, 21, MUTED, .85, (0, (1, 2)))
    label(ax, 14, 21, r"Cut: end at $\mathbf{1}$, restart from $\boldsymbol{\pi}$", 8)
    rule(ax, 4, 26, 11, 26, EXACT, .95)
    label(ax, 14, 26, r"Keep: end at $\mathbf{r}$, start from $\boldsymbol{\ell}$, weight $\lambda^g$", 8, EXACT)
    xs = [7.5+11*j for j in range(n)]
    for j, (x, k) in enumerate(zip(xs, columns)):
        label(ax, x, 32.5, str(j), 7.5, MUTED, ha="center")
        label(ax, x, 38.05, k, 8.5, TYPE_COLORS[k], ha="center", fontweight="bold")
        if j < n-1:
            rule(ax, x+3, 38.05, x+8, 38.05,
                 EXACT if j in kept else MUTED, .95, "-" if j in kept else (0, (1, 2)))
    label(ax, 3, 46, r"Example $M=\{0,1,4\}$  ·  3 kept links in 2 runs", color=MUTED)
    for px, txt in [(122, r"Outgoing cut ($\mathbf{1}$)"), (156, r"Outgoing kept ($\mathbf{r}$)")]:
        label(ax, px, 13, txt, 7.5, MUTED, ha="center")
    for yi, lead, cells in [(17, r"Cut ($\boldsymbol{\pi}$)", ("F   Free", "S   Start")),
                             (25, r"Kept ($\boldsymbol{\ell}$)", ("E   End", "M   Middle"))]:
        label(ax, 91, yi+3.6, lead, 7.5, MUTED)
        for xi, cell in zip((112, 146), cells):
            code, name = cell.split()
            label(ax, xi, yi+3.5, code, 8.5, TYPE_COLORS[code], fontweight="bold")
            label(ax, xi+5.4, yi+3.5, name, 8.3)
    for y in (16.6, 24.4, 32.5):
        rule(ax, 91, y, 173, y, width=.55)
    rule(ax, 139.4, 16.6, 139.4, 32.5, width=.55)
    label(ax, 91, 36.1, "Row labels give the incoming link.", 7.5, MUTED)
    label(ax, 91, 41.7, rf"$\mathbf{{N}}=(N_S,N_M,N_E,N_F)={str(counts).replace(' ', '')}$", 9)
    label(ax, 91, 47, rf"{multiplicity} equivalent subsets, each weighted $\lambda^{{{m}g}}$.", color=MUTED)
    rule(ax, 3, 51.6, 173, 51.6)
    rule(ax, 87, 56, 87, 88)
    heading(ax, 3, 56.8, "c", "Count bad columns of each type")
    heading(ax, 91, 56.8, "d", "Recurse backward across the frame")
    for k, x in zip(order, (7, 24, 40, 57)):
        group = [j for j in range(n) if columns[j] == k]
        label(ax, x, 64.5, k, 8.5, TYPE_COLORS[k], fontweight="bold")
        for i, j in enumerate(group):
            xpos = x+5.2*i
            tile(ax, xpos, 67, 4.7, 4.5, BAD if j in case["bad_columns"] else "white")
            label(ax, xpos+2.35, 74, str(j), 7.5, MUTED, ha="center")
    tile(ax, 69, 67, 3.0, 3.0, BAD)
    label(ax, 73.8, 68.5, "Bad state", 7.5, MUTED)
    label(ax, 3, 81, rf"$\mathbf{{a}}={str(bad_counts).replace(' ', '')}$", 10, EXACT)
    label(ax, 35, 81, f"{2**n} binary states → {prod(k+1 for k in counts)} count vectors", 8)
    label(ax, 3, 87, r"$h$ uses $|\mathbf{a}|$. Within each type, $T_\Delta^{(N)}$ transfers counts.", color=MUTED)
    label(ax, 91, 64.8, r"$f_{F-1}(\mathbf{a})=h(|\mathbf{a}|)\,\beta(\mathbf{a})$", 9)
    label(ax, 91, 73.2,
          r"$f_{i-1}(\mathbf{a})=h(|\mathbf{a}|)\sum_{\mathbf{b}}"
          r"\prod_{k=1}^4 T_{\Delta_i}^{(N_k)}(a_k,b_k)\,f_i(\mathbf{b})$", 9)
    label(ax, 91, 81.6, r"$\Phi(\mathbf{N})=\sum_{\mathbf{a}}\alpha(\mathbf{a})f_0(\mathbf{a})$", 9)
    rule(ax, 3, 90.6, 173, 90.6)
    label(ax, 3, 94.2, r"$O(Fn^7)$ time  ·  $O(n^4)$ memory  ·  Complexity independent of depth $D$", 8.5)
    assert counts == (2, 1, 2, 2) and bad_counts == (1, 1, 1, 0) and multiplicity == 12
    export(fig, "Figure_02_exact_lumping")

def graphical_abstract():
    case = example()["burst"]
    fig, ax = canvas(70, 175)
    label(ax, 4, 7, "Exact frame error on burst channels", 15.8, fontfamily="Cambria")
    rule(ax, 4, 13, 171, 13, MUTED)
    label(ax, 4, 18.5, "Shared channel states", 9, fontweight="bold")
    label(ax, 61, 18.5, "Exact evaluation", 9, fontweight="bold")
    label(ax, 113, 18.5, "Depth choices diverge", 9, fontweight="bold")
    rule(ax, 57, 17, 57, 64)
    rule(ax, 108, 17, 108, 64)
    tile(ax, 7, 24.6, 2.7, 2.7, BAD)
    label(ax, 11.2, 26, "Bad state", 7.5, MUTED)
    label(ax, 28, 26, r"$\times$", 8.5, ACCENT)
    label(ax, 32, 26, "Bit error", 7.5, MUTED)
    burst_grid(ax, 7, 31, 5.5, 5, case, selected_only=True)
    _, errors = states(case)
    for i, r in enumerate(case["frame_rows"]):
        failed = sum(j*case["D"]+r in errors for j in range(case["n"])) > case["t"]
        label(ax, 47.3, 33.5+5*i, "Fail" if failed else "Pass", 7.5, ACCENT if failed else EXACT)
    label(ax, 7, 54, "Three codewords share two", 8, MUTED)
    label(ax, 7, 59, "bad-state bit positions.", 8, MUTED)
    label(ax, 63, 29, r"$P^g=\mathbf{1}\boldsymbol{\pi}+\lambda^g\mathbf{r}\boldsymbol{\ell}^{\top}$", 10)
    label(ax, 63, 36.7, "Four column types", 7.5, MUTED)
    for x, y, code, name in [(63, 42, "S", "Start"), (84, 42, "M", "Middle"),
                             (63, 47, "E", "End"), (84, 47, "F", "Free")]:
        label(ax, x, y, code, 8, TYPE_COLORS[code], fontweight="bold")
        label(ax, x+4.5, y, name, 8)
    label(ax, 63, 56, r"$O(Fn^7)$ time", 10.5)
    label(ax, 63, 62, r"independent of depth $D$", 7.5, MUTED)
    a = axes_mm(fig, 125, 13, 43, 25)
    rr = [r for r in rows("indep_grid.csv") if r["code"] == "Hamming(7,4)" and float(r["L_B"]) == 1024]
    x = values(rr, "D")
    for key, color, marker, linestyle in [("fer_exact", EXACT, "o", "-"),
                                          ("fer_indep", ACCENT, "D", "--")]:
        y = 100*values(rr, key)
        curve(a, x, y, color, marker, linestyle)
        k = int(y.argmin())
        a.scatter(x[k], y[k], s=43, facecolor="none", edgecolor=color, lw=1, zorder=5)
    a.set(xscale="log", yscale="log", ylim=(4.1, 85), ylabel="FER (%)", xlabel=r"Interleaving depth $D$")
    a.set_xlim(28, 2450)
    ticks(a, [32, 256, 2048])
    ticks(a, [5, 20, 60], "y")
    grid(a)
    rule(ax, 113, 24, 117, 24, EXACT, 1)
    label(ax, 118, 24, "Exact FER", 7.5)
    rule(ax, 134, 24, 138, 24, ACCENT, 1, "--")
    label(ax, 139, 24, "Independence estimate", 7.5)
    label(ax, 113, 28.6, r"Hamming(7,4)  ·  $F=32$, $L_B=1024$", 7.5, MUTED)
    export(fig, "Graphical_Abstract")

if __name__ == "__main__":
    model()
    algorithm()
    graphical_abstract()
