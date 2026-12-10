"""ARQ, decoder regimes, and supporting evidence from the saved project results."""
import re

import numpy as np
from matplotlib.lines import Line2D

from figure_style import (
    ACCENT, DATA, EXACT, INK, MUTED, PALE, RULE, SECONDARY, SHALLOW,
    axes_mm, curve, export, fig_mm, grid, rows, ticks, title, values,
)

def arq():
    case = {"code":"BCH(31,21)", "p_b":"0.3", "L_B":"1024", "FB":"100", "M":"3"}
    fr = [r for r in rows("harq_frontier.csv") if all(r[k] == v for k, v in case.items())]
    now = [r for r in rows("harq_points.csv") if all(r[k] == v for k, v in case.items())]
    all_arq = [r for r in rows("harq_exact.csv") if r["FB"] == "100"]
    assert len(all_arq) == 90
    fig = fig_mm(99)
    fig.text(.086, .950, r"$\bf{a}$  How channel memory links failed attempts", fontsize=9, fontweight="bold")
    fig.text(.086, .867,
             r"$\varepsilon_M=\boldsymbol{\pi}\,L(D_1)P^{G_1}L(D_2)"
             r"\,\cdots\,P^{G_{M-1}}L(D_M)\mathbf{1}$", fontsize=12)
    fig.text(.67, .871, r"$G_i=f+w_i+1$", fontsize=10, color=EXACT)
    fig.text(.086, .803, r"$L(D_i)$ propagates a failed attempt. $P^{G_i}$ propagates the channel during the gap.",
             fontsize=8, color=MUTED)
    fig.add_artist(Line2D([.086, .966], [.765, .765], transform=fig.transFigure, color=RULE, lw=.6))
    a = axes_mm(fig, 15, 16, 88, 47)
    x = values(fr, "T")
    for key, color, ls, lw, name in [
        ("depth_1F", SHALLOW, "-", 1.6, r"$D=F$, best wait"),
        ("depth_256F", EXACT, "--", 1.25, r"$D=256F$, best wait"),
        ("open", INK, ":", 1.15, "Best open-loop sequence"),
    ]:
        y = values(fr, key)
        show = np.isfinite(y)
        a.step(x[show], y[show], where="post", color=color, ls=ls, lw=lw, label=name)
    x0, y0 = values(now, "lat_imm"), values(now, "resid_imm")
    a.scatter(x0, y0, s=30, facecolor="white", edgecolor=MUTED, lw=.8, zorder=4, label="Immediate retry")
    F = int(min(values(now, "D")))
    for r, xval, yval in zip(now, x0, y0):
        f = int(r["D"])//F
        dxy = (-4, 6) if f == 256 else (4, 6)
        a.annotate(f"{'' if f == 1 else f}F", (xval, yval), xytext=dxy,
                   textcoords="offset points", color=MUTED, fontsize=7.5, ha="right" if f == 256 else "left")
    ind = float(now[0]["indep"])
    a.axhline(ind, color=ACCENT, lw=.85, ls=(0, (4, 3)))
    a.text(1250, ind*.79, r"Independent attempts   $\mathrm{FER}(F)^3$", color=ACCENT, va="top", fontsize=8)
    a.set(xscale="log", yscale="log", xlim=(620, 260000), ylim=(6.4e-5, .095),
          ylabel=r"Residual loss $\varepsilon_3$", xlabel=r"Worst-case latency $\Lambda$ (channel uses)")
    ticks(a, [1e3, 1e4, 1e5], labels=["1,000", "10,000", "100,000"])
    ticks(a, [1e-4, 1e-3, 1e-2], "y", [r"$10^{-4}$", r"$10^{-3}$", r"$10^{-2}$"])
    title(a, "b", "BCH(31,21), soft bursts")
    a.legend(loc="upper right", borderaxespad=.35, fontsize=7.5, handlelength=2.0)
    grid(a)

    b = axes_mm(fig, 124, 16, 47, 47)
    b.axhline(1, color=MUTED, lw=.75, ls=":")
    for M in (2, 3, 4):
        for shallow, offset, color, mk in [(True, -.14, SHALLOW, "o"), (False, .14, EXACT, "s")]:
            group = [r for r in all_arq if int(r["M"]) == M
                     and (int(r["D_star"]) == int(r["F"])) == shallow]
            y = sorted(values(group, "indep_ratio"))
            assert len(y) == (11 if shallow else 19)
            offsets = np.linspace(-.09, .09, len(y))
            b.scatter(M+offset+offsets, y, s=14, marker=mk, edgecolor=color,
                      facecolor=color if shallow else "white", lw=.55, zorder=3)
    b.set(yscale="log", xlim=(1.65, 4.35), ylim=(.72, 5.4e5),
          xlabel=r"Maximum attempts $M$", ylabel=r"Exact loss / $\mathrm{FER}(D_\star)^M$")
    ticks(b, [2, 3, 4])
    ticks(b, [1, 100, 1e4], "y", ["1", r"$10^2$", r"$10^4$"])
    grid(b)
    title(b, "c", "Bias with immediate retries")
    entries = [
        Line2D([], [], color=SHALLOW, marker="o", ls="none", ms=4, label=r"$D_\star=F$ (11 cases)"),
        Line2D([], [], color=EXACT, marker="s", mfc="white", ls="none", ms=4, label=r"$D_\star>F$ (19 cases)"),
    ]
    b.legend(handles=entries, loc="upper left", fontsize=7.5, borderaxespad=.25, handletextpad=.15)
    fig.text(.085, .046, r"$F=6$, $L_B=1024$, $p_B=0.3$, $f=100$, $M=3$", fontsize=7.5, color=MUTED)
    fig.text(.703, .046, r"$D_\star$ is the single-shot choice.", fontsize=7.5, color=MUTED)
    export(fig, "Figure_07_correlated_retries")

def decoder():
    fig = fig_mm(118)
    verdict_data = rows("grand_verdicts.csv")
    soft = [r for r in verdict_data if r["code"] == "BCH(31,21)"
            and float(r["p_b"]) == .3 and float(r["p_g"]) == .001]
    solid = [r for r in rows("grand_solid_results.csv") if r["code"] == "BCH(63,45)"]
    solid_bounds = [r for r in rows("grand_bounds_solid.csv") if r["code"] == "BCH(63,45)"]
    for i, (a, rr) in enumerate(zip([axes_mm(fig, 14, 66, 70, 36), axes_mm(fig, 101, 66, 70, 36)], [soft, solid])):
        X = values(rr, "L_B")
        pool = values(rr, "list_pool" if i == 0 else "fer_Kall")
        best = values(rr, "bd_best" if i == 0 else "fer_bd_best")
        if i == 0:
            bounds_x = X
            lower, upper = [values(rr, key) for key in ("list_lower", "list_upper")]
            assert np.all(lower > values(rr, "bd_DF"))
        else:
            bounds_x = values(solid_bounds, "L_B")
            lower, upper = [values(solid_bounds, key) for key in ("ideal_lower", "ideal_upper")]
            assert all(np.isclose(float(b["fer_pool"]), pool[X == float(b["L_B"])][0], atol=1e-13)
                       for b in solid_bounds)
            assert [b["vs_best"] for b in solid_bounds if int(b["L_B"]) in (8, 16)] == ["+", "+"]
        a.vlines(bounds_x, lower*100, upper*100, color=INK, lw=.85, zorder=5)
        a.hlines(np.r_[lower, upper]*100, np.tile(bounds_x*.975, 2),
                 np.tile(bounds_x*1.025, 2), color=INK, lw=.85, zorder=5)
        p = curve(a, X, pool*100, SECONDARY, "D", label="List pool FER")
        q = curve(a, X, values(rr, "bd_D1" if i == 0 else "fer_bd_d1")*100, "#73767D", "x", ":", label="BD, no interleaver")
        r = curve(a, X, values(rr, "bd_DF" if i == 0 else "fer_bd_dF")*100, SHALLOW, "^", "--", label=r"BD at $D=F$")
        s = curve(a, X, best*100, EXACT, "o", label="BD, best tested depth")
        a.set(xscale="log", yscale="log", xlim=(6.4, 1280), ylim=(.5, 45),
              xlabel=r"Mean bad-state duration $L_B$")
        ticks(a, [8, 32, 128, 512, 1024])
        ticks(a, [1, 2, 5, 10, 20, 40], "y")
        if i == 0:
            a.set_ylabel("Frame error rate (%)")
        title(a, "ab"[i], [r"BCH(31,21), soft   $p_G=0.001$, $p_B=0.3$",
                           r"BCH(63,45), solid   $p_G=0$, $p_B=1$"][i])
        grid(a)
    intervals = Line2D([], [], color=INK, marker="|", ms=6, ls="none", label="Ideal FER bounds")
    fig.legend(handles=[p, intervals, q, r, s], loc="upper center", bbox_to_anchor=(.50, .995),
               ncol=5, columnspacing=1.15, handletextpad=.35, handlelength=1.6, fontsize=7.25)

    verdicts = [r for r in verdict_data if float(r["p_g"]) == .001]
    pbs = sorted(set(values(verdicts, "p_b")))
    lengths = sorted(set(values(verdicts, "L_B")))
    inks = {"+":EXACT, "-":ACCENT, "o":MUTED}
    symbols = {"+":"+", "-":"−", "o":"?"}
    for j, code in enumerate(("BCH(31,21)", "BCH(63,45)")):
        a = axes_mm(fig, 14+j*87, 17.5, 70, 30)
        group = {(float(r["p_b"]), float(r["L_B"])): r for r in verdicts if r["code"] == code}
        F = next(iter(group.values()))["F"]
        for i, pb in enumerate(pbs):
            if i % 2 == 0:
                a.axhspan(i, i+.94, facecolor=PALE, edgecolor="none", zorder=0)
            for k, L in enumerate(lengths):
                record = group[(pb, L)]
                for half, key in enumerate(("vs_DF", "vs_best")):
                    status = record[key]
                    x = k+.5*half
                    a.text(x+.25, i+.47, symbols[status], ha="center", va="center",
                           fontsize=8, color=inks[status], fontweight="bold")
        a.vlines(np.arange(1, len(lengths)), 0, len(pbs)-.06, color=RULE, lw=.5)
        a.set(xlim=(0, len(lengths)), ylim=(0, len(pbs)))
        ticks(a, np.arange(len(lengths))+.5, labels=[str(int(L)) for L in lengths])
        ticks(a, np.arange(len(pbs))+.47, "y", [f"{p:g}" for p in pbs])
        a.tick_params(length=0)
        for spine in a.spines.values():
            spine.set_visible(False)
        if j == 0:
            a.set_ylabel(r"Bad-state error probability $p_B$")
        title(a, "cd"[j], rf"{code}, $F={F}$   ·   $p_G=0.001$")
        a.set_xlabel(r"Mean bad-state duration $L_B$", labelpad=2)
    fig.text(.08, .038, r"Ideal verdicts   left: vs. $D=F$   right: vs. best depth",
             fontsize=7.5, color=MUTED)
    fig.text(.58, .038, "+ List better     − List worse     ? Undecided", fontsize=7.5, color=MUTED)
    export(fig, "Figure_08_decoder_regimes")

def local_data():
    pattern = re.compile(r"n=(\d+) t=(\d+) F=(\d+) D=(\d+) L=(\d+): contig=(\S+) "
                         r"best_found=(\S+) contig_is_best=(True|False) max_stride=(\S+) evals=(\d+)")
    records = []
    for line in (DATA / "row_local_search.out").read_text().splitlines():
        m = pattern.search(line)
        if m:
            n, t, f, d, length, contig, best, wins, spread, evals = m.groups()
            records.append(dict(n=n, t=t, F=f, D=d, L_B=length, fer_contig=contig,
                                fer_best=best, fer_maxstride=spread, contig_best=wins, evals=evals))
    assert len(records) == 24
    return records

def row_assignment():
    fig = fig_mm(76)
    a, b = [axes_mm(fig, x, 21, 65.5, 40) for x in (15, 104)]
    ex = rows("row_exhaustive_table.csv")
    for i, (ax, rr, x_key, second) in enumerate([
        (a, ex, "D_over_tau", "fer_2nd"), (b, local_data(), "F", "fer_best")
    ]):
        if i == 0:
            x = values(rr, x_key)
        else:
            offsets = {2:-.55, 4:0, 8:.55}
            x = values(rr, "F") + [offsets[int(int(r["D"])/int(r["F"]))] for r in rr]
        base = values(rr, "fer_contig")
        for name, col, mk, face, text in [
            ("fer_maxstride", "#588FB7", "D", "white", "Maximum spreading"),
            (second, EXACT, "o", EXACT, "Second-best" if i == 0 else "Best found by local search"),
        ]:
            ax.scatter(x, 100*(values(rr, name)/base-1), marker=mk, edgecolor=col,
                       facecolor=face, s=18, lw=.7, label=text, zorder=3)
        ax.axhline(0, color=MUTED, lw=.65, ls=":")
        ax.set(ylabel="FER penalty vs. contiguous (%)", xlim=(.08, 8) if i == 0 else (9.8, 34),
               ylim=(-2, 34))
        ticks(ax, [0, 10, 20, 30], "y")
        if i == 0:
            ax.set(xscale="log", xlabel=r"Depth / correlation time $D/\tau_c$")
            ticks(ax, [.1, .3, 1, 3, 7])
        else:
            ax.set_xlabel(r"Frame size $F$")
            ticks(ax, [12, 16, 32])
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.26), ncol=2, fontsize=7.1,
                  columnspacing=.7, handletextpad=.25, borderaxespad=0)
        title(ax, "ab"[i], ["Exhaustive search   ·   14 settings", "Local search   ·   24 settings"][i])
        grid(ax)
    fig.text(.085, .035, "Contiguous rows rank first in each exhaustive setting.", fontsize=7.5, color=MUTED)
    fig.text(.59, .035, r"Within each $F$, offsets show $D/F=2,4,8$.", fontsize=7.5, color=MUTED)
    assert all(r["contig_rank"] == "1" for r in ex)
    export(fig, "Figure_S1_row_assignment")

def verification():
    fig = fig_mm(74)
    a = axes_mm(fig, 20, 16, 59, 43)
    hp = rows("hp_reference.csv")
    for kind, color, marker, name in [
        ("complement", SECONDARY, "s", r"$1-\Sigma$"), ("direct", EXACT, "o", "Complement-free"),
    ]:
        x, y = values(hp, "kappa_"+kind)*2**-53, values(hp, "err_"+kind)
        a.scatter(x, y, marker=marker, color=color, linewidth=.5, edgecolor="white", s=27, label=name, zorder=4)
    d = np.geomspace(8e-17, 2e-6, 100)
    a.plot(d, d, ls=":", color=MUTED, lw=.85, label=r"Error $=\kappa u$")
    a.set(xscale="log", yscale="log", xlim=(4e-17, 4e-6), ylim=(4e-17, 2e-5),
          xlabel=r"Roundoff indicator $\kappa u$", ylabel="Relative error vs. 50-digit reference")
    ticks(a, [1e-16, 1e-13, 1e-10, 1e-7], labels=[r"$10^{-16}$", r"$10^{-13}$", r"$10^{-10}$", r"$10^{-7}$"])
    ticks(a, [1e-16, 1e-13, 1e-10, 1e-7], "y", [r"$10^{-16}$", r"$10^{-13}$", r"$10^{-10}$", r"$10^{-7}$"])
    title(a, "a", "Numerical precision")
    a.legend(loc="upper left", fontsize=7.5, borderaxespad=.25)
    grid(a)
    b = axes_mm(fig, 119, 16, 52, 43)
    mc = rows("mc_check.csv")
    exact, est, lo, hi = [values(mc, k) for k in ("exact", "mc", "ci_lo", "ci_hi")]
    assert np.all((lo <= exact) & (exact <= hi))
    y = np.arange(len(mc))
    b.errorbar(100*(est/exact-1), y, xerr=100*np.vstack((est-lo, hi-est))/exact,
               fmt="o", color=EXACT, lw=.9, ms=4, capsize=2.2, zorder=3)
    b.axvline(0, ls=":", color=MUTED, lw=.8)
    b.set(ylim=(len(y)-.48, -.52), xlabel="Deviation from exact FER (%)")
    b.set_yticks(y, [rf"$n={r['n']}, F={r['F']}, D={r['D']}$" for r in mc])
    b.tick_params(axis="y", length=0)
    b.spines["left"].set_visible(False)
    title(b, "b", "Monte Carlo verification")
    grid(b, "x")
    fig.text(.675, .036, "99.9% Wilson intervals", fontsize=7.5, color=MUTED)
    export(fig, "Figure_S2_verification")

if __name__ == "__main__":
    arq()
    decoder()
    row_assignment()
    verification()
