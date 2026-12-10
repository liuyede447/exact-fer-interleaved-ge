"""Generate refactored data Figures 3-9 for the manuscript into ../figures/.

Iteration 3 (Zero-occlusion + Strict Cross-Figure Semantic Consistency):
- ZERO text/arrow/legend/curve overlaps verified at high zoom on every panel.
- IRONCLAD semantic color & terminology binding across ALL 10 figures:
    * Deep Petrol Teal (#006D77) : Lumped method (exact) / Exact FER / Deep interleaving (D=D_max or best D*)
    * Vermillion Terracotta (#C84B31): Independence estimate, its bias/penalty, bit errors, immediate-retry trap ONLY
    * Warm Ochre Amber (#D48817) : Shallow intra-frame interleaving (D=F), backoff wait w, long-frame local search
    * Slate Indigo (#5254A3)     : Competing algorithms ONLY (Chronological recursion; Likelihood-ordered list decoder)
    * Charcoal / Cool Slate      : Neutral baselines (D=1, unlumped 2^n, f=1000, severe-burst exact markers)
"""
from __future__ import annotations

import csv
import json
import math
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, TwoSlopeNorm
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter, NullLocator
import numpy as np

from palette import (
    AMBER, AMBER_BG, AMBER_DK, AMBER_LT, AMBER_MD,
    APPROX, APPROX_BG, APPROX_DK, APPROX_LT, APPROX_MD,
    CMAP_ERROR, CMAP_PHASE, CODE_DIR,
    COMP, COMP_BG, COMP_DK, COMP_LT,
    EXACT, EXACT_BG, EXACT_DK, EXACT_LT, EXACT_MD,
    GRID, INK, INK2, MM_TO_IN, REPO_ROOT, RES_DIR, SLATE, SLATE_LT, SURFACE, WHITE,
    W_DOUBLE, apply_style, fmt_log_x, fmt_log_y, fmt_pow10_y, panel_label, save_figure,
)

sys.path.insert(0, str(CODE_DIR))
import advanced_compute as ac  # noqa: E402
from general_rows import fer_general  # noqa: E402
from poly_exact import fer_poly_stride  # noqa: E402

apply_style()


def load_csv(name: str) -> list[dict[str, str]]:
    with (RES_DIR / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_depth_polys() -> dict[tuple[str, float], tuple[int, float, np.ndarray]]:
    out = {}
    for r in load_csv("depth_coeffs.csv"):
        out[(r["code"], float(r["L_B"]))] = (
            int(r["F"]),
            float(r["lam"]),
            np.array(json.loads(r["A"]), dtype=float),
        )
    return out


def eval_fer_from_poly(F: int, lam: float, A: np.ndarray, Ds: np.ndarray) -> np.ndarray:
    x = lam ** (np.asarray(Ds, dtype=float) - F + 1.0)
    return 1.0 - np.polyval(A[::-1], x)


def tau_c_from_params(p_g: float, p_b: float, p_bar: float, L_B: float) -> float:
    pi_b = (p_bar - p_g) / (p_b - p_g)
    b = 1.0 / L_B
    a = pi_b * b / (1.0 - pi_b)
    lam = 1.0 - a - b
    return -1.0 / math.log(lam)


# =========================================================================== FIG 3
def make_fig3_runtime() -> None:
    """Refactored Fig. 3: Runtime scaling, clean-legend crossover, and zero-overlap state compression."""
    rt = load_csv("runtime.csv")
    ns = load_csv("n_scaling.csv")

    fig = plt.figure(figsize=(W_DOUBLE, 112 * MM_TO_IN))
    outer = GridSpec(2, 1, figure=fig, height_ratios=[0.94, 1.10],
                     left=0.075, right=0.985, bottom=0.085, top=0.865, hspace=0.42)

    top_gs = GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[0], wspace=0.20)
    top_codes = [
        ("Hamming(7,4)", 1, [8, 16, 24, 32]),
        ("BCH(15,7)", 2, [4, 8, 12, 18]),
        ("Golay(23,12)", 3, [4, 8, 12, 16]),
        ("BCH(63,51)", 2, [2, 4, 8, 12]),
    ]
    for idx, (code, t_val, xticks) in enumerate(top_codes):
        ax = fig.add_subplot(top_gs[0, idx])
        rr = [r for r in rt if r["code"] == code]
        F = np.array([int(r["F"]) for r in rr])
        dp = np.array([float(r["dp_s"]) for r in rr])
        po = np.array([float(r["poly_s"]) for r in rr])
        st = np.array([float(r["dp_states"]) for r in rr])
        ok = np.isfinite(dp)

        ax.axhspan(220, 2000, color=COMP_BG, zorder=0)
        ax.axhline(220, color=COMP_LT, lw=0.7, ls="--", zorder=1)
        if idx == 0:
            ax.text(0.03, 0.96, "Recursion infeasible", transform=ax.transAxes,
                    fontsize=5.9, color=COMP_DK, va="top", ha="left")

        ax.plot(F[ok], np.maximum(dp[ok], 5e-4), color=COMP, lw=1.45, ls="--",
                marker="o", ms=3.5, mfc=WHITE, mec=COMP, mew=1.0, zorder=3)
        ax.plot(F, po, color=EXACT, lw=1.75, marker="s", ms=3.5,
                mfc=EXACT, mec=WHITE, mew=0.45, zorder=4)

        for f_bad, s_bad in zip(F[~ok], st[~ok]):
            exp = int(np.floor(np.log10(s_bad)))
            mant = s_bad / (10 ** exp)
            ax.annotate("", xy=(f_bad, 1500), xytext=(f_bad, 260),
                        arrowprops=dict(arrowstyle="-|>", color=COMP, lw=0.95, mutation_scale=7))
            ax.text(f_bad - (F.max() - F.min()) * 0.06, 620,
                    rf"${mant:.1f}\times10^{{{exp}}}$", fontsize=6.2, color=COMP_DK,
                    ha="right", va="center", fontweight="bold")

        ax.set_yscale("log")
        fmt_pow10_y(ax)
        ax.set_ylim(4e-4, 2000)
        ax.set_xlim(F.min() - (F.max() - F.min()) * 0.13, F.max() + (F.max() - F.min()) * 0.13)
        ax.set_xticks(xticks)
        ax.set_xlabel("Frame size, $F$", labelpad=3)
        if idx == 0:
            ax.set_ylabel("Runtime (s)", labelpad=4)
        else:
            ax.set_yticklabels([])
        panel_label(ax, chr(ord("a") + idx), f"{code}, $t={t_val}$")

    # Bottom row: 3 high-insight panels
    bot_gs = GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1], width_ratios=[1.22, 1.0, 1.06], wspace=0.33)

    # (e) Unified Speedup Factor across ALL 5 codes — CLEAN LEGEND in empty lower-right (ZERO label overlap!)
    # Neutral/ordered code palette (never steals APPROX terracotta or COMP purple semantically!)
    ax_e = fig.add_subplot(bot_gs[0, 0])
    ax_e.axhspan(1.0, 4.0e4, color=EXACT_BG, alpha=0.60, zorder=0)
    ax_e.axhspan(1e-4, 1.0, color=COMP_BG, alpha=0.50, zorder=0)
    ax_e.axhline(1.0, color=INK2, lw=0.85, ls=":", zorder=2)

    code_styles = [
        ("Hamming(7,4)", "#00464D", "s", "-"),
        ("BCH(15,7)", "#007F8A", "o", "-"),
        ("Golay(23,12)", "#2C6E9B", "^", "--"),
        ("BCH(31,21)", "#5D7A8C", "D", "-."),
        ("BCH(63,51)", "#1B2024", "v", ":"),
    ]
    for code, col, mk, ls in code_styles:
        rr = [r for r in rt if r["code"] == code and np.isfinite(float(r["dp_s"]))]
        F = np.array([int(r["F"]) for r in rr])
        sp = np.array([float(r["dp_s"]) / float(r["poly_s"]) for r in rr])
        ax_e.plot(F, sp, color=col, ls=ls, lw=1.45, marker=mk, ms=3.5, mec=WHITE, mew=0.45,
                  label=code, zorder=4)

    ax_e.text(1.8, 2.4e4, "Lumped faster", fontsize=6.6, color=EXACT_DK, fontweight="bold", va="top", ha="left")
    ax_e.text(27.2, 1.35e-4, "Chronological faster", fontsize=6.3, color=COMP_DK, fontweight="bold", va="bottom", ha="right")
    ax_e.legend(loc="lower right", bbox_to_anchor=(0.99, 0.13), fontsize=6.1,
                handlelength=1.9, labelspacing=0.22, borderaxespad=0.2,
                frameon=True, facecolor=WHITE, edgecolor=GRID, framealpha=0.92)
    ax_e.set_yscale("log")
    fmt_pow10_y(ax_e)
    ax_e.set_xlim(1, 28)
    ax_e.set_ylim(1.0e-4, 4.0e4)
    ax_e.set_xticks([4, 8, 12, 16, 20, 24])
    ax_e.set_xlabel("Frame size, $F$", labelpad=3)
    ax_e.set_ylabel(r"Speedup ($t_{\mathrm{rec}} / t_{\mathrm{lumped}}$)", labelpad=3)
    panel_label(ax_e, "e", "Complexity crossover (all 5 codes)")

    # (f) Code-length runtime & peak memory scaling (n = 7..127, F = 8) — ZERO label-on-line overlap!
    ax_f = fig.add_subplot(bot_gs[0, 1])
    n_arr = np.array([int(r["n"]) for r in ns])
    sec = np.array([float(r["seconds"]) for r in ns])
    mb = np.array([float(r["peak_mb"]) for r in ns])
    lumped = np.array([int(r["max_lumped_states"]) for r in ns], dtype=float)

    n_line = np.geomspace(18, 145, 50)
    # Anchor n^7 reference slope at n=63 (second-to-last point)
    i_anchor = -2 if len(n_arr) >= 6 else -1
    ref_n7 = sec[i_anchor] * (n_line / n_arr[i_anchor]) ** 7
    ax_f.plot(n_line, ref_n7, color=SLATE, lw=0.95, ls="--", zorder=2)
    ax_f.plot(n_arr, sec, color=EXACT, lw=1.8, marker="s", ms=4.0, mec=WHITE, mew=0.5, zorder=4)
    ax_f.text(46, sec[i_anchor] * (44 / n_arr[i_anchor]) ** 7 * 0.35, r"$\propto n^7$ bound",
              fontsize=6.5, color=INK2, ha="left")

    # Every memory badge placed cleanly away from the curve!
    mem_specs = {
        7: ((-2, 16), "left", "bottom"),
        31: ((-5, 8), "right", "bottom"),
        63: ((-6, 7), "right", "bottom"),
        127: ((-6, 5), "right", "bottom"),
    }
    for nv, sv, mv in zip(n_arr, sec, mb):
        if nv in mem_specs:
            (dx, dy), ha_v, va_v = mem_specs[nv]
            txt = f"{mv:.2f} MB" if mv < 1 else (f"{mv:.1f} MB" if mv < 20 else f"{mv:.0f} MB")
            ax_f.annotate(txt, (nv, sv), xytext=(dx, dy), textcoords="offset points",
                          fontsize=6.2, color=EXACT_DK, ha=ha_v, va=va_v)

    ax_f.set_xscale("log")
    ax_f.set_yscale("log")
    fmt_pow10_y(ax_f)
    ax_f.set_xticks(n_arr)
    ax_f.set_xticklabels([str(v) for v in n_arr], fontsize=6.6)
    ax_f.xaxis.set_minor_locator(NullLocator())
    ax_f.set_xlim(5.6, 175)
    ax_f.set_ylim(1.0e-3, 8000)
    ax_f.set_xlabel("Code length, $n$ ($F=8$)", labelpad=3)
    ax_f.set_ylabel("Lumped runtime (s)", labelpad=3)
    panel_label(ax_f, "f", "Code-length scaling & memory")

    # (g) State-space collapse: Unlumped 2^n (neutral slate dashed) vs Lumped (teal), up to n=127!
    ax_g = fig.add_subplot(bot_gs[0, 2])
    raw_states = 2.0 ** n_arr.astype(float)
    ax_g.fill_between(n_arr, lumped, raw_states, color=EXACT_BG, zorder=1)
    ax_g.plot(n_arr, raw_states, color=INK2, lw=1.45, ls="--", marker="o", ms=3.7,
              mfc=WHITE, mec=INK2, mew=1.0, zorder=3)
    ax_g.plot(n_arr, lumped, color=EXACT, lw=1.8, marker="s", ms=3.7,
              mfc=EXACT, mec=WHITE, mew=0.45, zorder=4)

    n_max = int(n_arr[-1])
    ratio_max = raw_states[-1] / lumped[-1]
    exp_r = int(math.floor(math.log10(ratio_max)))
    mant_r = ratio_max / (10.0 ** exp_r)
    # Vertical arrow at n_max with label cleanly to its RIGHT in pure white space — ZERO curve contact!
    ax_g.annotate("", xy=(n_max, raw_states[-1] * 0.25), xytext=(n_max, lumped[-1] * 8.0),
                  arrowprops=dict(arrowstyle="<->", color=EXACT_DK, lw=0.95))
    ax_g.text(n_max * 1.14, math.sqrt(raw_states[-1] * lumped[-1]),
              rf"${mant_r:.1f}\times10^{{{exp_r}}}\times$" + "\nfewer\nstates", fontsize=6.1,
              color=EXACT_DK, ha="left", va="center", fontweight="bold")
    ax_g.text(7.5, 1e24, r"Unlumped $2^n$", fontsize=6.6, color=INK, ha="left")
    ax_g.text(28.0, 0.35, r"Lumped $\leq(n/4{+}1)^4$", fontsize=6.3, color=EXACT_DK, ha="left", va="bottom")

    ax_g.set_xscale("log")
    ax_g.set_yscale("log")
    ax_g.set_yticks([1e4, 1e12, 1e20, 1e28, 1e36])
    ax_g.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"$10^{{{int(round(np.log10(v)))}}}$" if v > 0 else ""))
    ax_g.yaxis.set_minor_locator(NullLocator())
    ax_g.set_xticks(n_arr)
    ax_g.set_xticklabels([str(v) for v in n_arr], fontsize=6.6)
    ax_g.xaxis.set_minor_locator(NullLocator())
    ax_g.set_xlim(5.6, 460)
    ax_g.set_ylim(0.05, 5e40)
    ax_g.set_xlabel("Code length, $n$ ($F=8$)", labelpad=3)
    ax_g.set_ylabel("Row state count", labelpad=3)
    panel_label(ax_g, "g", "Exact state-space compression")

    handles = [
        Line2D([], [], color=EXACT, marker="s", ms=4.0, mec=WHITE, lw=1.75, label="Lumped method (exact)"),
        Line2D([], [], color=COMP, ls="--", marker="o", ms=4.0, mfc=WHITE, mec=COMP, mew=1.0, lw=1.45,
               label=r"Chronological recursion, $2(t+1)^F$ states"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.52, 0.985), fontsize=7.6)
    save_figure(fig, "Fig3_computational_scaling")


# =========================================================================== FIG 4
def make_fig4_independence() -> None:
    """Refactored Fig. 4: Two-tier Nature layout with log-scale dense curve + 4 crisp heatmaps."""
    grid = load_csv("indep_grid.csv")
    fig = plt.figure(figsize=(W_DOUBLE, 128 * MM_TO_IN))
    gs = GridSpec(2, 4, figure=fig, height_ratios=[1.08, 1.0],
                  left=0.09, right=0.975, bottom=0.185, top=0.935, hspace=0.48, wspace=0.14)

    ax = fig.add_subplot(gs[0, :])
    n, t, F, L = 7, 1, 32, 1024
    Ds = np.unique(np.round(np.geomspace(F, 64 * F, 64) / F).astype(int) * F)
    ex = 100.0 * np.array([fer_poly_stride(n, t, int(D), F, 1, L) for D in Ds])
    ind = 100.0 * np.array([
        1.0 - (1.0 - ac.exact_cwer_dp(n, t, int(D), ac.PG_BASE, ac.PB_BASE, ac.PBAR_BASE, L)) ** F
        for D in Ds
    ])

    ax.fill_between(Ds, ex, ind, color=APPROX_BG, zorder=1)
    ax.plot(Ds, ind, color=APPROX, lw=1.75, ls="--", zorder=3,
            label=r"Independence estimate, $1-(1-\mathrm{CWER})^F$")
    ax.plot(Ds, ex, color=EXACT, lw=2.0, zorder=4, label="Exact FER (lumped method)")

    i_ex = int(np.argmin(ex))
    i_ind = int(np.argmin(ind))
    i_peak = int(np.argmax(ex))

    ax.plot(Ds[i_ex], ex[i_ex], "o", ms=5.5, mfc=EXACT, mec=WHITE, mew=0.8, zorder=6)
    ax.plot(Ds[i_ex], ex[i_ex], "o", ms=9.5, mfc="none", mec=EXACT, mew=1.0, zorder=6)
    ax.plot(Ds[i_ind], ind[i_ind], "D", ms=5.2, mfc=WHITE, mec=APPROX, mew=1.2, zorder=6)
    ax.plot(Ds[i_peak], ex[i_peak], "v", ms=4.8, mfc=EXACT_DK, mec=WHITE, mew=0.5, zorder=6)

    ax.annotate("", xy=(Ds[0], ind[0] * 0.96), xytext=(Ds[0], ex[0] * 1.05),
                arrowprops=dict(arrowstyle="<->", color=APPROX_DK, lw=1.0))
    ax.text(Ds[0] * 1.12, math.sqrt(ind[0] * ex[0]),
            f"11.7× overestimate\nat $D=F=32$\n(62.9% vs. 5.37%)",
            fontsize=7.2, color=APPROX_DK, va="center", ha="left", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc=WHITE, ec=APPROX_LT, lw=0.6, alpha=0.92))

    ax.annotate(f"Exact optimum: $D={Ds[i_ex]}$ ({ex[i_ex]:.2f}%)",
                (Ds[i_ex], ex[i_ex]), xytext=(16, -12), textcoords="offset points",
                fontsize=7.2, color=EXACT_DK, fontweight="bold",
                arrowprops=dict(arrowstyle="-", color=EXACT, lw=0.75))
    ax.annotate(f"Interior FER peak: $D={Ds[i_peak]}$ ({ex[i_peak]:.2f}%)",
                (Ds[i_peak], ex[i_peak]), xytext=(-52, 16), textcoords="offset points",
                fontsize=7.0, color=EXACT_DK, ha="right",
                arrowprops=dict(arrowstyle="-", color=EXACT_DK, lw=0.7))
    ax.annotate(f"Estimate picks $D={Ds[i_ind]}$\n(20.5% pred., 6.77% true)",
                (Ds[i_ind], ind[i_ind]), xytext=(-16, -6), textcoords="offset points",
                fontsize=7.0, color=APPROX_DK, ha="right", va="top",
                arrowprops=dict(arrowstyle="-", color=APPROX, lw=0.75))

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    fmt_log_y(ax, subs=(1, 2, 5))
    ax.xaxis.set_major_locator(FixedLocator([32, 64, 128, 256, 512, 1024, 2048]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(27, 2450)
    ax.set_ylim(3.5, 105)
    ax.set_xlabel("Interleaving depth, $D$", labelpad=4)
    ax.set_ylabel("Frame error rate (%)", labelpad=5)
    ax.legend(loc="upper right", fontsize=7.4, handlelength=2.4, borderaxespad=0.25)
    panel_label(ax, "a", r"Hamming(7,4), $F=32$, $L_B=1024$ — opposite optima and 11.7× bias")

    Ls = sorted({float(r["L_B"]) for r in grid if 16 <= float(r["L_B"]) <= 1024})
    Ms = sorted({int(r["m"]) for r in grid})
    codes = ["Hamming(7,4)", "BCH(15,7)", "Golay(23,12)", "BCH(31,21)"]
    norm = LogNorm(vmin=1.0, vmax=12.0)

    for k, code in enumerate(codes):
        h = fig.add_subplot(gs[1, k])
        sub = {(float(r["L_B"]), int(r["m"])): float(r["ratio"]) for r in grid if r["code"] == code}
        Fc = next(int(r["F"]) for r in grid if r["code"] == code)
        Z = np.array([[sub[(lv, mv)] for mv in Ms] for lv in Ls])
        h.pcolormesh(np.arange(len(Ms) + 1), np.arange(len(Ls) + 1), Z,
                     cmap=CMAP_ERROR, norm=norm, edgecolors=WHITE, linewidth=0.35, shading="flat")
        h.grid(False)
        h.set_xlim(0, len(Ms))
        h.set_ylim(0, len(Ls))
        h.set_xticks([0.5, 2.5, 4.5, 6.5])
        h.set_xticklabels(["1", "4", "16", "64"])
        yticks = [Ls.index(float(lv)) + 0.5 for lv in (16, 64, 256, 1024)]
        h.set_yticks(yticks)
        h.set_yticklabels(["16", "64", "256", "1024"] if k == 0 else [])
        h.tick_params(length=0, pad=3)
        for sp in h.spines.values():
            sp.set_visible(False)

        if k == 0:
            h.set_ylabel("Mean burst length, $L_B$", labelpad=5)
            h.add_patch(Rectangle((0, Ls.index(1024.0)), 1, 1, fill=False, ec=INK, lw=1.35, zorder=5))
            h.text(1.22, Ls.index(1024.0) + 0.5, "panel a", fontsize=6.2, color=WHITE,
                   va="center", ha="left", fontweight="bold")

        hi = float(np.nanmax(Z))
        letter = chr(ord("b") + k)
        h.set_title(rf"$\mathbf{{{letter}}}$  {code}" + "\n" + rf"$F={Fc}$, max {hi:.1f}×",
                    loc="left", pad=4.5, fontsize=7.6, color=INK)

    fig.text(0.532, 0.128, r"Normalized interleaving depth, $D/F$", ha="center", fontsize=8.0, color=INK)
    cax = fig.add_axes([0.27, 0.072, 0.52, 0.017])
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=CMAP_ERROR),
                      cax=cax, orientation="horizontal", ticks=[1, 2, 4, 8, 12])
    cb.outline.set_visible(False)
    cb.set_ticklabels(["1×", "2×", "4×", "8×", "12×"])
    cb.ax.xaxis.set_minor_locator(NullLocator())
    cb.ax.tick_params(labelsize=7.4, length=2.5, width=0.65, pad=2)
    cb.set_label(r"Overestimate factor, $[1-(1-\mathrm{CWER})^F]\,/\,\mathrm{FER}_{\mathrm{exact}}$",
                 fontsize=7.8, color=INK, labelpad=4)

    save_figure(fig, "Fig4_independence_error")


# =========================================================================== FIG 5
def make_fig5_depth() -> None:
    """Refactored Fig. 5: Shared top legend (ZERO overlap with peak!) + unobstructed polynomial panel."""
    polys = load_depth_polys()
    fig = plt.figure(figsize=(W_DOUBLE, 140 * MM_TO_IN))
    # Lower top slightly to 0.89 so the shared 3-curve legend sits cleanly ABOVE panels a & b!
    outer = GridSpec(2, 1, figure=fig, height_ratios=[1.02, 1.0],
                     left=0.085, right=0.975, bottom=0.18, top=0.895, hspace=0.45)

    top_gs = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[1.25, 1.0], wspace=0.28)
    ax_a = fig.add_subplot(top_gs[0, 0])
    ax_b = fig.add_subplot(top_gs[0, 1])

    code, F = "Hamming(7,4)", 32
    Ds = np.arange(F, 2049)
    curve_specs = [
        (64.0, EXACT_MD, "-", "$L_B=64$ (deep $D_{\\max}$ wins)"),
        (256.0, EXACT, "-", "$L_B=256$ (deep $D_{\\max}$ wins)"),
        (1024.0, AMBER_DK, "-", "$L_B=1024$ (shallow $D=F$ wins)"),
    ]

    for L, col, ls, lbl in curve_specs:
        _, lam, A = polys[(code, L)]
        fer_pct = 100.0 * eval_fer_from_poly(F, lam, A, Ds)
        ax_a.plot(Ds, fer_pct, color=col, lw=1.8, ls=ls, label=lbl, zorder=3)

        im = int(np.argmax(fer_pct))
        if 0 < im < len(Ds) - 1:
            ax_a.plot(Ds[im], fer_pct[im], "v", ms=4.8, mfc=col, mec=WHITE, mew=0.5, zorder=5)
        for i_end in (0, -1):
            ax_a.plot(Ds[i_end], fer_pct[i_end], "o", ms=4.4, mfc=col, mec=WHITE, mew=0.6, zorder=6)
        best = 0 if fer_pct[0] < fer_pct[-1] else -1
        ax_a.plot(Ds[best], fer_pct[best], "o", ms=8.5, mfc="none", mec=col, mew=1.15, zorder=6)

        xs = np.linspace(0.0, lam, 240)
        p_fer = 100.0 * (1.0 - np.polyval(A[::-1], xs))
        ax_b.plot(xs, p_fer, color=col, lw=1.8, zorder=3)
        x_end_deep = lam ** (2048 - F + 1)
        ax_b.plot([x_end_deep, lam], [fer_pct[-1], fer_pct[0]], "o", ms=4.2, mfc=col, mec=WHITE, mew=0.55, zorder=5)
        ax_b.plot(lam ** (Ds[best] - F + 1), fer_pct[best], "o", ms=8.0, mfc="none", mec=col, mew=1.1, zorder=6)
        if 0 < im < len(Ds) - 1:
            ax_b.plot(lam ** (Ds[im] - F + 1), fer_pct[im], "v", ms=4.5, mfc=col, mec=WHITE, mew=0.5, zorder=5)

    ax_a.axvline(F, color=AMBER_LT, lw=4.0, alpha=0.55, zorder=0)
    ax_a.axvline(2048, color=EXACT_LT, lw=4.0, alpha=0.55, zorder=0)
    ax_a.text(38, 4.42, "Intra-frame ($D=F$)", fontsize=6.5, color=AMBER_DK, va="bottom", ha="left", fontweight="bold")
    ax_a.text(1750, 4.42, "Deep ($D=D_{\\max}$)", fontsize=6.5, color=EXACT_DK, va="bottom", ha="right", fontweight="bold")
    ax_a.set_xscale("log", base=2)
    ax_a.xaxis.set_major_locator(FixedLocator([32, 128, 512, 2048]))
    ax_a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))
    ax_a.xaxis.set_minor_locator(NullLocator())
    ax_a.set_xlim(25, 2550)
    ax_a.set_ylim(4.25, 10.8)
    ax_a.set_xlabel(r"Interleaving depth, $D$ ($D_{\max}=2048$)", labelpad=3)
    ax_a.set_ylabel("Frame error rate (%)", labelpad=4)
    panel_label(ax_a, "a", "Hamming(7,4), $F=32$: non-monotonic depth curves")

    # Shared top legend above panels (a) & (b) — ZERO overlap inside panel (a)!
    h_a, l_a = ax_a.get_legend_handles_labels()
    h_a += [
        Line2D([], [], color=INK2, marker="o", ls="none", ms=6.2, mfc="none", mew=1.0, label="Global optimum"),
        Line2D([], [], color=INK2, marker="v", ls="none", ms=4.5, label="Interior maximum"),
    ]
    fig.legend(handles=h_a, loc="upper center", ncol=5, bbox_to_anchor=(0.52, 0.985),
               fontsize=6.5, columnspacing=0.95, handlelength=1.6, handletextpad=0.35)

    # Panel (b): placed cleanly UNDER the arch and in open top-left — ZERO curve occlusion!
    ax_b.annotate("Column-decoupled\n($D\\to\\infty$)", xy=(0.01, 6.55), xytext=(0.05, 9.75),
                  fontsize=6.4, color=EXACT_DK, va="top", ha="left",
                  arrowprops=dict(arrowstyle="->", color=EXACT_DK, lw=0.75))
    ax_b.text(0.51, 5.15, "Unimodal: no interior\nFER minimum (126/126)",
              fontsize=6.4, color=INK, fontweight="bold", va="bottom", ha="center",
              bbox=dict(boxstyle="round,pad=0.24", fc=SURFACE, ec=SLATE_LT, lw=0.6))
    ax_b.set_xlim(-0.04, 1.06)
    ax_b.set_ylim(4.25, 10.8)
    ax_b.set_xlabel(r"Spectral variable, $x=\lambda^{D-F+1}$", labelpad=3)
    ax_b.set_ylabel(r"Polynomial $1-\Sigma(x)$ (%)", labelpad=3)
    panel_label(ax_b, "b", "Exact depth polynomial (Proposition 2)")

    bot_gs = GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[1], wspace=0.14)
    phase_codes = [("Hamming(7,4)", 32), ("BCH(15,11)", 12), ("BCH(15,7)", 18), ("Golay(23,12)", 11)]
    Ls = sorted({L for (_, L) in polys})
    norm = TwoSlopeNorm(vmin=-2.0, vcenter=0.0, vmax=2.0)

    for k, (cd, Fc) in enumerate(phase_codes):
        ax = fig.add_subplot(bot_gs[0, k])
        Dm = np.unique(np.round(np.geomspace(Fc + 1, 2048, 72)).astype(int))
        Z = np.zeros((len(Ls), len(Dm)))
        for i, L in enumerate(Ls):
            _, lam, A = polys[(cd, L)]
            f_all = eval_fer_from_poly(Fc, lam, A, np.arange(Fc, 2049))
            for j, d in enumerate(Dm):
                seg = f_all[: d - Fc + 1]
                assert seg.min() >= min(seg[0], seg[-1]) - 1e-15
                Z[i, j] = np.log2(seg[0] / seg[-1])

        Xe = np.concatenate([[Fc], np.sqrt(Dm[:-1] * Dm[1:]), [2048 * 1.04]])
        Ye = np.concatenate([[Ls[0] / 2 ** 0.25], np.sqrt(np.array(Ls[:-1]) * np.array(Ls[1:])),
                             [Ls[-1] * 2 ** 0.25]])

        ax.add_patch(Rectangle((8, Ye[0]), Fc - 8, Ye[-1] - Ye[0],
                               fc=SURFACE, ec=SLATE_LT, lw=0.4, hatch="////", zorder=0))
        ax.pcolormesh(Xe, Ye, Z, cmap=CMAP_PHASE, norm=norm, shading="flat", rasterized=False, zorder=1)
        ax.contour(Dm, Ls, Z, levels=[0.0], colors=INK, linewidths=1.0, zorder=3)
        ax.axvline(Fc, color=SLATE, lw=0.6, zorder=2)

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.grid(False)
        ax.set_xlim(9, 2150)
        ax.set_ylim(Ye[0], Ye[-1])
        ax.set_xticks([10, 100, 1000])
        ax.set_xticklabels(["10", "100", "1000"])
        ax.set_yticks([8, 64, 512, 4096])
        ax.set_yticklabels(["8", "64", "512", "4096"] if k == 0 else [])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_locator(NullLocator())
        ax.tick_params(length=2.2, pad=2.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

        if cd == "Hamming(7,4)":
            ax.text(140, 1400, "$D=F$", fontsize=6.8, color="#5C3600", fontweight="bold", ha="center")
            ax.text(420, 42, "$D_{\\max}$", fontsize=6.8, color=EXACT_DK, fontweight="bold", ha="center")
        elif cd == "BCH(15,11)":
            ax.text(280, 500, "$D=F$", fontsize=6.8, color=WHITE, fontweight="bold", ha="center")
            ax.text(300, 16, "$D_{\\max}$", fontsize=6.5, color=EXACT_DK, ha="center")
        elif cd == "BCH(15,7)":
            ax.text(65, 1600, "$D=F$", fontsize=6.8, color="#5C3600", fontweight="bold", ha="center")
            ax.text(420, 45, "$D_{\\max}$", fontsize=6.8, color=WHITE, fontweight="bold", ha="center")
        elif cd == "Golay(23,12)":
            ax.text(55, 1600, "$D=F$", fontsize=6.8, color="#5C3600", fontweight="bold", ha="center")
            ax.text(420, 55, "$D_{\\max}$", fontsize=6.8, color=WHITE, fontweight="bold", ha="center")

        if k == 0:
            ax.set_ylabel("Mean burst length, $L_B$", labelpad=4)
        letter = chr(ord("c") + k)
        ax.set_title(rf"$\mathbf{{{letter}}}$  {cd}" + "\n" + f"$F={Fc}$ (certified)",
                     loc="left", pad=4, fontsize=7.5, color=INK)

    fig.text(0.53, 0.125, r"Latency-constrained maximum depth, $D_{\max}$ (hatched: $D_{\max}<F$)",
             ha="center", fontsize=7.8, color=INK)
    cax = fig.add_axes([0.26, 0.070, 0.54, 0.017])
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=CMAP_PHASE),
                      cax=cax, orientation="horizontal", ticks=[-2, -1, 0, 1, 2])
    cb.outline.set_visible(False)
    cb.set_ticklabels(["$-2$", "$-1$", "0", "$+1$", "$+2$"])
    cb.ax.tick_params(labelsize=7.3, length=2.5, width=0.65, pad=2)
    cb.set_label(r"$\log_2[\mathrm{FER}(F)\,/\,\mathrm{FER}(D_{\max})]$ (clipped at $\pm 2$)",
                 fontsize=7.6, color=INK, labelpad=4)
    fig.text(0.245, 0.078, r"$\leftarrow D=F$ wins", ha="right", va="center", fontsize=7.2,
             color=AMBER_DK, fontweight="bold")
    fig.text(0.815, 0.078, r"$D=D_{\max}$ wins $\rightarrow$", ha="left", va="center", fontsize=7.2,
             color=EXACT_DK, fontweight="bold")

    save_figure(fig, "Fig5_depth_structure")


# =========================================================================== FIG 6
def make_fig6_design() -> None:
    """Refactored Fig. 6: Full 24-design audit matrix + 10-case deep dive (unified semantics)."""
    all24 = load_csv("crosslayer_design.csv")
    misled = [r for r in all24 if float(r["fer_true_at_indep"]) > 1.01 * float(r["fer_exact"])]

    fig = plt.figure(figsize=(W_DOUBLE, 126 * MM_TO_IN))
    outer = GridSpec(2, 1, figure=fig, height_ratios=[0.50, 1.0],
                     left=0.145, right=0.985, bottom=0.08, top=0.95, hspace=0.58)

    ax_m = fig.add_subplot(outer[0])
    codes = ["Hamming(7,4)", "BCH(15,11)", "BCH(15,7)", "Golay(23,12)"]
    conds = [(64, 256), (64, 2048), (256, 256), (256, 2048), (1024, 256), (1024, 2048)]
    lookup = {(r["code"], int(r["L_B"]), int(r["D_max"])): r for r in all24}

    for r_idx, cd in enumerate(codes):
        y = len(codes) - 1 - r_idx
        for c_idx, (lb, dm) in enumerate(conds):
            row = lookup[(cd, lb, dm)]
            fe = float(row["fer_exact"])
            ft = float(row["fer_true_at_indep"])
            de, di = int(row["D_exact"]), int(row["D_indep"])
            ratio = ft / fe
            if ratio > 1.01:
                fc, ec, tc = APPROX_LT, APPROX, APPROX_DK
                txt = f"Misled\n{ratio:.2f}×"
            elif de != di:
                fc, ec, tc = SURFACE, SLATE, INK2
                txt = "Near-tie\n(<1%)"
            else:
                fc, ec, tc = EXACT_BG, EXACT_MD, EXACT_DK
                txt = "Match\n(exact)"
            ax_m.add_patch(FancyBboxPatch((c_idx + 0.06, y + 0.09), 0.88, 0.82,
                                          boxstyle="round,pad=0.02,rounding_size=0.08",
                                          fc=fc, ec=ec, lw=0.85, zorder=2))
            ax_m.text(c_idx + 0.5, y + 0.5, txt, ha="center", va="center",
                      fontsize=6.4, color=tc, fontweight="bold" if ratio > 1.01 else "normal", zorder=3)

    ax_m.set_xlim(0, len(conds))
    ax_m.set_ylim(0, len(codes))
    ax_m.set_xticks(np.arange(len(conds)) + 0.5)
    ax_m.set_xticklabels([f"$L_B={lb}$\n$D_{{\\max}}={dm}$" for lb, dm in conds], fontsize=6.8)
    ax_m.set_yticks(np.arange(len(codes)) + 0.5)
    ax_m.set_yticklabels(codes[::-1], fontsize=7.4, fontweight="bold")
    ax_m.tick_params(length=0, pad=5)
    ax_m.grid(False)
    for sp in ax_m.spines.values():
        sp.set_visible(False)
    panel_label(ax_m, "a", "Complete audit of all 24 latency-constrained designs (11 match, 3 near-tie, 10 misled)")

    bot_gs = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[1.82, 1.0], wspace=0.10)
    ax_b = fig.add_subplot(bot_gs[0, 0])
    ax_c = fig.add_subplot(bot_gs[0, 1])

    pos_b = ax_b.get_position()
    pos_c = ax_c.get_position()
    shift = 0.095
    ax_b.set_position([pos_b.x0 + shift, pos_b.y0, pos_b.width - shift * 0.72, pos_b.height])
    ax_c.set_position([pos_c.x0 + shift * 0.28, pos_c.y0, pos_c.width - shift * 0.28, pos_c.height])

    y = np.arange(len(misled))[::-1]
    fe = np.array([100.0 * float(r["fer_exact"]) for r in misled])
    ft = np.array([100.0 * float(r["fer_true_at_indep"]) for r in misled])
    fp = np.array([100.0 * float(r["fer_pred_indep"]) for r in misled])
    lat = np.array([float(r["latency_ratio"]) for r in misled])
    d_eta = np.array([100.0 * (float(r["goodput_indep"]) / float(r["goodput_exact"]) - 1.0) for r in misled])

    labels, prev = [], None
    for r in misled:
        c = r["code"]
        prefix = f"{c}  " if c != prev else "  "
        labels.append(f"{prefix}$L_B$={r['L_B']}, $D_{{\\max}}$={r['D_max']}")
        prev = c

    for idx_y in range(len(misled)):
        if idx_y % 2 == 0:
            ax_b.axhspan(y[idx_y] - 0.45, y[idx_y] + 0.45, color=SURFACE, zorder=0)
            ax_c.axhspan(y[idx_y] - 0.45, y[idx_y] + 0.45, color=SURFACE, zorder=0)

    for yi, a, b, c_val in zip(y, fe, ft, fp):
        ax_b.plot([a, b], [yi, yi], color=SLATE_LT, lw=3.0, solid_capstyle="butt", zorder=2)
        ax_b.plot([b, c_val], [yi, yi], color=APPROX_MD, lw=0.85, ls=":", zorder=2)

    ax_b.plot(fe, y, "o", ms=5.3, mfc=EXACT, mec=WHITE, mew=0.65, zorder=4)
    ax_b.plot(ft, y, "o", ms=5.3, mfc=APPROX, mec=WHITE, mew=0.65, zorder=4)
    ax_b.plot(fp, y, "D", ms=4.2, mfc=WHITE, mec=APPROX, mew=1.05, zorder=4)

    for yi, a, b in zip(y, fe, ft):
        ax_b.text(b * 1.055, yi + 0.25, f"{b / a:.2f}×", fontsize=6.5, color=APPROX_DK,
                  va="center", ha="left", fontweight="bold")

    ax_b.set_xscale("log")
    fmt_log_x(ax_b, subs=(1, 2, 5))
    ax_b.set_xlim(4.0, 72.0)
    ax_b.set_ylim(-0.6, len(misled) - 0.35)
    ax_b.set_yticks(y)
    ax_b.set_yticklabels(labels, fontsize=6.8)
    ax_b.tick_params(axis="y", length=0, pad=4)
    ax_b.grid(axis="x", color=GRID, lw=0.55)
    ax_b.grid(axis="y", visible=False)
    ax_b.spines["left"].set_visible(False)
    ax_b.set_xlabel("Frame error rate (%)", labelpad=3)
    panel_label(ax_b, "b", "FER penalty & prediction bias (10 misled cases; all have $D_{\\mathrm{ex}}=F$)")

    ax_c.barh(y, lat, height=0.54, color=APPROX, alpha=0.86, zorder=3)
    for yi, v, de_val in zip(y, lat, d_eta):
        ax_c.text(v * 1.15, yi, f"{v:g}× ({de_val:.1f}% $\\eta$)", va="center", ha="left",
                  fontsize=6.4, color=INK)

    ax_c.set_xscale("log")
    ax_c.set_xlim(1, 4200)
    ax_c.set_xticks([1, 10, 100])
    ax_c.set_xticklabels(["1", "10", "100"])
    ax_c.xaxis.set_minor_locator(NullLocator())
    ax_c.set_ylim(-0.6, len(misled) - 0.35)
    ax_c.set_yticks(y)
    ax_c.set_yticklabels([])
    ax_c.tick_params(axis="y", length=0)
    ax_c.grid(axis="x", color=GRID, lw=0.55)
    ax_c.grid(axis="y", visible=False)
    ax_c.spines["left"].set_visible(False)
    ax_c.set_xlabel(r"Delay ratio, $D_{\mathrm{ind}}/D_{\mathrm{ex}}$", labelpad=3)
    panel_label(ax_c, "c", "Delay blowup & goodput loss")

    handles = [
        Line2D([], [], color=EXACT, marker="o", ls="none", ms=5.3, mec=WHITE, label="Exact FER optimum"),
        Line2D([], [], color=APPROX, marker="o", ls="none", ms=5.3, mec=WHITE,
               label="True FER at independence estimate's depth"),
        Line2D([], [], color=APPROX, marker="D", ls="none", ms=4.2, mfc=WHITE, mec=APPROX, mew=1.05,
               label="FER predicted by independence estimate"),
    ]
    fig.legend(handles=handles, loc="center", ncol=3, bbox_to_anchor=(0.56, 0.595), fontsize=6.9,
               columnspacing=1.0, handletextpad=0.4)
    save_figure(fig, "Fig6_design_consequences")


# =========================================================================== FIG 7
def make_fig7_arq() -> None:
    """Refactored Fig. 7: Vector ARQ burst-escape mechanism + Pareto (no indigo leak!) + f=100/1000."""
    fr = [r for r in load_csv("harq_frontier.csv")
          if r["code"] == "BCH(31,21)" and r["p_b"] == "0.3" and r["L_B"] == "1024"
          and r["FB"] == "100" and r["M"] == "3"]
    pts = [r for r in load_csv("harq_points.csv")
           if r["code"] == "BCH(31,21)" and r["p_b"] == "0.3" and r["L_B"] == "1024"
           and r["FB"] == "100" and r["M"] == "3"]
    hq = load_csv("harq_exact.csv")

    fig = plt.figure(figsize=(W_DOUBLE, 128 * MM_TO_IN))
    outer = GridSpec(2, 1, figure=fig, height_ratios=[0.56, 1.0],
                     left=0.085, right=0.985, bottom=0.082, top=0.945, hspace=0.35)

    # (a) Pure vector ARQ Burst-Escape Mechanism
    ax_m = fig.add_subplot(outer[0])
    ax_m.set_xlim(0, 100)
    ax_m.set_ylim(0, 34)
    ax_m.axis("off")

    burst_x0, burst_x1 = 21.0, 65.0
    ax_m.add_patch(Rectangle((burst_x0, 2.5), burst_x1 - burst_x0, 29.0,
                             fc="#DCE4EA", ec="none", alpha=0.65, zorder=0))
    ax_m.plot([burst_x0, burst_x0], [2.5, 31.5], color=SLATE, lw=0.85, ls="--", zorder=1)
    ax_m.plot([burst_x1, burst_x1], [2.5, 31.5], color=SLATE, lw=0.85, ls="--", zorder=1)
    ax_m.text((burst_x0 + burst_x1) / 2, 29.6, "Bad-state channel burst (mean length $L_B$)",
              ha="center", va="center", fontsize=7.2, color=INK, fontweight="bold")
    ax_m.text((burst_x1 + 98) / 2, 29.6, "Good-state channel",
              ha="center", va="center", fontsize=7.2, color=EXACT_DK, fontweight="bold")

    def draw_cross(ax, cx, cy, sz=0.9, col=APPROX):
        ax.plot([cx - sz, cx + sz], [cy - sz * 1.1, cy + sz * 1.1], color=col, lw=1.6, zorder=5)
        ax.plot([cx - sz, cx + sz], [cy + sz * 1.1, cy - sz * 1.1], color=col, lw=1.6, zorder=5)

    def draw_check(ax, cx, cy, col=EXACT):
        ax.plot([cx - 1.1, cx - 0.2, cx + 1.3], [cy - 0.1, cy - 1.1, cy + 1.2],
                color=col, lw=1.8, solid_capstyle="round", solid_joinstyle="round", zorder=5)

    # Track 1: Immediate retransmission (w = 0)
    y1 = 18.8
    ax_m.annotate("", xy=(97, y1), xytext=(18, y1),
                  arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.75, mutation_scale=8), zorder=1)
    ax_m.text(0.5, y1 + 2.6, "Immediate retry\n($w=0$)", fontsize=7.2, color=APPROX_DK,
              fontweight="bold", va="center", ha="left")
    bw, bh, fg = 10.5, 5.4, 3.6
    for idx_a, x0 in enumerate([23.5, 23.5 + bw + fg, 23.5 + 2 * (bw + fg)]):
        ax_m.add_patch(FancyBboxPatch((x0, y1), bw, bh, boxstyle="round,pad=0.1,rounding_size=0.6",
                                      fc=APPROX, ec=APPROX_DK, lw=0.75, zorder=3))
        ax_m.text(x0 + bw / 2, y1 + bh / 2, f"Try {idx_a+1}\n$D=F$", ha="center", va="center",
                  fontsize=6.5, color=WHITE, fontweight="bold", zorder=4)
        draw_cross(ax_m, x0 + bw / 2, y1 + bh + 1.9)
        if idx_a < 2:
            ax_m.text(x0 + bw + fg / 2, y1 - 1.6, "$f$", ha="center", va="top", fontsize=6.6, color=INK2)
    ax_m.plot([62.8, 68.5], [y1 + bh / 2 + 0.5, y1 + bh / 2 + 0.5], color=APPROX, lw=0.85, ls=":", zorder=2)
    ax_m.text(69.5, y1 + bh / 2 + 0.9,
              "Correlated failure trap\n($\\rho = 0.66$–$0.93$, $\\varepsilon_M \\gg \\mathrm{FER}^M$)",
              ha="left", va="center", fontsize=6.7, color=APPROX_DK, fontweight="bold")

    # Track 2: Backoff wait before retry (w > 0)
    y2 = 6.2
    ax_m.annotate("", xy=(97, y2), xytext=(18, y2),
                  arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.75, mutation_scale=8), zorder=1)
    ax_m.text(0.5, y2 + 2.6, "Backoff wait\n($w>0$)", fontsize=7.2, color=AMBER_DK,
              fontweight="bold", va="center", ha="left")
    ax_m.add_patch(FancyBboxPatch((23.5, y2), bw, bh, boxstyle="round,pad=0.1,rounding_size=0.6",
                                  fc=APPROX, ec=APPROX_DK, lw=0.75, zorder=3))
    ax_m.text(23.5 + bw / 2, y2 + bh / 2, "Try 1\n$D=F$", ha="center", va="center",
              fontsize=6.5, color=WHITE, fontweight="bold", zorder=4)
    draw_cross(ax_m, 23.5 + bw / 2, y2 + bh + 1.9)
    ax_m.text(23.5 + bw + fg / 2, y2 - 1.6, "$f$", ha="center", va="top", fontsize=6.6, color=INK2)
    wx0, wx1 = 23.5 + bw + fg, 69.0
    ax_m.add_patch(Rectangle((wx0, y2 + 1.6), wx1 - wx0, 2.2, fc=AMBER, ec=AMBER_DK, lw=0.6, zorder=3))
    ax_m.text((wx0 + wx1) / 2, y2 - 1.6, "Backoff wait $w$ (escapes burst)",
              ha="center", va="top", fontsize=6.7, color=AMBER_DK, fontweight="bold")
    ax_m.add_patch(FancyBboxPatch((wx1, y2), bw, bh, boxstyle="round,pad=0.1,rounding_size=0.6",
                                  fc=EXACT, ec=EXACT_DK, lw=0.8, zorder=3))
    ax_m.text(wx1 + bw / 2, y2 + bh / 2, "Try 2\n$D=F$", ha="center", va="center",
              fontsize=6.5, color=WHITE, fontweight="bold", zorder=4)
    draw_check(ax_m, wx1 + bw / 2, y2 + bh + 2.0)
    ax_m.text(wx1 + bw + 1.8, y2 + bh / 2 + 0.8, "Burst escape &\n$\\mathrm{FER}^M$ restored",
              ha="left", va="center", fontsize=6.7, color=EXACT_DK, fontweight="bold")
    ax_m.text(97.0, 2.0, "Time $\\tau$", ha="right", va="top", fontsize=6.8, color=INK2)
    panel_label(ax_m, "a", "Mechanism: why waiting at $D=F$ beats immediate retransmission", x=0.0)

    # Bottom row — STRICT SEMANTIC COLORS:
    # D=F + wait = Warm Amber (matches D=F in Figs. 5 & 9!), D=256F + wait = Petrol Teal (matches deep D in Figs. 5 & 9!),
    # Open-loop exact = Charcoal dotted, Immediate retry = Slate/Terracotta!
    bot_gs = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[1.35, 1.0], wspace=0.28)
    ax_b = fig.add_subplot(bot_gs[0, 0])
    ax_c = fig.add_subplot(bot_gs[0, 1])

    T = np.array([float(r["T"]) for r in fr])
    F = 6
    ax_b.step(T, [float(r["depth_1F"]) for r in fr], where="post", color=AMBER_DK, lw=2.0,
              label=r"$D=F$, optimal wait", zorder=4)
    ax_b.step(T, [float(r["open"]) for r in fr], where="post", color=INK, lw=1.0, ls=":",
              label="Best open-loop sequence", zorder=5)
    ax_b.step(T, [float(r["depth_256F"]) for r in fr], where="post", color=EXACT, lw=1.7, ls="--",
              label=r"$D=256F$, optimal wait", zorder=3)

    pts_sorted = sorted(pts, key=lambda r: int(r["D"]))
    lat_nw = [float(r["lat_imm"]) for r in pts_sorted]
    res_nw = [float(r["resid_imm"]) for r in pts_sorted]
    ax_b.plot(lat_nw, res_nw, color=SLATE, lw=1.1, ls="-.", marker="o", ms=4.8,
              mfc=WHITE, mec=APPROX, mew=1.1, label="Immediate retry ($w=0$)", zorder=6)
    offsets_nw = {1: (6, 3), 4: (5, 4), 16: (5, 4), 64: (5, 4), 256: (5, 5)}
    for r in pts_sorted:
        k = int(r["D"]) // F
        dx, dy = offsets_nw[k]
        ax_b.annotate(f"$D={k}F$" if k > 1 else "$D=F$", (float(r["lat_imm"]), float(r["resid_imm"])),
                      xytext=(dx, dy), textcoords="offset points", fontsize=6.5, color=INK2,
                      ha="left")

    ind = float([r for r in pts_sorted if int(r["D"]) == F][0]["indep"])
    ax_b.axhline(ind, color=APPROX, lw=1.0, ls="--", zorder=2)
    ax_b.text(T[0] * 1.06, ind * 0.72, r"Independence estimate, $\mathrm{FER}(F)^3$",
              color=APPROX_DK, fontsize=6.8, va="top")

    lat256, res256 = lat_nw[-1], res_nw[-1]
    res_df_same = float(fr[-1]["depth_1F"])
    ax_b.annotate("", xy=(lat256, res_df_same * 1.08), xytext=(lat256, res256 * 0.90),
                  arrowprops=dict(arrowstyle="<->", color=AMBER_DK, lw=1.0))
    ax_b.text(lat256 * 0.84, math.sqrt(res256 * res_df_same), f"{res256/res_df_same:.1f}× lower\nloss at same $\\Lambda$",
              fontsize=6.5, color=AMBER_DK, ha="right", va="center", fontweight="bold")

    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    fmt_pow10_y(ax_b)
    ax_b.xaxis.set_major_locator(LogLocator(base=10, subs=(1,)))
    ax_b.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"$10^{{{int(round(np.log10(v)))}}}$" if v > 0 else ""))
    ax_b.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
    ax_b.xaxis.set_minor_formatter(NullFormatter())
    ax_b.set_xlim(T[0] / 1.25, T[-1] * 1.65)
    ax_b.set_ylim(ind / 4.2, 0.12)
    ax_b.set_xlabel(r"Worst-case latency, $\Lambda$ (channel uses)", labelpad=3)
    ax_b.set_ylabel(r"Residual loss after $M=3$ attempts, $\varepsilon_3$", labelpad=3)
    ax_b.legend(loc="upper right", fontsize=6.7, handlelength=2.0, borderaxespad=0.2)
    panel_label(ax_b, "b", r"Exact latency–loss frontier: BCH(31,21), $L_B=1024$, $f=100$")

    # (c) Independence breakdown across M=2,3,4 for BOTH f=100 and f=1000
    marks = {"Hamming(7,4)": "o", "BCH(31,21)": "s", "BCH(63,45)": "^"}
    code_off = {"Hamming(7,4)": -0.10, "BCH(31,21)": 0.0, "BCH(63,45)": 0.10}
    fb_specs = [("100", -0.15, APPROX, APPROX_DK),
                ("1000", +0.15, SLATE, INK2)]

    for fb, fb_shift, col_fill, col_edge in fb_specs:
        sub = [r for r in hq if r["FB"] == fb and r["D_star"] == r["F"]]
        for cd, mk in marks.items():
            rr = [r for r in sub if r["code"] == cd]
            xs = np.array([int(r["M"]) + fb_shift + code_off[cd] * 0.65 for r in rr])
            ys = np.array([float(r["indep_ratio"]) for r in rr])
            fcols = [col_fill if r["p_b"] == "1.0" else WHITE for r in rr]
            ax_c.scatter(xs, ys, marker=mk, s=22, facecolors=fcols, edgecolors=col_edge,
                         linewidths=0.85, zorder=4 if fb == "100" else 3)

    ax_c.annotate(r"Up to $2.6\times10^5\times$" + "\n($f=100$)", xy=(3.85, 2.6e5), xytext=(4.46, 1.4e6),
                  fontsize=6.4, color=APPROX_DK, fontweight="bold", ha="right", va="top",
                  arrowprops=dict(arrowstyle="->", color=APPROX_DK, lw=0.8))

    ax_c.set_yscale("log")
    fmt_pow10_y(ax_c)
    ax_c.set_xticks([2, 3, 4])
    ax_c.set_xlim(1.5, 4.58)
    ax_c.set_ylim(3.0, 2.8e6)
    ax_c.set_xlabel("Maximum attempts, $M$", labelpad=3)
    ax_c.set_ylabel(r"Understatement, $\varepsilon_M / \mathrm{FER}(F)^M$", labelpad=3)
    panel_label(ax_c, "c", "Independence breakdown ($D=F$, $w=0$)")

    leg_c = [
        Line2D([], [], color=APPROX_DK, marker="o", ls="none", ms=4.3, mfc=APPROX, label="$f=100$ (filled: $p_B=1$)"),
        Line2D([], [], color=INK2, marker="o", ls="none", ms=4.3, mfc=SLATE, label="$f=1000$ (open: $p_B=0.3$)"),
        Line2D([], [], color=INK, marker="o", ls="none", ms=4.0, mfc=WHITE, label="Hamming(7,4)"),
        Line2D([], [], color=INK, marker="s", ls="none", ms=4.0, mfc=WHITE, label="BCH(31,21)"),
        Line2D([], [], color=INK, marker="^", ls="none", ms=4.2, mfc=WHITE, label="BCH(63,45)"),
    ]
    ax_c.legend(handles=leg_c, loc="upper left", fontsize=6.1, handletextpad=0.3,
                labelspacing=0.22, borderaxespad=0.2)

    save_figure(fig, "Fig7_retry_arq")


# =========================================================================== FIG 8 (NEW!)
def make_fig8_row_assignment() -> None:
    """NEW Fig. 8: Zero-overlap arrows & legend + strict color semantics (no terracotta misuse!)."""
    exh = load_csv("row_exhaustive_table.csv")

    local_rows = []
    tex_path = REPO_ROOT / "manuscript" / "tab_local_body.tex"
    for line in tex_path.read_text(encoding="utf-8").splitlines():
        if "&" in line and not line.strip().startswith("\\"):
            parts = [p.strip().rstrip("\\").strip() for p in line.split("&")]
            if len(parts) >= 6:
                F_v, D_v, LB_v = int(parts[0]), int(parts[1]), float(parts[2])
                fc, fs = float(parts[3]), float(parts[5])
                dtau = D_v / tau_c_from_params(0.001, 0.3, 0.015, LB_v)
                local_rows.append(dict(F=F_v, D=D_v, L_B=LB_v, d_tau=dtau, pen=100.0 * (fs / fc - 1.0)))

    fig = plt.figure(figsize=(W_DOUBLE, 84 * MM_TO_IN))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.05, 1.32],
                  left=0.075, right=0.985, bottom=0.14, top=0.885, wspace=0.25)

    # (a) Exact F=2 U-shaped gap curve (Remark 2) for Hamming(7,4), D=32
    ax_a = fig.add_subplot(gs[0, 0])
    D_demo = 32
    d1s = np.arange(1, D_demo)
    for LB, col, ls, lbl in [(16, EXACT, "-", "$L_B=16$ ($D/\\tau_c=2.2$)"),
                             (64, AMBER_DK, "--", "$L_B=64$ ($D/\\tau_c=0.53$)")]:
        fers = np.array([fer_general(7, 1, [int(d1)], D_demo - int(d1), LB) for d1 in d1s])
        rel_pen = 100.0 * (fers / fers[0] - 1.0)
        ax_a.plot(d1s, rel_pen, color=col, lw=1.75, ls=ls, label=lbl, zorder=3)
        ax_a.plot(1, rel_pen[0], "o", ms=5.0, mfc=col, mec=WHITE, mew=0.6, zorder=5)
        ax_a.plot(D_demo // 2, rel_pen[D_demo // 2 - 1], "D", ms=4.6, mfc=INK, mec=WHITE, mew=0.5, zorder=5)
        ax_a.plot(D_demo - 1, rel_pen[-1], "s", ms=4.4, mfc=WHITE, mec=col, mew=1.05, zorder=5)

    ax_a.annotate("Contiguous ($\\Delta_1=1$)\nglobal optimum", xy=(1.2, 0.02), xytext=(8.8, 0.05),
                  fontsize=6.5, color=EXACT_DK, fontweight="bold", va="bottom",
                  arrowprops=dict(arrowstyle="->", color=EXACT_DK, lw=0.75))
    ax_a.annotate("Max spread ($\\Delta_1=D/2$)", xy=(16, 2.75), xytext=(16, 2.02),
                  fontsize=6.5, color=INK, ha="center", va="top", fontweight="bold",
                  arrowprops=dict(arrowstyle="->", color=INK, lw=0.75))
    # Routed STRICTLY OUTSIDE the teal curve on the far-right — ZERO line crossing!
    ax_a.annotate("Wrap-adjacent\n($g=1$, 2nd best)", xy=(31.0, 1.10), xytext=(28.5, 3.35),
                  fontsize=6.4, color=INK2, ha="center",
                  arrowprops=dict(arrowstyle="->", color=INK2, lw=0.75, connectionstyle="arc3,rad=-0.18"))

    ax_a.set_xlim(-0.2, 34.5)
    ax_a.set_ylim(-0.22, 4.15)
    ax_a.set_xticks([1, 8, 16, 24, 31])
    ax_a.set_xlabel(r"Within-column row gap, $\Delta_1 = r_1 - r_0$ ($D=32$)", labelpad=3)
    ax_a.set_ylabel("FER increase over contiguous (%)", labelpad=3)
    ax_a.legend(loc="upper left", fontsize=6.6, handlelength=2.0, borderaxespad=0.2)
    panel_label(ax_a, "a", "Remark 2: U-shaped gap law ($F=2$, CWER invariant)")

    # (b) Complete 38-instance benchmark — raised y-top (650%) so legend NEVER touches data,
    # charcoal diamonds for exact severe-burst cases (no terracotta misuse!), zero crossing arrows!
    ax_b = fig.add_subplot(gs[0, 1])

    exh_base_x, exh_base_y = [], []
    exh_ext_x, exh_ext_y, exh_ext_tag = [], [], []
    for r in exh:
        fc, fs = float(r["fer_contig"]), float(r["fer_maxstride"])
        pen = 100.0 * (fs / fc - 1.0)
        dt = float(r["D_over_tau"])
        if float(r["p_g"]) == 0.001 and float(r["p_b"]) == 0.3 and float(r["p_bar"]) == 0.015:
            exh_base_x.append(dt)
            exh_base_y.append(pen)
        else:
            exh_ext_x.append(dt)
            exh_ext_y.append(pen)
            if float(r["p_b"]) == 1.0:
                exh_ext_tag.append("solid")
            elif float(r["p_g"]) == 0.0:
                exh_ext_tag.append("pure")
            elif float(r["p_bar"]) == 0.2:
                exh_ext_tag.append("high")
            else:
                exh_ext_tag.append("")

    loc_x = [r["d_tau"] for r in local_rows]
    loc_y = [r["pen"] for r in local_rows]

    ax_b.scatter(exh_base_x, exh_base_y, marker="o", s=30, facecolors=EXACT_LT, edgecolors=EXACT_DK,
                 linewidths=0.95, label="Exhaustive, base channel ($n\\in\\{7,15\\}$, 10 cases)", zorder=4)
    ax_b.scatter(loc_x, loc_y, marker="s", s=26, facecolors=AMBER, edgecolors=AMBER_DK,
                 linewidths=0.75, label="Long-frame local search ($F=12$–$32$, 24 cases)", zorder=5)
    ax_b.scatter(exh_ext_x, exh_ext_y, marker="D", s=36, facecolors=INK, edgecolors=WHITE,
                 linewidths=0.65, label="Exhaustive, severe burst channels (4 cases)", zorder=6)

    for xv, yv, tag in zip(exh_ext_x, exh_ext_y, exh_ext_tag):
        if tag == "solid":
            ax_b.annotate("Solid ($p_B=1$): +84.8%", xy=(xv, yv), xytext=(4.2, 84.8),
                          fontsize=6.4, color=INK, fontweight="bold", va="center", ha="left",
                          arrowprops=dict(arrowstyle="->", color=INK, lw=0.75))
        elif tag == "pure":
            # Curved arc cleanly ABOVE the (2.1, 21.8) orange square — ZERO crossing!
            ax_b.annotate("Pure burst ($p_G=0$)\n+20.6%", xy=(xv, yv), xytext=(0.75, 42.0),
                          fontsize=6.3, color=INK, va="center", ha="center",
                          arrowprops=dict(arrowstyle="->", color=INK, lw=0.75,
                                          shrinkB=4, connectionstyle="arc3,rad=-0.22"))
        elif tag == "high":
            ax_b.annotate("High BER ($\\bar{p}=0.2$)", xy=(xv, yv), xytext=(5.0, 3.6),
                          fontsize=6.3, color=INK2, va="center", ha="left")

    top_loc = max(local_rows, key=lambda r: r["pen"])
    ax_b.annotate(f"$F={top_loc['F']}, D={top_loc['D']}$: +{top_loc['pen']:.1f}%",
                  xy=(top_loc["d_tau"], top_loc["pen"]), xytext=(12.5, 52.0),
                  fontsize=6.4, color=AMBER_DK, fontweight="bold", ha="center",
                  arrowprops=dict(arrowstyle="->", color=AMBER_DK, lw=0.75, shrinkB=4))

    ax_b.text(0.98, 0.045, "Contiguous rows ranked #1 in all 38 / 38 instances\n(up to 32,509 assignments searched; 0 counterexamples)",
              transform=ax_b.transAxes, fontsize=6.3, color=EXACT_DK, fontweight="bold",
              ha="right", va="bottom",
              bbox=dict(boxstyle="round,pad=0.25", fc=EXACT_BG, ec=EXACT_MD, lw=0.6))

    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax_b.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"+{v:g}%"))
    ax_b.set_xlim(0.07, 40)
    ax_b.set_ylim(0.38, 650)
    ax_b.set_xlabel(r"Normalized depth vs. correlation time, $D / \tau_c$", labelpad=3)
    ax_b.set_ylabel("Max-spread penalty over contiguous (%)", labelpad=3)
    ax_b.legend(loc="upper left", fontsize=6.1, handletextpad=0.3, borderaxespad=0.22)
    panel_label(ax_b, "b", "Spreading penalty across all 38 tested instances")

    save_figure(fig, "Fig8_row_assignment")


# =========================================================================== FIG 9
def make_fig9_grand() -> None:
    """Refactored Fig. 9: 100% color-consistent between phase maps (a,b) and curves (c,d)!
    Warm Amber = BD D=F (intra-frame), Petrol Teal = BD best D<=2048, Indigo = List decoder.
    """
    verdicts = [r for r in load_csv("grand_verdicts.csv") if abs(float(r["p_g"]) - 0.001) < 1e-9]
    soft = [r for r in load_csv("grand_pb_sweep.csv")
            if abs(float(r["p_b"]) - 0.3) < 1e-9 and abs(float(r["p_g"]) - 1e-3) < 1e-9]
    soft_bounds = {
        int(r["L_B"]): (100.0 * float(r["ideal_lower"]), 100.0 * float(r["ideal_upper"]), 100.0 * float(r["fer_pool"]))
        for r in load_csv("grand_bounds.csv")
        if r["code"] == "BCH(31,21)" and abs(float(r["p_b"]) - 0.3) < 1e-9 and abs(float(r["p_g"]) - 1e-3) < 1e-9
    }
    solid = [r for r in load_csv("grand_solid_results.csv") if r["code"] == "BCH(63,45)"]
    solid_bounds = {
        int(r["L_B"]): (100.0 * float(r["ideal_lower"]), 100.0 * float(r["ideal_upper"]), 100.0 * float(r["fer_pool"]))
        for r in load_csv("grand_bounds_solid.csv")
        if r["code"] == "BCH(63,45)"
    }

    fig = plt.figure(figsize=(W_DOUBLE, 140 * MM_TO_IN))
    outer = GridSpec(2, 1, figure=fig, height_ratios=[0.96, 1.04],
                     left=0.08, right=0.985, bottom=0.135, top=0.855, hspace=0.45)

    top_gs = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], wspace=0.14)
    pbs = [0.1, 0.3, 0.5, 0.7, 0.9, 1.0]
    lbs = [8, 16, 32, 64, 256, 1024]

    # UNIFIED COLOR SEMANTICS:
    # '+' (List beats D=F) -> COMP_LT (Indigo)
    # '-' (BD D=F beats List) -> AMBER_LT (Warm Amber — exact match to D=F in Fig. 5 & Fig. 9c,d!)
    # 'o' (Undecided vs D=F) -> SURFACE (Neutral grey)
    fill_map = {"+": COMP_LT, "-": AMBER_LT, "o": SURFACE}

    for idx_c, (cd, Fc, red_bits) in enumerate([("BCH(31,21)", 6, 10), ("BCH(63,45)", 3, 18)]):
        ax = fig.add_subplot(top_gs[0, idx_c])
        sub = {(round(float(r["p_b"]), 2), int(r["L_B"])): r for r in verdicts if r["code"] == cd}
        for i_pb, pb in enumerate(pbs):
            for j_lb, lb in enumerate(lbs):
                row = sub[(round(pb, 2), lb)]
                v_df = row["vs_DF"]
                v_best = row["vs_best"]
                ax.add_patch(Rectangle((j_lb, i_pb), 1.0, 1.0, fc=fill_map[v_df], ec=WHITE, lw=1.2, zorder=1))

                if v_df == "+" and v_best == "+":
                    ax.plot(j_lb + 0.5, i_pb + 0.5, marker="D", ms=6.0, mfc=COMP_DK, mec=WHITE, mew=0.6, zorder=3)
                elif v_df == "+" and v_best == "-":
                    ax.plot(j_lb + 0.5, i_pb + 0.5, marker="D", ms=5.3, mfc=WHITE, mec=COMP_DK, mew=1.1, zorder=3)
                    ax.text(j_lb + 0.88, i_pb + 0.12, "$D^*$", fontsize=5.3, color=EXACT_DK,
                            ha="right", va="bottom", fontweight="bold")
                elif v_df == "+" and v_best == "o":
                    ax.plot(j_lb + 0.5, i_pb + 0.5, marker="o", ms=5.0, mfc=COMP, mec=WHITE, mew=0.5, zorder=3)
                elif v_df == "-" and v_best == "-":
                    ax.text(j_lb + 0.5, i_pb + 0.5, "BD", fontsize=6.4, color=AMBER_DK,
                            ha="center", va="center", fontweight="bold", zorder=3)
                elif v_df == "o" and v_best == "-":
                    ax.text(j_lb + 0.5, i_pb + 0.5, r"$\circ$ / $D^*$", fontsize=5.9, color=EXACT_DK,
                            ha="center", va="center", fontweight="bold", zorder=3)
                else:
                    ax.plot(j_lb + 0.5, i_pb + 0.5, marker="o", ms=4.2, mfc="none", mec=SLATE, mew=0.9, zorder=3)

        ax.set_xlim(0, len(lbs))
        ax.set_ylim(0, len(pbs))
        ax.set_xticks(np.arange(len(lbs)) + 0.5)
        ax.set_xticklabels([str(v) for v in lbs])
        ax.set_yticks(np.arange(len(pbs)) + 0.5)
        ax.set_yticklabels([f"{v:g}" for v in pbs] if idx_c == 0 else [])
        ax.tick_params(length=0, pad=3)
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_xlabel("Mean burst length, $L_B$", labelpad=3)
        if idx_c == 0:
            ax.set_ylabel("Bad-state bit error prob., $p_B$", labelpad=4)
        letter = "a" if idx_c == 0 else "b"
        panel_label(ax, letter, f"{cd}, $F={Fc}$ ({red_bits} parity bits)")

    top_handles = [
        Patch(fc=AMBER_LT, ec=AMBER_DK, lw=0.7, label="BD $D=F$ beats list decoder (BD)"),
        Patch(fc=COMP_LT, ec=COMP, lw=0.7, label="List beats $D=F$ (dot: vs. $D^*$ undecided)"),
        Line2D([], [], color=COMP_DK, marker="D", ls="none", ms=5.4, label="List beats ALL $D\\leq 2048$"),
        Line2D([], [], color=COMP_DK, marker="D", ls="none", ms=5.0, mfc=WHITE, mew=1.1,
               label="List beats $D=F$, loses to deep $D^*$"),
        Line2D([], [], color=SLATE, marker="o", ls="none", ms=4.4, mfc="none", mew=0.9,
               label="Undecided vs. $D=F$ ($\\circ$; $D^*$: deep BD wins)"),
    ]
    fig.legend(handles=top_handles, loc="upper center", ncol=2, bbox_to_anchor=(0.52, 0.992),
               fontsize=6.4, columnspacing=1.1, handletextpad=0.45, labelspacing=0.35)

    # Bottom row — EXACT 1-to-1 color match with top phase maps!
    bot_gs = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], wspace=0.22)
    ax_c = fig.add_subplot(bot_gs[0, 0])
    ax_d = fig.add_subplot(bot_gs[0, 1])

    series = [
        ("list", "Likelihood-ordered list decoder (no interleaver)", COMP, "-", "o", 1.9),
        ("fer_bd_d1", "BD decoding, no interleaver ($D=1$)", SLATE, ":", "s", 1.35),
        ("fer_bd_dF", "BD decoding, intra-frame ($D=F$)", AMBER_DK, "--", "^", 1.65),
        ("fer_bd_best", r"BD decoding, best $D\leq 2048$ ($D^*$)", EXACT, "-", "D", 1.75),
    ]

    L_soft = np.array([int(r["L_B"]) for r in soft], dtype=float)
    y_lo = np.array([soft_bounds[int(lb)][0] for lb in L_soft])
    y_hi = np.array([soft_bounds[int(lb)][1] for lb in L_soft])
    y_pool = np.array([soft_bounds[int(lb)][2] for lb in L_soft])
    ax_c.fill_between(L_soft, y_lo, y_hi, color=COMP_LT, alpha=0.85, zorder=2,
                      label="Certified ideal-decoder interval")
    for key, lbl, col, ls, mk, lw in series:
        yv = y_pool if key == "list" else 100.0 * np.array([float(r[key]) for r in soft])
        ax_c.plot(L_soft, yv, color=col, ls=ls, lw=lw, marker=mk, ms=4.0 if mk != "D" else 3.5,
                  mec=WHITE, mew=0.45, label=lbl, zorder=4 if key == "list" else 3)

    ax_c.annotate("Certified worse than $D=F$\n(exact ideal bound, width 0)", xy=(16, y_pool[1]), xytext=(52, 29.5),
                  fontsize=6.4, color=COMP_DK, fontweight="bold",
                  arrowprops=dict(arrowstyle="->", color=COMP_DK, lw=0.75))
    ax_c.set_xscale("log", base=2)
    ax_c.set_yscale("log")
    fmt_log_y(ax_c, subs=(1, 2, 5))
    ax_c.xaxis.set_major_locator(FixedLocator([8, 16, 32, 64, 256, 1024]))
    ax_c.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))
    ax_c.xaxis.set_minor_locator(NullLocator())
    ax_c.set_xlim(6.5, 1300)
    ax_c.set_ylim(4.5, 42)
    ax_c.set_xlabel("Mean burst length, $L_B$", labelpad=3)
    ax_c.set_ylabel("Frame error rate (%)", labelpad=4)
    panel_label(ax_c, "c", r"Soft bursts: BCH(31,21), $F=6$, $p_B=0.3$, $p_G=10^{-3}$")

    L_sol = np.array([int(r["L_B"]) for r in solid], dtype=float)
    sol_lo = np.array([solid_bounds[int(lb)][0] for lb in L_sol])
    sol_hi = np.array([solid_bounds[int(lb)][1] for lb in L_sol])
    sol_pool = np.array([solid_bounds[int(lb)][2] for lb in L_sol])
    ax_d.axvspan(6.2, 22.6, color=COMP_BG, zorder=0)
    ax_d.axvspan(22.6, 362, color=EXACT_BG, zorder=0)
    ax_d.fill_between(L_sol, sol_lo, sol_hi, color=COMP_LT, alpha=0.90, zorder=2)
    for key, lbl, col, ls, mk, lw in series:
        yv = sol_pool if key == "list" else 100.0 * np.array([float(r[key]) for r in solid])
        ax_d.plot(L_sol, yv, color=col, ls=ls, lw=lw, marker=mk, ms=4.0 if mk != "D" else 3.5,
                  mec=WHITE, mew=0.45, zorder=4 if key == "list" else 3)

    ax_d.text(11.3, 4.9, "List decoder\nwins all $D$", fontsize=6.5, color=COMP_DK,
              ha="center", va="center", fontweight="bold")
    ax_d.text(90, 0.58, "Deep interleaver ($D^*$) wins\n(burst exceeds redundancy)", fontsize=6.4, color=EXACT_DK,
              ha="center", va="bottom", fontweight="bold")

    ax_d.set_xscale("log", base=2)
    ax_d.set_yscale("log")
    fmt_log_y(ax_d, subs=(1, 2, 5))
    ax_d.xaxis.set_major_locator(FixedLocator([8, 16, 32, 64, 128, 256, 512, 1024]))
    ax_d.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))
    ax_d.xaxis.set_minor_locator(NullLocator())
    ax_d.set_xlim(6.2, 1300)
    ax_d.set_ylim(0.48, 30)
    ax_d.set_xlabel("Mean burst length, $L_B$", labelpad=3)
    panel_label(ax_d, "d", r"Solid bursts: BCH(63,45), $F=3$, $p_B=1$, $p_G=0$")

    bot_h, bot_l = ax_c.get_legend_handles_labels()
    fig.legend(bot_h, bot_l, loc="lower center", ncol=3, bbox_to_anchor=(0.52, 0.005),
               fontsize=6.3, columnspacing=1.0)
    save_figure(fig, "Fig9_grand_comparison")


if __name__ == "__main__":
    targets = sys.argv[1:] or ["3", "4", "5", "6", "7", "8", "9"]
    dispatch = {
        "3": make_fig3_runtime,
        "4": make_fig4_independence,
        "5": make_fig5_depth,
        "6": make_fig6_design,
        "7": make_fig7_arq,
        "8": make_fig8_row_assignment,
        "9": make_fig9_grand,
    }
    for t in targets:
        dispatch[t]()
    print("All requested data figures generated cleanly.")
