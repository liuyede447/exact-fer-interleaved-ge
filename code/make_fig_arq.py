"""Figure for the retry-limited ARQ section (reads ../results/harq_frontier.csv, harq_points.csv,
harq_exact.csv written by harq_exact.py).  Style and colours as in make_figs.py."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from make_figs import (APPROX, AUX, COL2, EXACT, EXACT_DK, INK2, REF_DK, FuncFormatter, logx, logy,  # noqa: E402
                       panel, plt, rows, save)

CASE = dict(code="BCH(31,21)", p_b="0.3", L_B="1024", FB="100", M="3")


def sel(rr, **kw):
    return [r for r in rr if all(r[k] == v for k, v in kw.items())]


def fig_arq():
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(COL2, 2.55), gridspec_kw=dict(width_ratios=[1.45, 1]))
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.165, top=0.90, wspace=0.30)

    # (a) residual loss versus worst-case latency for one correlated case
    fr = sel(rows("harq_frontier.csv"), **CASE)
    T = np.array([float(r["T"]) for r in fr])
    F = 6
    ax.step(T, [float(r[f"depth_1F"]) for r in fr], where="post", color=EXACT, lw=1.8,
            label=r"$D=F$, best wait", zorder=4)
    ax.step(T, [float(r[f"depth_256F"]) for r in fr], where="post", color=AUX, lw=1.4, ls=(0, (4, 1.8)),
            label=r"$D=256F$, best wait", zorder=3)
    ax.step(T, [float(r["open"]) for r in fr], where="post", color="#1A1A1A", lw=0.9, ls=(0, (1, 1.2)),
            label="best open-loop sequence", zorder=5)
    pts = sel(rows("harq_points.csv"), **CASE)
    for r in pts:
        k = int(r["D"]) // F
        ax.plot(float(r["lat_imm"]), float(r["resid_imm"]), "o", ms=4.2, mfc="white", mec=REF_DK, mew=0.9, zorder=6)
        ax.annotate(f"{k}F" if k > 1 else "F", (float(r["lat_imm"]), float(r["resid_imm"])), xytext=(4, 2),
                    textcoords="offset points", fontsize=7, color=INK2)
    ax.plot([], [], "o", ms=4.2, mfc="white", mec=REF_DK, mew=0.9, label="no wait (label: depth)")
    ind = float(sel(pts, D=str(F))[0]["indep"])
    ax.axhline(ind, color=APPROX, lw=1.0, ls=(0, (3, 2)), zorder=2)
    ax.text(T[0] * 1.05, ind * 0.62, r"independence estimate $\mathrm{FER}(F)^3$", color=APPROX, fontsize=7,
            va="top")
    ax.set_xscale("log"); ax.set_yscale("log"); logx(ax, subs=(1,)); logy(ax, subs=(1,))
    ax.set_xlim(T[0] / 1.15, T[-1] * 1.15); ax.set_ylim(ind / 4, 0.1)
    ax.set_xlabel(r"worst-case latency $\Lambda$ (channel uses)")
    ax.set_ylabel(r"residual loss after $M=3$ attempts")
    panel(ax, "a", "BCH(31,21), $F=6$, $p_B=0.3$, $L_B=1024$, $f=100$")
    ax.legend(loc="upper right", fontsize=7, handlelength=2.2, borderaxespad=0.2)

    # (b) error of the independence estimate at D = F, immediate retransmission
    ex = [r for r in rows("harq_exact.csv") if r["FB"] == "100" and float(r["rho"]) > 0.5]
    marks = {"Hamming(7,4)": "o", "BCH(31,21)": "s", "BCH(63,45)": "^"}
    off = {"Hamming(7,4)": -0.18, "BCH(31,21)": 0.0, "BCH(63,45)": 0.18}
    for code, mk in marks.items():
        rr = [r for r in ex if r["code"] == code]
        x = np.array([int(r["M"]) + off[code] for r in rr])
        y = np.array([float(r["indep_ratio"]) for r in rr])
        fill = [EXACT if r["p_b"] == "1.0" else "white" for r in rr]
        bx.scatter(x, y, marker=mk, s=18, facecolors=fill, edgecolors=EXACT_DK, linewidths=0.8, zorder=3,
                   label=code)
    bx.set_yscale("log"); logy(bx, subs=(1,))
    bx.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"$10^{{{int(round(np.log10(v)))}}}$"))
    bx.set_xticks([2, 3, 4]); bx.set_xlim(1.5, 4.5)
    bx.set_xlabel("attempts $M$")
    bx.set_ylabel(r"exact loss / $\mathrm{FER}^M$ at $D=F$")
    panel(bx, "b", "error of the independence estimate")
    bx.legend(loc="upper left", fontsize=7, handletextpad=0.3, borderaxespad=0.2)
    bx.text(0.98, 0.04, "filled: $p_B=1$, open: $p_B=0.3$", transform=bx.transAxes, ha="right", fontsize=7,
            color=INK2)
    save(fig, "fig_arq")


if __name__ == "__main__":
    fig_arq()
    print("ok")
