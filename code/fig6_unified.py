"""Export the design figure (Fig. 6) of nanobanana_figures/ in the colours of the other figures.

The plotting function is taken unchanged from nanobanana_figures/src/build_data_figures.py; only
colour values, font sizes and three labels are substituted before it runs. Nothing is written to
nanobanana_figures/. Output: manuscript/figs/fig6_design.{pdf,png}.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "nanobanana_figures" / "src"
sys.dont_write_bytecode = True
sys.path.insert(0, str(SRC))
import palette  # noqa: E402

# colours of image2.6/figure_style.py: exact = blue, independence estimate = red
COLOURS = dict(EXACT="#2866A4", EXACT_DK="#1B4672", EXACT_MD="#7FA6CC", EXACT_LT="#D5E3F0", EXACT_BG="#ECF4FB",
               APPROX="#BC4F46", APPROX_DK="#8A322B", APPROX_MD="#D58B84", APPROX_LT="#F6DEDA",
               INK="#212326", INK2="#505258", GRID="#E7E7E5", SURFACE="#F3F6FA")
for k, v in COLOURS.items():
    setattr(palette, k, v)

text = (SRC / "build_data_figures.py").read_text(encoding="utf-8")
start, end = text.index("def make_fig6_design()"), text.index("# ====", text.index("def make_fig6_design()"))
body = text[start:end]
SUBS = [
    ("fontsize=6.4, color=tc", "fontsize=7.3, color=tc"),
    ("for lb, dm in conds], fontsize=6.8)", "for lb, dm in conds], fontsize=7.4)"),
    ("fontsize=6.5, color=APPROX_DK", "fontsize=7.3, color=APPROX_DK"),
    ("ax_b.set_yticklabels(labels, fontsize=6.8)", "ax_b.set_yticklabels(labels, fontsize=7.3)"),
    ("fontsize=6.4, color=INK)", "fontsize=7.3, color=INK)"),
    ("bbox_to_anchor=(0.56, 0.595), fontsize=6.9", "bbox_to_anchor=(0.56, 0.595), fontsize=7.4"),
    ('f"{v:g}× ({de_val:.1f}% $\\\\eta$)"', 'f"{v:g}× (−{-de_val:.1f}%)"'),
    ("Complete audit of all 24 latency-constrained designs (11 match, 3 near-tie, 10 misled)",
     "All 24 latency-constrained designs: true FER at the estimate's depth / exact optimum"),
    ("FER penalty & prediction bias (10 misled cases; all have $D_{\\\\mathrm{ex}}=F$)",
     "The ten misled designs, all with $D_{\\\\mathrm{ex}}=F$"),
    ("Delay blowup & goodput loss", "Delay ratio (goodput change)"),
]
for a, b in SUBS:
    assert body.count(a) == 1, (body.count(a), a)
    body = body.replace(a, b)

import matplotlib.pyplot as plt  # noqa: E402


def save_figure(fig, stem):
    out = ROOT / "manuscript" / "figs"
    fig.savefig(out / "fig6_design.pdf", facecolor="white")
    fig.savefig(out / "fig6_design.png", dpi=300, facecolor="white")
    plt.close(fig)


ns = {}
exec(compile(text[:text.index("# ====")], "header", "exec"), ns)
ns["save_figure"] = save_figure
exec(compile(body, "fig6", "exec"), ns)
ns["make_fig6_design"]()
print("wrote manuscript/figs/fig6_design.pdf")
