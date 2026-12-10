"""Certified comparison of the likelihood-ordered list decoder (D = 1) with interleaved
bounded-distance (BD) decoding, from grand_pb_sweep.csv and grand_pb_sweep_63.csv.

For every (code, p_G, p_B, L_B) grand_bounds.csv gives an interval [ideal_lower, ideal_upper] that
contains the FER of the ideal list decoder over all patterns (see grand_bounds.py; the one-sided column
fer_list_lower of the sweep files is not used).  The list
decoder is certified better (+) if the upper end is below the BD value, certified worse (-) if the
lower end is above it, and undecided (o) otherwise.
Writes ../results/grand_verdicts.csv and the table body ../manuscript/tab_grand_body.tex."""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
MS = HERE.parent / "manuscript"
if not MS.exists():  # stand-alone code release: write to ../tables
    MS = HERE.parent / "tables"; MS.mkdir(exist_ok=True)
F_OF = {"BCH(31,21)": 6, "BCH(63,45)": 3}


def verdict(lo, hi, bd):
    return "+" if hi < bd else "-" if lo > bd else "o"


bounds = {(r["code"], float(r["p_g"]), float(r["p_b"]), int(r["L_B"])): r
          for r in csv.DictReader(open(RES / "grand_bounds.csv", encoding="utf-8"))}
out = []
for fn in ("grand_pb_sweep.csv", "grand_pb_sweep_63.csv"):
    for r in csv.DictReader(open(RES / fn, encoding="utf-8")):
        b = bounds[r["code"], float(r["p_g"]), float(r["p_b"]), int(float(r["L_B"]))]
        lo, hi, pool = float(b["ideal_lower"]), float(b["ideal_upper"]), float(r["fer_list_all"])
        bF, bb = float(r["fer_bd_dF"]), float(r["fer_bd_best"])
        out.append(dict(code=r["code"], F=r["F"], p_g=float(r["p_g"]), p_b=float(r["p_b"]), L_B=int(float(r["L_B"])),
                        list_pool=pool, list_lower=lo, list_upper=hi, list_K1e5=float(r["fer_list_K100000"]), bd_D1=float(r["fer_bd_d1"]),
                        bd_DF=bF, best_D=int(r["best_D"]), bd_best=bb, vs_DF=verdict(lo, hi, bF),
                        vs_best=verdict(lo, hi, bb), pool_vs_DF="+" if pool < bF else "-", pool_vs_best="+" if pool < bb else "-"))
with open(RES / "grand_verdicts.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)

SYM = {"+": "$+$", "-": "$-$", "o": r"$\circ$"}
Ls = sorted({r["L_B"] for r in out})
lines = []
for pb in sorted({r["p_b"] for r in out}):
    cells = [f"{pb:g}"]
    for code in F_OF:
        for L in Ls:
            r = next(x for x in out if x["code"] == code and x["p_g"] == 1e-3 and x["p_b"] == pb and x["L_B"] == L)
            cells.append(SYM[r["vs_DF"]] if r["best_D"] == F_OF[code] else SYM[r["vs_DF"]] + "\\," + SYM[r["vs_best"]])
    lines.append(" & ".join(cells) + r"\\")
lines.append(r"\bottomrule")
(MS / "tab_grand_body.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
for r in out:  # the pool decoder is itself realisable; list where its result and the certified one differ
    for k in ("vs_DF", "vs_best"):
        if r[k] == "o":
            print(f"{r['code']} pG={r['p_g']:g} pB={r['p_b']:g} L={r['L_B']} {k}: ideal undecided, pool decoder {r['pool_' + k]}")
