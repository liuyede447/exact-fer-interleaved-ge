"""Table body for the retry-limited ARQ section, from ../results/harq_exact.csv (f = 100, M = 3, the
configurations whose single-shot optimum is D = F).  Writes ../manuscript/tab_arq_body.tex."""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "manuscript"
if not OUT.exists():
    OUT = HERE.parent / "tables"; OUT.mkdir(exist_ok=True)


def sci(x):
    m, e = f"{x:.1e}".split("e")
    return rf"${m}\times10^{{{int(e)}}}$"


rows = [r for r in csv.DictReader(open(HERE.parent / "results" / "harq_exact.csv"))
        if r["FB"] == "100" and r["M"] == "3" and int(r["D_star"]) == int(r["F"])]
lines, prev = [], None
for r in rows:
    code = r["code"] if r["code"] != prev else ""
    if code and prev is not None:
        lines.append(r"\addlinespace")
    prev = r["code"]
    pb = "1" if float(r["p_b"]) == 1.0 else r["p_b"]
    D_imm = int(r["D_imm"]) // int(r["F"])
    lines.append(" & ".join([
        f"{code}, $F={r['F']}$" if code else "", pb, r["L_B"], f"{100*float(r['fer_star']):.2f}", f"{float(r['rho']):.2f}",
        sci(float(r["resid_star_imm"])), sci(float(r["fer_star"]) ** 3), f"${D_imm}F$", sci(float(r["resid_imm"])),
        f"{int(r['T_deep']):,}".replace(",", r"\,"), sci(float(r["rule_at_T_deep"]))]) + r"\\")
lines.append(r"\bottomrule")  # inside the input file: a rule cannot follow \input in a tabular
(OUT / "tab_arq_body.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
