"""Write LaTeX table bodies for ../manuscript from the CSV results in ../results."""
import csv
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
MS = HERE.parent / "manuscript"
if not MS.exists():  # stand-alone code release: write to ../tables
    MS = HERE.parent / "tables"
MS.mkdir(exist_ok=True)

NAMES = {(7, 1): "Hamming(7,4)", (15, 1): "BCH(15,11)", (15, 2): "BCH(15,7)"}


def regime(r):
    pg, pb, pbar = float(r["p_g"]), float(r["p_b"]), float(r["p_bar"])
    if pb == 1.0:
        return "solid"
    if pg == 0.0:
        return r"$p_G=0$"
    if pbar > 0.1:
        return r"$\bar p=0.2$"
    if pg == 1e-3 and pb == 0.3:
        return "base"
    return r"$p_B=0.5$"


def rows_table():
    out = []
    for r in csv.DictReader(open(RES / "row_exhaustive_table.csv")):
        n, t = int(r["n"]), int(r["t"])
        out.append(
            f"{NAMES[(n, t)]} & {r['F']} & {r['D']} & {r['L_B']} & {regime(r)} & {float(r['D_over_tau']):.2f} & "
            f"{int(r['n_cfg'])} & {r['contig_rank']} & {100*float(r['fer_contig']):.3f} & "
            f"{100*float(r['fer_2nd']):.3f} & {100*float(r['fer_maxstride']):.3f}" + r" \\"
        )
    out.append(r"\bottomrule")
    (MS / "tab_rows_body.tex").write_text("\n".join(out) + "\n", encoding="utf-8")


def local_rows():
    """Rows from the CSV if the run finished, else parsed from the progress log."""
    p = RES / "row_local_search.csv"
    if p.exists():
        return list(csv.DictReader(open(p)))
    log = RES / "row_local_search.out"
    if not log.exists():
        return []
    pat = re.compile(r"n=(\d+) t=(\d+) F=(\d+) D=(\d+) L=(\d+): contig=(\S+) best_found=(\S+) "
                     r"contig_is_best=(\w+) max_stride=(\S+) evals=(\d+)")
    rows = []
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        m = pat.match(line)
        if m:
            n, t, F, D, L, fc, fb, ok, fm, ev = m.groups()
            rows.append(dict(n=n, t=t, F=F, D=D, L_B=L, fer_contig=fc, fer_best=fb, fer_maxstride=fm,
                             contig_best=int(ok == "True"), evals=ev))
    return rows


def local_table():
    rows = local_rows()
    if not rows:
        return
    out = []
    for r in rows:
        n, t = int(r["n"]), int(r["t"])
        out.append(
            f"{NAMES[(n, t)]} & {r['F']} & {r['D']} & {r['L_B']} & {100*float(r['fer_contig']):.3f} & "
            f"{100*float(r['fer_best']):.3f} & {100*float(r['fer_maxstride']):.3f} & {r['evals']}" + r" \\"
        )
    out.append(r"\bottomrule")
    # all rows are one code, so the code column is dropped
    nc = [l.split(" & ", 1)[1] if " & " in l else l for l in out]
    (MS / "tab_local_body.tex").write_text("\n".join(nc) + "\n", encoding="utf-8")
    worse = [float(r["fer_maxstride"]) / float(r["fer_contig"]) - 1 for r in rows]
    Fs = sorted({int(r["F"]) for r in rows})
    meta = [
        rf"\newcommand{{\localN}}{{{len(rows)}}}",
        rf"\newcommand{{\localAllContig}}{{{'yes' if all(int(r['contig_best']) for r in rows) else 'no'}}}",
        rf"\newcommand{{\localFs}}{{{', '.join(map(str, Fs))}}}",
        rf"\newcommand{{\localSpreadMin}}{{{100*min(worse):.1f}}}",
        rf"\newcommand{{\localSpreadMax}}{{{100*max(worse):.0f}}}",
    ]
    (MS / "tab_local_meta.tex").write_text("\n".join(meta) + "\n", encoding="utf-8")


if __name__ == "__main__":
    rows_table()
    local_table()
    print("ok")
