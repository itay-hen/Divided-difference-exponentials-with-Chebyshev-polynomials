"""LaTeX table from replay CSV (PMR-QMC traces); times relative to GBH.
Usage: python3 -I make_table.py <replay.csv> <table_pmr.tex>"""
import csv, sys
src, dst = sys.argv[1], sys.argv[2]
rows = list(csv.DictReader(open(src)))
name = {"heis": "Heisenberg", "tfim": "TFIM"}
def label(t):
    m, b = t.replace("trace_", "").replace(".txt", "").split("_b")
    model = name[m[:4]]; size = m[4:].replace("x", r"\times")
    return f"{model} ${size}$", b
L = [f"% Generated from {src.split('/')[-1]} (experiments/pmr_traces/make_table.py)",
     r"\begin{tabular}{lr rrr rr rr}", r"\toprule",
     r" & & & & & \multicolumn{2}{c}{time / GBH time} & \multicolumn{2}{c}{fallback [\%]} \\",
     r"\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
     r"model & $\beta$ & $\langle q\rangle$ & $\langle c\rangle$ & ops/read & batch & stack & batch & stack \\",
     r"\midrule"]
for r in rows:
    m, b = label(r["trace"]); nq = float(r["queries"])
    rel = lambda k: float(r[k]) / float(r["t_gbh_ms"])
    L.append(f"{m} & {b} & {float(r['mean_q']):.0f} & {float(r['mean_c']):.0f} & "
             f"{float(r['ops'])/nq:.1f} & {rel('t_batch_ms'):.3f} & "
             f"{rel('t_stack_ms'):.2f} & {100*float(r['batch_fallback']):.2g} & "
             f"{100*float(r['stack_fallback']):.2g} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
open(dst, "w").write("\n".join(L) + "\n")
