"""Write a LaTeX coverage table from a replay CSV."""
import csv
import sys
from pathlib import Path

src, dst = map(Path, sys.argv[1:])
names = {"heis": "Heisenberg", "tfim": "TFIM"}
with src.open() as handle:
    rows = list(csv.DictReader(handle))

lines = [
    "% Generated from the independent trace replay CSV.",
    r"\begin{tabular}{lrrrrr}",
    r"\toprule",
    r" & & & & \multicolumn{2}{c}{Unanswered reads} \\",
    r"\cmidrule(lr){5-6}",
    r"Model & $\beta$ & Reads & MPFR & Batch & Incremental \\",
    r"\midrule",
]
for row in rows:
    model, _ = row["trace"].removeprefix("trace_").removesuffix(".txt").split("_b")
    model = names[model[:4]] + " $" + model[4:].replace("x", r"\times") + "$"
    columns = ("beta", "queries", "batch_extended", "batch_refused", "stack_refused")
    lines.append(" & ".join([model] + [row[key] for key in columns]) + r" \\")
lines.extend((r"\bottomrule", r"\end{tabular}"))
dst.write_text("\n".join(lines) + "\n")
