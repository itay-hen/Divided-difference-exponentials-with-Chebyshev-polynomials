"""Summarize the matched v34 and v35 incremental timing runs."""

import csv
import sys
from collections import defaultdict
from pathlib import Path

old_path, new_path, old_accuracy, new_accuracy, stress_path, output = map(Path, sys.argv[1:])
shapes = {"uniform": "Uniform", "lower_5_percent": "Lower cluster",
          "endpoints": "Repeated endpoint"}


def read(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def medians(path, stack):
    groups = defaultdict(list)
    for row in read(path):
        assert row["method"] in (stack, "gbh")
        assert row["completed"] == row["trajectories"]
        assert int(row["reads"]) == 160 * int(row["trajectories"])
        assert not int(row["refused"]) and not int(row["invalid"])
        groups[int(row["half_width"]), row["workload"], row["method"]].append(row)
    assert len(groups) == 30 and all(len(group) == 3 for group in groups.values())
    return {key: sorted(group, key=lambda row: float(row["total_us"]))[1]
            for key, group in groups.items()}


def max_error(path, method):
    rows = [row for row in read(path) if row["method"] == method]
    assert sum(int(row["samples"]) for row in rows) == 1485
    assert all(int(row["missing_or_above_1e-10"]) == 0 for row in rows)
    return max(float(row["max_relative_error"]) for row in rows)


def millis(row, field="total_us"):
    return float(row[field]) / (1000 * int(row["trajectories"]))


def table(name, header, rows):
    (output / name).write_text("\n".join([
        "% Generated from the timing runs by make_positive_stack_tables.py.",
        *header, r"\midrule", *rows, r"\bottomrule", r"\end{tabular}", "",
    ]))


old, new = medians(old_path, "adaptive_stack"), medians(new_path, "positive_stack")
widths = sorted({k[0] for k in new})
groups = [(c, shape) for c in widths for shape in shapes]
rows = []
old_speed, gbh_speed = {}, {}
for c, shape in groups:
    a, p, g = [millis(r) for r in (old[c, shape, "adaptive_stack"],
                                   new[c, shape, "positive_stack"], new[c, shape, "gbh"])]
    old_speed[c, shape] = a / p
    gbh_speed[c, shape] = g / p
    rows.append(f"{c} & {shapes[shape]} & {a:.3g} & {p:.3g} & {g:.3g} & {g/p:.2f} " + r"\\")
table("table_positive_timings.tex", [
    r"\begin{tabular}{rlrrrr}", r"\toprule",
    r"$c$ & Appends & Chebyshev stack & Positive stack & GBH & GBH / positive \\",
], rows)

rows = []
ordinary_fraction = []
for c in widths:
    row = old[c, "lower_5_percent", "adaptive_stack"]
    total = millis(row)
    ordinary, promotion, depth = [millis(row, field) for field in
        ("ordinary_mpfr_push_us", "promotion_push_us", "depth_only_push_us")]
    other = total - ordinary - promotion - depth
    assert other >= 0
    ordinary_fraction.append(ordinary / total)
    rows.append(f"{c} & {ordinary:.3g} & {promotion:.3g} & {depth:.3g} & {other:.3g} & {total:.3g} " + r"\\")
table("table_chebyshev_profile.tex", [
    r"\begin{tabular}{rrrrrr}", r"\toprule",
    r"$c$ & Ordinary MPFR append & Precision increase & Depth only & Other & Total \\",
], rows)


def scientific(number):
    mantissa, exponent = f"{number:.1e}".split("e")
    return "$" + rf"{mantissa}\times10^{{{int(exponent)}}}" + "$"


def bounds(values):
    return f"{min(values):.1f}--{max(values):.1f}"


cluster = [(c, "lower_5_percent") for c in widths]
stress = read(stress_path)
assert len(stress) == 21
numbers = {
    "DDEFPositiveGBHCluster": bounds([gbh_speed[k] for k in cluster]),
    "DDEFPositiveGBHAll": bounds(list(gbh_speed.values())),
    "DDEFPositiveChebCluster": bounds([old_speed[k] for k in cluster]),
    "DDEFOrdinaryMPFRShare": f"{100*min(ordinary_fraction):.0f}--{100*max(ordinary_fraction):.0f}",
    "DDEFPositiveWins": str(sum(v > 1 for v in gbh_speed.values())),
    "DDEFPositiveError": scientific(max_error(new_accuracy, "positive_stack")),
    "DDEFChebError": scientific(max_error(old_accuracy, "adaptive_stack")),
    "DDEFPositiveGBHError": scientific(max_error(new_accuracy, "gbh")),
    "DDEFPositiveStressError": scientific(max(float(row["relative_error"]) for row in stress)),
}
(output / "positive_numbers.tex").write_text(
    "% Generated from timing and accuracy files.\n"
    + "".join(rf"\newcommand{{\{key}}}{{{value}}}" + "\n" for key, value in numbers.items()))
print(numbers)
