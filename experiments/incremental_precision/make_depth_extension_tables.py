"""Summarize the matched v33 and v34 fixed-range timing runs."""

import csv
import sys
from collections import defaultdict
from pathlib import Path

old_timing, new_timing, old_accuracy, new_accuracy, output = map(Path, sys.argv[1:])
stack, gbh = "adaptive_stack", "gbh"
shapes = {"uniform": "Uniform", "lower_5_percent": "Lower cluster",
          "endpoints": "Repeated endpoint"}


def read(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def medians(path):
    groups = defaultdict(list)
    for row in read(path):
        assert row["method"] in (stack, gbh)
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


def milliseconds(row, field):
    return float(row[field]) / (1000 * int(row["trajectories"]))


def display(value):
    if not value:
        return "--"
    if value >= 1000:
        return f"{float(f'{value:.3g}'):,.0f}"
    return f"{value:.3g}"


def table(name, header, body):
    (output / name).write_text("\n".join([
        "% Generated from the timing runs by make_depth_extension_tables.py.",
        *header, r"\midrule", *body, r"\bottomrule", r"\end{tabular}", "",
    ]))


old, new = medians(old_timing), medians(new_timing)
assert old.keys() == new.keys()
widths = sorted({key[0] for key in new})
groups = [(c, shape) for c in widths for shape in shapes]
rows = []
time_gain, depth_gain, gbh_gap = {}, {}, {}
for c, shape in groups:
    previous, optimized, reference = old[c, shape, stack], new[c, shape, stack], new[c, shape, gbh]
    o, n, g = [milliseconds(row, "total_us") for row in (previous, optimized, reference)]
    od, nd = [milliseconds(row, "depth_only_push_us") for row in (previous, optimized)]
    time_gain[c, shape] = o / n
    if nd:
        depth_gain[c, shape] = od / nd
    gbh_gap[c, shape] = n / g
    numbers = [display(v) for v in (o, n, g, od, nd)]
    rows.append(" & ".join([str(c), shapes[shape], *numbers]) + r" \\")
table("table_depth_timing.tex", [
    r"\begin{tabular}{rlrrrrr}", r"\toprule",
    r"& & \multicolumn{3}{c}{Total} & \multicolumn{2}{c}{Depth-only appends} \\",
    r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}",
    r"$c$ & Appends & Rebuild stack & Extension stack & GBH & Rebuild & Extension \\",
], rows)

phases = []
for med, method, label in ((old, stack, "Rebuild stack"), (new, stack, "Extension stack"), (new, gbh, "GBH")):
    selected = [med[c, shape, method] for c, shape in groups]
    n = sum(int(row["trajectories"]) for row in selected)
    totals = {key: sum(float(row[key]) for row in selected) for key in (
        "allocation_us", "setup_us", "append_us", "pop_us", "teardown_us",
        "promotion_push_us", "depth_only_push_us")}
    setup = sum(totals[key] for key in ("allocation_us", "setup_us", "teardown_us")) / n
    entries = [setup, totals["append_us"] / (n * 79), totals["pop_us"] / (n * 81),
               totals["promotion_push_us"] / n, totals["depth_only_push_us"] / n]
    phases.append(" & ".join([label, *[display(v) for v in entries]]) + r" \\")
table("table_depth_phases.tex", [
    r"\begin{tabular}{lrrrrr}", r"\toprule",
    r"Evaluator & Setup and teardown & Append & Pop & Precision increase & Depth only \\",
], phases)


def bounds(numbers):
    return f"{min(numbers):.2g}--{max(numbers):.2g}"


def scientific(number):
    mantissa, exponent = f"{number:.1e}".split("e")
    return "$" + rf"{mantissa}\times10^{{{int(exponent)}}}" + "$"


cluster = [(c, "lower_5_percent") for c in widths]
def relative_gbh(rows):
    return [milliseconds(rows[c, shape, stack], "total_us")
            / milliseconds(rows[c, shape, gbh], "total_us") for c, shape in cluster]

old_cluster = relative_gbh(old)
new_cluster = relative_gbh(new)
uniform_wins = [str(c) for c in widths if gbh_gap[c, "uniform"] < 1]
assert all(v > 1 for v in new_cluster)
assert all(depth_gain[key] > 1 for key in cluster)
numbers = {
    "DDEFDepthGain": bounds([depth_gain[key] for key in cluster]),
    "DDEFDepthTotalGain": bounds([time_gain[key] for key in cluster]),
    "DDEFDepthGapOld": bounds(old_cluster),
    "DDEFDepthGapNew": bounds(new_cluster),
    "DDEFDepthUniformWins": ", ".join(uniform_wins),
    "DDEFDepthErrorNew": scientific(max_error(new_accuracy, stack)),
    "DDEFDepthErrorOld": scientific(max_error(old_accuracy, stack)),
    "DDEFDepthErrorGBH": scientific(max_error(new_accuracy, gbh)),
}
(output / "depth_numbers.tex").write_text(
    "% Generated from the recorded timing and accuracy files.\n"
    + "".join(rf"\newcommand{{\{key}}}{{{value}}}" + "\n" for key, value in numbers.items()))
print(numbers)
