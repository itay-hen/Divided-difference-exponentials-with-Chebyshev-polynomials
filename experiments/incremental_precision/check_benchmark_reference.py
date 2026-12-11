"""Check each of the three evaluators against the same independent reference."""

import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import mpmath as mp

from check_reference import converged_reference


def main(source, output):
    refs = {}
    counts = defaultdict(int)
    bad = defaultdict(int)
    worst = defaultdict(lambda: mp.mpf(0))
    with source.open() as samples, mp.workdps(140):
        for sample in samples:
            c, shape, trial, method, am, ae, pm, pe, *nodes = sample.split()
            nodes = tuple(map(float, nodes))
            key = (int(c), shape, int(trial), nodes)
            if key not in refs:
                refs[key] = converged_reference(nodes, shape == "endpoints")
            exact = refs[key]
            for phase, mantissa, exponent in (("append", am, ae), ("pop", pm, pe)):
                # There is no pop that produces the topmost prefix.
                if phase == "pop" and len(nodes) == 81:
                    continue
                group = (int(c), shape, method, phase)
                counts[group] += 1
                value = float(mantissa)
                if not math.isfinite(value):
                    bad[group] += 1
                    continue
                relative = abs(mp.mpf(value) * mp.power(2, int(exponent)) / exact - 1)
                worst[group] = max(worst[group], relative)
                bad[group] += relative > mp.mpf("1e-10")
    with output.open("w") as handle:
        writer = csv.writer(handle)
        writer.writerow(["half_width", "workload", "method", "phase", "samples",
                         "missing_or_above_1e-10", "max_relative_error"])
        for group in sorted(counts):
            writer.writerow([*group, counts[group], bad[group], mp.nstr(worst[group], 12)])
    for method in sorted({group[2] for group in counts}):
        groups = [group for group in counts if group[2] == method]
        print(method, "checks", sum(counts[g] for g in groups), "failures", sum(bad[g] for g in groups),
              "worst relative error", mp.nstr(max(worst[g] for g in groups), 10))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
