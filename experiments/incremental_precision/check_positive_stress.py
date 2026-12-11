"""Check scaled results, including large shifts and wide fixed intervals."""

import csv
import sys
from pathlib import Path

import mpmath as mp

from check_reference import converged_reference


def main(source, output):
    results = []
    with source.open() as samples, mp.workdps(140):
        for sample in samples:
            label, depth, mantissa, exponent, *serialized = sample.split()
            nodes = list(map(float, serialized))
            if min(nodes) == max(nodes):
                exact = mp.exp(mp.mpf(nodes[0])) / mp.factorial(len(nodes) - 1)
            else:
                exact = converged_reference(nodes, nodes.count(max(nodes)) == 1
                                            and nodes.count(min(nodes)) == len(nodes) - 1)
            returned = mp.mpf(float(mantissa)) * mp.power(2, int(exponent))
            relative = abs(returned / exact - 1)
            results.append([label, len(nodes) - 1, int(depth), relative])
    with output.open("w") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case", "order", "depth", "relative_error"])
        for label, order, depth, relative in results:
            writer.writerow([label, order, depth, mp.nstr(relative, 12)])
    worst = max(row[-1] for row in results)
    print(len(results), "stress cases; worst relative error", mp.nstr(worst, 12))
    if worst > mp.mpf("1e-10"):
        raise ValueError("A stress case exceeded the target.")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
