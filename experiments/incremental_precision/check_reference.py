"""Compare stack results with independent high-precision references."""

import csv
import sys
from collections import defaultdict
from pathlib import Path

import mpmath as mp


def reference(nodes, endpoints, digits):
    with mp.workdps(digits):
        x = sorted(mp.mpf(node) for node in nodes)
        q = len(x) - 1
        if endpoints:
            # Hermite remainder with q copies of the lower endpoint.
            lo, hi = x[0], x[-1]
            w = hi - lo
            polynomial = mp.fsum(w**j / mp.factorial(j) for j in range(q))
            return (mp.exp(hi) - mp.exp(lo) * polynomial) / w**q

        # Independent Newton recurrence, with enough digits to resolve the
        # subtractions even when the appended nodes cluster at one endpoint.
        exponential = [mp.exp(z) for z in x]
        values = exponential
        factorial = 1
        for gap in range(1, len(x)):
            factorial *= gap
            values = [
                (values[i + 1] - values[i]) / (x[i + gap] - x[i])
                if x[i + gap] != x[i] else exponential[i] / factorial
                for i in range(len(values) - 1)
            ]
        return values[0]


def converged_reference(nodes, endpoints):
    a = reference(nodes, endpoints, 240)
    for digits in (360, 540, 810, 1215):
        b = reference(nodes, endpoints, digits)
        if b > 0 and abs(a / b - 1) < mp.mpf("1e-70"):
            return b
        a = b
    raise ValueError(f"Reference has not converged at order {len(nodes) - 1}")


def main(source, output):
    groups = defaultdict(list)
    with source.open() as samples, mp.workdps(140):
        for sample in samples:
            c, repeated, bits, mantissa, exponent, indicator, *nodes = sample.split()
            # Parse the serialization back to the exact input doubles.
            exact = converged_reference([float(x) for x in nodes], repeated == "1")
            value = mp.mpf(float(mantissa)) * mp.power(2, int(exponent))
            groups[float(c), int(bits)].append(abs(value / exact - 1))

        with output.open("w") as handle:
            writer = csv.writer(handle)
            writer.writerow(["half_width", "precision_bits", "samples", "max_relative_error"])
            for (c, bits), errors in sorted(groups.items()):
                writer.writerow([c, bits, len(errors), mp.nstr(max(errors), 12)])
        worst = max(max(errors) for errors in groups.values())
        count = sum(len(errors) for errors in groups.values())
        print(f"{count} reference checks, worst relative error {mp.nstr(worst, 10)}")
        if worst > mp.mpf("1e-10"):
            raise SystemExit("At least one result exceeds the stack's target.")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
