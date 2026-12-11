# Adaptive precision on a fixed interval

Each trajectory starts with both endpoints in the stack and appends through
order 80. The interval and maximum order are set before initialization.
The double-only and adaptive runs see identical nodes up to the first
double-only refusal. An independent random stream supplies the continuation
so the next trajectory retains its original seed sequence.

The experiment runs one repeated-endpoint trajectory, 200 uniform
trajectories, and 200 trajectories with appends in the bottom 5% of the
interval, for each of five half-widths. It pops every completed trajectory
back to the empty stack and checks the saved prefix values on the way.
Additional checks exercise rejection at the precision cap, replacement of
a popped suffix, and a large common shift of the input nodes.

The saved prefixes are checked starting at 240 and 360 decimal digits.
Reference precision increases until consecutive values agree to 70 digits. The
repeated-endpoint case uses the Hermite remainder of the exponential;
the random cases use high-precision Newton divided differences.

From the repository root on Apple Silicon with MPFR, GMP and Boost:

    clang++ -std=c++17 -O3 -I. -I/opt/homebrew/include \
        experiments/incremental_precision/fixed_range.cpp \
        -L/opt/homebrew/lib -lmpfr -lgmp -o /tmp/ddef-fixed-range
    /tmp/ddef-fixed-range /tmp/ddef-samples.txt > /tmp/ddef-fixed-range.csv
    python3 experiments/incremental_precision/check_reference.py \
        /tmp/ddef-samples.txt /tmp/ddef-reference-accuracy.csv
