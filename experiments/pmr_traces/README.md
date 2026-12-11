# Recorded PMR-QMC operations

- `generator/` documents how the inputs were recorded.
- `replay.cpp` runs the batch evaluator and the incremental stack
  independently. It counts unanswered reads in each mode and counts
  batch reads evaluated in extended precision.
- `exact_eval.cpp` and `exact_check.py` provide independent checks on
  sampled reads using high-precision residue calculations. GBH is
  available there as a separate comparator.
- `make_table.py` writes the coverage table from the replay CSV.

The seven gzip-compressed inputs are in `traces/`.
