# Placement-Aware Candidate Enumeration

A geometry-aware scheduling solver for the OGC 2026 shipyard block scheduling challenge.

## Overview

PACE, or Placement-Aware Candidate Enumeration, solves a combined assignment, packing, scheduling, and crane-feasibility problem. For each ship block, the algorithm chooses:

- bay assignment
- orientation
- integer `(x, y)` position
- `ENTRY` and `EXIT` operations

The solver minimizes the official weighted objective:

$$
w_1 Z_1 + w_2 Z_2 + w_3 Z_3
$$

where \(Z_1\) is total tardiness, \(Z_2\) is normalized workload imbalance, and \(Z_3\) is bay preference penalty.

## Algorithm

The default submission path is:

```text
myalgorithm.py -> pace_algorithm.py
```

PACE uses a portfolio of construction heuristics, including:

- release-time then due-date ordering
- earliest-due-date ordering
- least-slack ordering
- preference-regret ordering

Each trial performs placement-aware candidate enumeration over bays, orientations, positions, and earliest feasible time slots. Candidate solutions are checked with the official geometry and crane feasibility utilities, and the best feasible solution by official objective is returned.

## Variants

Experimental variants are included for analysis:

- `myalgorithm_z2.py` / `pace_algorithm_z2.py`: prioritizes workload imbalance \(Z_2\)
- `myalgorithm_z3.py` / `pace_algorithm_z3.py`: prioritizes bay preference penalty \(Z_3\)

These variants are useful for research but may sacrifice the official weighted objective. Use `myalgorithm.py` for leaderboard-style runs and submission packaging.

## Latest Local Benchmark

Using `timelimit=20` on the 20 provided training instances:

| Metric | Value |
|---|---:|
| Feasible instances | 20 / 20 |
| Total objective | 38,085,562 |
| Total \(Z_1\) | 1,316 |
| Total \(Z_2\) | 50,639 |
| Total \(Z_3\) | 37,806 |

## Submission Package

The generated challenge submission archive is:

```text
submission/ogc2026_pace_submission.zip
```

It contains `myalgorithm.py` at the archive root, plus the support files needed by the default objective-first PACE solver.

## Built With

- Python
- Shapely via the provided challenge utilities
- OGC 2026 starter-kit feasibility checker
- Custom heuristic search and portfolio selection

