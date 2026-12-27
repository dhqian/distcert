# Benchmark

The codes, instances and results of the benchmark in the Distcert paper: 169 CSS codes, each run as three instances
for 100 seconds on one CPU core by Distcert and by the tools it is compared with.

```
codes.csv                    the 169 codes
instances/<code>__i<r>.npz   the 507 instances (r = 0, 1, 2)
data/                        the bound curves of all runs
scripts/make_figures.py      draws the figures of the results section (figures/fig2.pdf ... fig6.pdf)
scripts/make_numbers.py      prints the numbers quoted in the results section
```

The scripts need numpy and matplotlib and are run from this directory, e.g. `python scripts/make_figures.py`.

## Codes

`codes.csv` has one row per code: `group`, `code`, `family`, `n`, `k`, `d_ref`, `source`. The groups A–E sort the
codes by the smallest weight of a nontrivial logical operator known before the benchmark: A (d ≤ 16), B (17–20),
C (21–24), D (25–32) and E (d ≥ 33). `d_ref`, the reference distance, is the smallest weight of a nontrivial logical
operator known to us, including those found in the benchmark runs; it is an upper bound on d and equals d whenever
some tool proved the distance.

## Instances

Each instance is a random permutation of the qubits and of the rows of both check matrices of a code. The file holds
the 0/1 matrices `Hx` and `Hz` (uint8):

```python
import numpy as np
from distcert import compute_distance

data = np.load("instances/AMC_522_6_20__i0.npz")
r = compute_distance(data["Hx"], data["Hz"], time_limit=100)
print(r.lower, r.upper)
```

## Results

`data/upper.json.gz`, `data/lower.json.gz` and `data/exact.json.gz` hold the runs of the upper-bound, lower-bound
and exact comparisons. In each file, `instances` maps every instance (`<code>__i<r>`) to `[group, d_ref]`, and the
runs map tool → instance → curve:

| file | part | runs |
|---|---|---|
| `upper.json.gz` | `short` | 100 s, all instances: upper bounds `[[seconds, U], ...]` |
| `lower.json.gz` | `short` | 100 s, all instances: lower bounds `[[seconds, L], ...]` |
| `lower.json.gz` | `long` | 1000 s, instance 0 of the 57 codes of groups D and E |
| `exact.json.gz` | `short`, `long` | as above, both bounds: `{"L": [[seconds, L], ...], "U": [[seconds, U], ...]}` |
| `exact.json.gz` | `separate` | 100 s, all instances: Distcert's upper and lower modes run separately (`upper_bound`, `lower_bound` instead of tools) |

A curve lists the times at which a bound on d improved, in seconds of one core. Runs on one sector at a time are
combined into a bound on d as if the two sectors shared the core in alternation. `data/duality_detection.json` gives
per instance the time that Distcert's upper and lower modes spend on detecting an exchange of the two sectors before
their search; the scripts add it to the curves of these modes. The tool names are `distcert`, `distqldpc-cc`,
`distqldpc-maxsat`, `qedist`, `tropidist`, `m4ri-cc` and `m4ri-rw` (dist-m4ri), `qdistevol`, `qdistrnd`, `bposd`
(BP-OSD search), `sqetch` and `stern`.

## Sources

The codes come from the following collections (column `source`); their check matrices are included here, after
relabeling, so that the benchmark can be reproduced, and remain subject to the terms of their sources.

| source | collection | license |
|---|---|---|
| QEDist | [QEDist catalogue](https://github.com/yeon-lee/QEDist) | see the repository |
| tropidist | [tropidist benchmark](https://github.com/Fanerst/tropidist) | MIT |
| Webster et al. | [codes of Webster, Jacob and Higgott](https://github.com/m-webster/codeDistancePYPI) | MIT |
| DistQLDPC | [codes bundled with DistQLDPC](https://github.com/guluchen/DistQLDPC) | GPL-3.0 |
| qldpc-challenge | [qldpc-challenge collection](https://github.com/unitaryfoundation/qldpc-challenge) | Apache-2.0 |
| this work | two-block group algebra codes of our own construction | Apache-2.0 |
