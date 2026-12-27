# Distcert

Certified bounds on the minimum distance of CSS quantum codes, on one CPU core.

Given the check matrices `Hx` and `Hz` of a CSS code, Distcert bounds its distance d = min(d_X, d_Z) in one of
three modes:

| mode | function | command line | result |
|---|---|---|---|
| exact | `compute_distance` | `--mode exact` (default) | lower and upper bound; the distance when they meet |
| upper | `upper_bound` | `--mode upper` | upper bound only |
| lower | `lower_bound` | `--mode lower` | lower bound only |

Every bound comes with evidence that is checked independently of the search:

- an upper bound `d <= U` comes with an explicit nontrivial logical operator of weight `U`, verified by linear
  algebra;
- a lower bound `d >= L` comes with a certificate that the independent checker `distcert.verify` (which shares no
  code with the search) has accepted. The certificate language is specified in
  [docs/certificates.md](docs/certificates.md); certificates can be kept and re-checked later.

The searches are anytime: the bounds improve as they run, and a call returns the best bounds found within its
time limit.

## Installation

Python 3.10 or later. pip installs numpy, scipy, numba 0.67 and python-igraph 0.11; the kernels rely on the
integer typing rules of numba 0.67, which numba 0.68 changed.

```sh
pip install .
```

The first call of each mode compiles its numba kernels: about 10 to 15 minutes each for the exact and the lower mode,
less for the upper mode. numba caches the kernels on disk, so later processes start in seconds. To compile all three
modes in advance, in parallel processes:

```sh
python -m distcert warmup --parallel
```

From Python, `distcert.warmup()` compiles them one after another in the current process (`warmup("exact")` for
one mode).

## Python

```python
import numpy as np
from distcert import compute_distance, upper_bound, lower_bound

data = np.load("code.npz")                     # 0/1 matrices, Hx Hz^T = 0 (mod 2), at least one logical qubit
Hx, Hz = data["Hx"], data["Hz"]                # numpy arrays, nested lists or scipy.sparse matrices

# exact mode: both bounds
r = compute_distance(Hx, Hz, time_limit=100)
print(r.lower, r.upper, r.exact)               # certified lower <= d <= upper
print(r.logical)                               # (sector, qubits) of a lightest logical operator found
for seconds, lower, upper in r.timeline:       # when each bound improved
    print(seconds, lower, upper)

# upper mode: light logical operators only
u = upper_bound(Hx, Hz, time_limit=10)         # d <= u.upper
u = upper_bound(Hx, Hz, time_limit=10, sector="Z", target=24)   # d_Z; stop at a logical of weight <= 24

# lower mode: certified lower bounds only
l = lower_bound(Hx, Hz, time_limit=100)        # d >= l.lower
l = lower_bound(Hx, Hz, time_limit=100, upper=u.upper)   # aim at a known upper bound
```

All three functions take `seed` (default 0) and `log` (a function that receives diagnostic messages).
`upper_bound` and `lower_bound` take `sector="X"` or `"Z"` to bound d_X or d_Z instead of d (an X-sector logical is
an X-type operator x with Hz x = 0 that is not in the row space of Hx). With a verified X↔Z duality of the code
(d_X = d_Z), only sector X is searched; otherwise the two sectors share the time.

### Results

`compute_distance` and `lower_bound` return a `Result`:

| field | meaning |
|---|---|
| `lower` | certified lower bound on d (0 if nothing was proved, or with `verify=False`) |
| `upper` | weight of the lightest verified nontrivial logical operator found (`None` if none) |
| `exact` | `lower == upper` |
| `logical` | `(sector, qubits)` of that operator |
| `duality` | a verified qubit permutation exchanging the X and Z check spaces (then d_X = d_Z), or `None` |
| `timeline` | `(seconds, lower, upper)` each time a bound improved; seconds of search time |
| `certificates` | sector -> path of its certificate stream, if `certificate_dir` was given |
| `seconds`, `check_seconds` | search time and certificate-checking time |
| `notes` | anything rejected during verification (empty in a normal run) |

`upper_bound` returns an `UpperResult` with `upper`, `logical`, `duality`, `timeline` (`(seconds, upper)`) and
`seconds`.

### Keeping and re-checking certificates

```python
r = compute_distance(Hx, Hz, time_limit=100, certificate_dir="certs/")   # keeps certificate_X.bin, certificate_Z.bin

from distcert import verify_certificates
lower = verify_certificates(Hx, Hz, "certs/", duality=r.duality)        # the certified lower bound on d
```

Certificates are checked after the search; `check_seconds` reports how long that took. With `verify=False` the
check is skipped and no lower bound is reported.

## Command line

```sh
distcert code.npz --time 100                          # exact mode
distcert code.npz --mode upper --sector Z --time 10   # upper bound on d_Z
distcert code.npz --mode lower --upper 24 --time 100  # lower bound, aiming at 24
distcert --hx hx.mtx --hz hz.mtx --time 30 --certificates certs/ --json
```

`python -m distcert` works the same way, `distcert warmup` compiles the kernels in advance (see above) and
`distcert --version` prints the version. `code.npz` holds arrays `Hx` and `Hz`; `--hx/--hz` take MatrixMarket files
or text files with one row of 0/1 entries per line. Other options: `--target W` (upper mode: stop at a logical of
weight at most W), `--seed`, `--no-verify`, `--json` (print the result as JSON) and `--log` (diagnostic messages to
stderr). See `distcert --help`.

## Notes

- One CPU core. Each search runs single-threaded; the certificate check runs after it.
- The searches, including the numeric settings in their code (cost weights, limits and budgets), were tuned
  empirically for time limits up to 100 seconds. The settings affect only the running time, not the validity of
  the bounds. Longer limits work, but the schedules beyond 100 seconds are not specially tuned.
- Decisions depend on measured running times, so two runs on the same code can differ slightly. Every reported
  bound is verified either way.
- On some large codes of high distance, the upper bound of the exact mode stays above the distance after 100
  seconds while the upper mode finds lighter logical operators; running the upper mode as well helps there.
- Certificates can be large (gigabytes on hard codes after 100 seconds). They are written to a temporary directory,
  or to `certificate_dir`, rather than kept in memory.

## Example and tests

[examples/quickstart.py](examples/quickstart.py) builds a toric code and runs the three modes on it. The tests check
the three modes, the certificates (including that corrupted certificates are rejected) and the command line on small
codes with known distances:

```sh
pip install ".[test]"
python -m pytest tests
```

## Benchmark

[benchmark/](benchmark) holds the codes, instances and results of the benchmark in the Distcert paper (169 CSS
codes, 507 instances, the bound curves of Distcert and the tools it is compared with) and the scripts that draw its
figures.

## License

Apache License 2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE).
