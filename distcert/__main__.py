"""Command line.

    python -m distcert CODE.npz [--mode exact|upper|lower] [--sector X|Z] [--time 100] [--json]
    python -m distcert warmup [--mode all|exact|upper|lower] [--parallel]

CODE.npz holds arrays Hx and Hz; alternatively give --hx FILE --hz FILE, each a MatrixMarket file (.mtx) or a text
file with one row of 0/1 entries per line. `warmup` compiles the numba kernels in advance.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from . import __version__
from .api import MODES, compute_distance, lower_bound, upper_bound, warmup


def _load_matrix(path):
    path = Path(path)
    if path.suffix == ".mtx":
        from scipy.io import mmread

        return (np.asarray(mmread(str(path)).todense()) % 2).astype(np.uint8)
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            tokens = line.replace(",", " ").split()
            rows.append([int(c) for c in (tokens if len(tokens) > 1 else line)])
    return np.array(rows, dtype=np.uint8)


def _warmup(argv):
    ap = argparse.ArgumentParser(
        prog="python -m distcert warmup",
        description="Compile the numba kernels of Distcert in advance (cached on disk).",
    )
    ap.add_argument("--mode", choices=["all", *MODES], default="all")
    ap.add_argument("--parallel", action="store_true", help="compile the modes in parallel processes")
    a = ap.parse_args(argv)
    modes = list(MODES) if a.mode == "all" else [a.mode]
    started = time.perf_counter()
    if a.parallel and len(modes) > 1:
        procs = {m: subprocess.Popen([sys.executable, "-m", "distcert", "warmup", "--mode", m]) for m in modes}
        failed = [m for m, p in procs.items() if p.wait() != 0]
        if failed:
            sys.exit(f"warmup failed for {', '.join(failed)}")
    else:
        for m in modes:
            t0 = time.perf_counter()
            warmup(m)
            print(f"{m}: ready ({time.perf_counter() - t0:.1f} s)", flush=True)
    if len(modes) > 1:
        print(f"all modes ready ({time.perf_counter() - started:.1f} s)")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] == "warmup":
        return _warmup(argv[1:])
    ap = argparse.ArgumentParser(
        prog="python -m distcert", description="Certified bounds on the minimum distance of a CSS code."
    )
    ap.add_argument("--version", action="version", version=f"distcert {__version__}")
    ap.add_argument(
        "code", nargs="?", help=".npz file with arrays Hx and Hz (see also: python -m distcert warmup --help)"
    )
    ap.add_argument("--hx", help="X check matrix (.mtx or 0/1 text)")
    ap.add_argument("--hz", help="Z check matrix (.mtx or 0/1 text)")
    ap.add_argument(
        "--mode",
        choices=["exact", "upper", "lower"],
        default="exact",
        help="exact: both bounds (default); upper: logical operators only; lower: certified lower bounds only",
    )
    ap.add_argument("--sector", choices=["X", "Z"], default=None, help="bound d_X or d_Z instead of d")
    ap.add_argument("--target", type=int, default=None, help="upper mode: stop at a logical of this weight")
    ap.add_argument("--upper", type=int, default=None, help="lower mode: a known upper bound to aim at")
    ap.add_argument("--time", type=float, default=100.0, help="search time in seconds (default 100)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--certificates", help="keep the certificate streams in this directory")
    ap.add_argument("--no-verify", action="store_true", help="skip checking the certificates (no lower bound)")
    ap.add_argument("--json", action="store_true", help="print the result as JSON")
    ap.add_argument("--log", action="store_true", help="print the search's diagnostic messages to stderr")
    a = ap.parse_args(argv)
    if a.code:
        with np.load(a.code) as d:
            Hx, Hz = d["Hx"], d["Hz"]
    elif a.hx and a.hz:
        Hx, Hz = _load_matrix(a.hx), _load_matrix(a.hz)
    else:
        ap.error("give CODE.npz or both --hx and --hz")
    log = (lambda *m: print(*m, file=sys.stderr)) if a.log else None
    if a.mode == "upper":
        u = upper_bound(Hx, Hz, time_limit=a.time, sector=a.sector, target=a.target, seed=a.seed, log=log)
        if a.json:
            print(
                json.dumps(
                    dict(
                        upper=u.upper,
                        logical=u.logical,
                        duality=u.duality is not None,
                        timeline=u.timeline,
                        seconds=u.seconds,
                    )
                )
            )
        else:
            what = f"d_{a.sector}" if a.sector else "d"
            print(f"{what} <= {u.upper}  (search {u.seconds:.1f} s)")
            if u.logical:
                print(f"logical: sector {u.logical[0]}, weight {len(u.logical[1])}, qubits {u.logical[1]}")
            for t, w in u.timeline:
                print(f"  {t:9.3f} s   upper {w}")
        return
    if a.mode == "lower":
        r = lower_bound(
            Hx,
            Hz,
            time_limit=a.time,
            sector=a.sector,
            upper=a.upper,
            seed=a.seed,
            verify=not a.no_verify,
            certificate_dir=a.certificates,
            log=log,
        )
    else:
        r = compute_distance(
            Hx, Hz, time_limit=a.time, seed=a.seed, verify=not a.no_verify, certificate_dir=a.certificates, log=log
        )
    if a.json:
        out = dict(
            lower=r.lower,
            upper=r.upper,
            exact=r.exact,
            logical=r.logical,
            duality=r.duality is not None,
            timeline=r.timeline,
            verified=r.verified,
            seconds=r.seconds,
            check_seconds=r.check_seconds,
            certificates={s: str(p) for s, p in r.certificates.items()} if r.certificates else None,
            notes=r.notes,
        )
        print(json.dumps(out))
        return
    n = Hx.shape[1]
    status = "exact" if r.exact else "bounds"
    what = f"d_{a.sector}" if a.sector else "d"
    print(
        f"n = {n}: {r.lower} <= {what} <= {r.upper}  ({status}; search {r.seconds:.1f} s, check {r.check_seconds:.1f} s)"
    )
    if r.duality is not None:
        print("verified X<->Z duality: d_X = d_Z")
    if r.logical:
        print(f"lightest logical: sector {r.logical[0]}, weight {len(r.logical[1])}, qubits {r.logical[1]}")
    for t, lo, up in r.timeline:
        print(f"  {t:9.3f} s   lower {lo:4d}   upper {up if up is not None else '-'}")
    for note in r.notes:
        print("note:", note)


if __name__ == "__main__":
    main()
