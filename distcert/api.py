"""Certified bounds on the minimum distance of a CSS code, on one CPU core.

    from distcert import compute_distance
    result = compute_distance(Hx, Hz, time_limit=100)
    print(result.lower, result.upper, result.exact)

The search writes, for each sector, a certificate stream that proves its lower bounds level by level, and reports
nontrivial logical operators that give upper bounds.  After the search, every logical operator is verified and the
certificates are checked by an independent checker (`distcert.verify`), so the bounds returned do not depend on
trusting the search code.
"""

from __future__ import annotations

import bisect
import io
import shutil
import tempfile
import threading
import time
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SECTORS = ("X", "Z")
CHUNK = 16 << 20
MODES = ("exact", "upper", "lower")
_warmed = set()  # modes whose kernels this process has compiled or loaded


@dataclass
class Result:
    """Bounds lower <= d <= upper on d = min(d_X, d_Z).

    lower: certified by checked certificates (0 when nothing was proved or verify=False).
    upper: weight of the lightest verified nontrivial logical operator (None if none was found).
    logical: (sector, qubit indices) of that operator; an X-sector logical is an X-type operator (Hz x = 0).
    duality: a verified qubit permutation exchanging the X and Z check spaces (then d_X = d_Z and only sector X
        is searched), or None.
    timeline: (seconds, lower, upper) each time a bound improved; seconds are search time since the start.
    certificates: sector -> path of its certificate stream (None unless certificate_dir was given).
    """

    lower: int
    upper: int | None
    logical: tuple | None
    duality: list | None
    timeline: list
    certificates: dict | None
    verified: bool
    seconds: float
    check_seconds: float
    notes: list = field(default_factory=list)

    @property
    def exact(self) -> bool:
        return self.upper is not None and self.lower == self.upper


def toy_codes():
    """Small codes the search compiles its kernels on: the Steane code and the 3 x 3 toric code."""
    H = np.array([[1, 0, 1, 0, 1, 0, 1], [0, 1, 1, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1, 1]], dtype=np.uint8)
    L = 3
    n = 2 * L * L
    Hx = np.zeros((L * L, n), dtype=np.uint8)
    Hz = np.zeros((L * L, n), dtype=np.uint8)
    for x in range(L):
        for y in range(L):
            r = x * L + y
            for q in (
                x % L * L + y % L,
                x % L * L + (y - 1) % L,
                L * L + x % L * L + y % L,
                L * L + (x - 1) % L * L + y % L,
            ):
                Hx[r, q] ^= 1
            for q in (
                x % L * L + y % L,
                (x + 1) % L * L + y % L,
                L * L + x % L * L + y % L,
                L * L + x % L * L + (y + 1) % L,
            ):
                Hz[r, q] ^= 1
    return {"steane": (H.copy(), H.copy()), "toric3": (Hx, Hz)}


class _OutOfTime(BaseException):
    """Ends a search that writes certificate data after its time limit (a BaseException, so that no handler in the
    search code catches it)."""


class _Context:
    """What the search sees: the clock, a log, and sinks for logical operators and certificate bytes."""

    def __init__(self, n, time_limit, seed, workdir=None, log=None):
        self.n, self.time_limit, self.seed = n, float(time_limit), int(seed)
        self.cores, self.memory_bytes = 1, 4 << 30
        self._log = log
        self.t0 = time.perf_counter()
        self.deadline = self.t0 + self.time_limit
        self.enforce = False  # if set, proof() ends the search once the time limit has passed
        self.logicals = []  # (seconds, sector, sorted support)
        self.best_weight = None  # lightest weight submitted so far, over both sectors
        self._lock = threading.Lock()
        self.dual = None
        self.files = None
        if workdir is not None:
            self.paths = {s: Path(workdir) / f"certificate_{s}.bin" for s in SECTORS}
            self.files = {s: open(p, "wb") for s, p in self.paths.items()}
            self.written = dict.fromkeys(SECTORS, 0)
            self.index = {s: ([], []) for s in SECTORS}  # stream offsets after each write, and their times

    def start(self):
        self.t0 = time.perf_counter()
        self.deadline = self.t0 + self.time_limit

    def time_left(self):
        return self.deadline - time.perf_counter()

    def elapsed(self):
        return time.perf_counter() - self.t0

    def log(self, *args):
        if self._log is not None:
            self._log(*args)

    def toy_codes(self):
        return toy_codes()

    def progress(self, **info):
        pass

    def proof(self, sector, data):
        if not self.files or not data:
            return
        data = bytes(data)
        self.files[sector].write(data)
        self.written[sector] += len(data)
        offsets, times = self.index[sector]
        offsets.append(self.written[sector])
        times.append(self.elapsed())
        # The search polls the clock between steps, but a few of its parts finish a whole level before they poll.
        # The certificate data written so far stays valid: the level in progress is just left incomplete.
        if self.enforce and time.perf_counter() > self.deadline:
            raise _OutOfTime

    def submit(self, sector, support):
        """A nontrivial logical of sector "X" or "Z" (verified after the search)."""
        if self.files is None:
            return False
        if sector not in SECTORS:
            raise ValueError("sector must be 'X' or 'Z'")
        sup = sorted({int(q) for q in support})
        with self._lock:
            if self.best_weight is None or len(sup) < self.best_weight:
                self.best_weight = len(sup)
            self.logicals.append((self.elapsed(), sector, sup))
        return True

    def submit_if_better(self, sector, support):
        w = len({int(q) for q in support})
        if self.best_weight is not None and w >= self.best_weight:
            return False
        return self.submit(sector, support)

    def duality(self, img):
        if self.files is not None and self.dual is None:
            self.dual = [int(q) for q in img]

    def close(self):
        if self.files is not None:
            for f in self.files.values():
                f.close()

    def time_at(self, sector, offset):
        """When the byte at stream offset `offset` (exclusive end) had been written."""
        offsets, times = self.index[sector]
        i = bisect.bisect_left(offsets, offset)
        return times[min(i, len(times) - 1)] if times else 0.0


def _as_matrix(H, name):
    if hasattr(H, "toarray"):  # scipy.sparse matrices and arrays
        H = H.toarray()
    H = np.asarray(H)
    if H.ndim != 2:
        raise ValueError(f"{name} must be a 2-d 0/1 matrix")
    if not np.isin(H, (0, 1)).all():
        raise ValueError(f"{name} must contain only 0 and 1")
    return np.ascontiguousarray(H.astype(np.uint8))


def _check_code(Hx, Hz):
    from .verify import gf2

    if Hx.shape[1] != Hz.shape[1]:
        raise ValueError("Hx and Hz must have the same number of columns (qubits)")
    # Hx Hz^T over F_2 from the supports of the rows of Hx; column q of Hz is packed into bits over the rows of Hz
    columns = np.packbits(Hz.T, axis=1)
    for row in Hx:
        support = np.flatnonzero(row)
        if support.size and np.bitwise_xor.reduce(columns[support], axis=0).any():
            raise ValueError("not a CSS code: Hx Hz^T != 0 (mod 2)")
    n = Hx.shape[1]
    k = n - gf2.Basis(gf2.pack_rows(Hx)).rank - gf2.Basis(gf2.pack_rows(Hz)).rank
    if k < 1:
        raise ValueError("the code encodes no logical qubit (k = 0)")
    return n, k


class _Lines(io.TextIOBase):
    """Stands in for stdout/stderr during the search: a few diagnostics are printed there; they go to `log`."""

    def __init__(self, log):
        self.log, self.buf = log, ""

    def writable(self):
        return True

    def write(self, s):
        self.buf += s
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            if self.log is not None and line:
                self.log(line)
        return len(s)


@contextmanager
def _quiet(log):
    out = _Lines(log)
    with redirect_stdout(out), redirect_stderr(out):
        yield


def _cache_by_default(dec):
    """numba.jit / numba.njit with cache=True unless the caller chose otherwise or the function cannot be cached."""
    import inspect

    def wrapped(*args, **kwargs):
        if "cache" in kwargs:
            return dec(*args, **kwargs)
        try:
            out = dec(*args, cache=True, **kwargs)
        except Exception:  # e.g. a function without a source file
            return dec(*args, **kwargs)
        if args and inspect.isfunction(args[0]):
            return out

        def decorate(func):
            try:
                return out(func)
            except Exception:
                return dec(*args, **kwargs)(func)

        return decorate

    wrapped.__wrapped__ = dec
    return wrapped


def _exact_program():
    """The exact-distance search (exact/). Its numba kernels are cached on disk by default while it is imported."""
    import importlib
    import sys
    from . import _programs

    name = f"{__package__}.exact.{_programs.EXACT_ENTRY}"
    if name in sys.modules:
        return sys.modules[name]
    import numba

    saved = numba.jit, numba.njit
    numba.jit, numba.njit = _cache_by_default(numba.jit), _cache_by_default(numba.njit)
    try:
        return importlib.import_module(name)
    finally:
        numba.jit, numba.njit = saved


def _warm_exact(log=None):
    if "exact" not in _warmed:
        program = _exact_program()
        with _quiet(log):
            program.warmup(_Context(0, 0.0, 0, log=log))
        _warmed.add("exact")
        Hx, Hz = toy_codes()["toric3"]
        compute_distance(Hx, Hz, time_limit=1.0, log=log)  # compiles the checker and the runtime path


def warmup(modes="all", log=None):
    """Compile the numba kernels of the given modes and of the checker on toy codes.

    modes: "all" (default), one of "exact", "upper", "lower", or a list of them. The first compilation takes
    minutes (about 10 to 15 for the exact and the lower mode, less for the upper mode); numba caches the kernels
    on disk, so later processes start in seconds. Each mode is also compiled on first use, so calling this is
    optional; `python -m distcert warmup --parallel` compiles the three modes in parallel processes."""
    modes = MODES if modes == "all" else (modes,) if isinstance(modes, str) else tuple(modes)
    for mode in modes:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; expected one of {MODES} or 'all'")
    Hx, Hz = toy_codes()["toric3"]
    for mode in modes:
        if mode == "exact":
            _warm_exact(log)
        elif mode not in _warmed:
            _program(mode, log)
            # the whole-code and the one-sector paths, including the duality check and the certificate checker
            if mode == "upper":
                upper_bound(Hx, Hz, time_limit=1.0, log=log)
                upper_bound(Hx, Hz, time_limit=1.0, sector="X", log=log)
            else:
                lower_bound(Hx, Hz, time_limit=1.0, log=log)
                lower_bound(Hx, Hz, time_limit=1.0, sector="X", log=log)
            _warmed.add(mode)


def compute_distance(Hx, Hz, time_limit=100.0, seed=0, verify=True, certificate_dir=None, log=None) -> Result:
    """Search for the distance of the CSS code with check matrices Hx, Hz for `time_limit` seconds on one core.

    The search stops early once the bounds meet.  With verify=True (default) the certificates are checked
    afterwards by the independent checker; that takes extra time, typically less than the search.  Certificates
    are kept in `certificate_dir` if given (one file per sector), otherwise in a temporary directory that is
    removed.  `log`, if given, is called with the search's diagnostic messages.
    """
    Hx, Hz = _as_matrix(Hx, "Hx"), _as_matrix(Hz, "Hz")
    n, _ = _check_code(Hx, Hz)
    _warm_exact(log)
    program = _exact_program()
    keep = certificate_dir is not None
    workdir = Path(certificate_dir) if keep else Path(tempfile.mkdtemp(prefix="distcert-"))
    workdir.mkdir(parents=True, exist_ok=True)
    try:
        ctx = _Context(n, time_limit, seed, workdir, log)
        ctx.start()
        ctx.enforce = True
        try:
            with _quiet(log):
                program.solve(Hx, Hz, ctx)
        except _OutOfTime:
            pass
        finally:
            seconds = ctx.elapsed()
            ctx.close()
        return _evaluate(Hx, Hz, ctx, seconds, verify, keep)
    finally:
        if not keep:
            shutil.rmtree(workdir, ignore_errors=True)


def _evaluate(Hx, Hz, ctx, seconds, verify, keep, sectors=SECTORS):
    from .verify.verifier import SectorVerifier, duality_reason
    from .verify.cert.fast_checker import FastChecker

    started = time.perf_counter()
    notes = []
    verifiers = {s: SectorVerifier(Hx, Hz, s) for s in SECTORS}
    uppers = []  # (seconds, weight, sector, support)
    best = None
    for t, sector, support in ctx.logicals:
        if best is not None and len(support) >= best:
            continue
        vr = verifiers[sector].verify(support)
        if vr.valid:
            best = vr.weight
            uppers.append((t, vr.weight, sector, support))
        else:
            notes.append(f"invalid logical operator at {t:.3f} s in sector {sector}: {vr.reason}")
    dual = False
    if ctx.dual is not None:
        reason = duality_reason(ctx.dual, verifiers["X"], verifiers["Z"])
        dual = reason == "ok"
        if not dual:
            notes.append(f"declared duality rejected: {reason}")
    lowers = {s: [] for s in SECTORS}  # (seconds, bound) per sector
    rejected = False
    if verify:
        for s in SECTORS:
            if ctx.written[s] == 0:
                continue
            checker = FastChecker(Hx, Hz, s)
            with open(ctx.paths[s], "rb") as f:
                while chunk := f.read(CHUNK):
                    checker.feed(chunk)
            rep = checker.finish()
            if rep.status != "ok":
                rejected = True
                notes.append(f"certificate of sector {s} rejected at byte {rep.offset}: {rep.reason}")
            for lv in rep.levels:
                if lv.outcome == "proved":
                    lowers[s].append((ctx.time_at(s, lv.end_offset), rep.bound_of(lv.W)))
                if lv.witness is not None:  # a failed level's counterexample is a checked logical
                    w = len(lv.witness)
                    uppers.append((ctx.time_at(s, lv.found_offset), w, s, sorted(lv.witness)))
        if rejected:
            notes.append("all lower bounds are void because a certificate was rejected")
            lowers = {s: [] for s in SECTORS}

    def lower_at(t):
        vals = [max([b for tt, b in lowers[s] if tt <= t], default=0) for s in sectors]
        return max(vals) if dual else min(vals)  # a verified duality makes either sector's bound valid

    def upper_at(t):
        return min([w for tt, w, _, _ in uppers if tt <= t], default=None)

    events = sorted({t for t, _ in lowers["X"] + lowers["Z"]} | {t for t, *_ in uppers})
    timeline, last = [], None
    for t in events:
        point = (lower_at(t), upper_at(t))
        if point != last:
            timeline.append((round(t, 4), *point))
            last = point
    lower, upper = lower_at(float("inf")), upper_at(float("inf"))
    logical = None
    if uppers:
        _, _, s, support = min(uppers, key=lambda u: (u[1], u[0]))
        logical = (s, list(support))
    return Result(
        lower=lower if verify else 0,
        upper=upper,
        logical=logical,
        duality=ctx.dual if dual else None,
        timeline=timeline,
        certificates=dict(ctx.paths) if keep else None,
        verified=verify,
        seconds=round(seconds, 3),
        check_seconds=round(time.perf_counter() - started, 3),
        notes=notes,
    )


def verify_certificates(Hx, Hz, certificate_dir, duality=None) -> int:
    """Re-check saved certificate streams independently of the search; returns the certified lower bound on d.

    `duality` is the permutation reported in Result.duality, if any (then sector X alone bounds d)."""
    from .verify.verifier import SectorVerifier, duality_reason
    from .verify.cert.fast_checker import FastChecker

    Hx, Hz = _as_matrix(Hx, "Hx"), _as_matrix(Hz, "Hz")
    bounds = {}
    for s in SECTORS:
        path = Path(certificate_dir) / f"certificate_{s}.bin"
        checker = FastChecker(Hx, Hz, s)
        if path.exists():
            with open(path, "rb") as f:
                while chunk := f.read(CHUNK):
                    checker.feed(chunk)
        rep = checker.finish()
        if rep.status != "ok":
            return 0
        bounds[s] = max([0] + [rep.bound_of(lv.W) for lv in rep.levels if lv.outcome == "proved"])
    if duality is not None:
        v = {s: SectorVerifier(Hx, Hz, s) for s in SECTORS}
        if duality_reason(list(duality), v["X"], v["Z"]) == "ok":
            return max(bounds.values())
    return min(bounds.values())


# ------------------------------------------------------------------ upper bounds only / certified lower bounds only


@dataclass
class UpperResult:
    """Upper bound on d (or on d_X / d_Z when one sector was asked for), with the logical operator that gives it.

    timeline: (seconds, upper) each time a lighter logical was found and verified."""

    upper: int | None
    logical: tuple | None
    duality: list | None
    timeline: list
    seconds: float


class _SectorRun:
    """The context a one-sector program sees: its own clock and budget; output goes to the shared run context."""

    def __init__(self, run, sector, seconds, upper_bound=None, target=None):
        self._run, self.sector, self.target = run, sector, target
        self.n, self.seed, self.cores, self.memory_bytes = run.n, run.seed, 1, 4 << 30
        self.time_limit = float(seconds)
        self.upper_bound = upper_bound
        self.t0 = time.perf_counter()
        self.deadline = self.t0 + self.time_limit
        self.best_weight = None

    def time_left(self):
        return self.deadline - time.perf_counter()

    def elapsed(self):
        return time.perf_counter() - self.t0

    def log(self, *args):
        self._run.log(*args)

    def toy_codes(self):
        return toy_codes()

    def progress(self, **info):
        pass

    def proof(self, data):
        self._run.proof(self.sector, data)

    def submit(self, support):
        w = len({int(q) for q in support})
        if self.best_weight is None or w < self.best_weight:
            self.best_weight = w
        self._run.submit(self.sector, support)
        if self.target is not None and w <= self.target:
            self.deadline = time.perf_counter()  # reached the requested weight: the program stops at its next poll
        return True

    def submit_if_better(self, support):
        if self.best_weight is not None and len({int(q) for q in support}) >= self.best_weight:
            return False
        return self.submit(support)


_warm = set()


def _program(kind, log=None):
    """The one-sector program for 'upper' (upper_search) or 'lower' (prover), compiled once per process."""
    import importlib
    from . import _programs

    entry = _programs.UPPER_ENTRY if kind == "upper" else _programs.LOWER_ENTRY
    program = importlib.import_module(f".{'upper_search' if kind == 'upper' else 'prover'}.{entry}", __package__)
    if kind not in _warm:
        if hasattr(program, "warmup"):
            warm = _SectorRun(_Context(0, 0.0, 0, log=log), None, 0.0, upper_bound=1)
            warm.proof = lambda data: None
            warm.submit = lambda support: False
            with _quiet(log):
                program.warmup(warm)
        _warm.add(kind)
    return program


def _sectors(Hx, Hz, sector):
    """Sectors to search and a verified X<->Z duality (then sector X alone gives d)."""
    if sector in ("X", "Z"):
        return [sector], None
    if sector is not None:
        raise ValueError("sector must be 'X', 'Z' or None (the whole code)")
    from . import xz_duality
    from .verify.verifier import SectorVerifier, duality_reason

    img = xz_duality.find(Hx, Hz) if Hx.shape[0] == Hz.shape[0] else None
    if img is not None:
        v = {s: SectorVerifier(Hx, Hz, s) for s in SECTORS}
        if duality_reason([int(q) for q in img], v["X"], v["Z"]) == "ok":
            return ["X"], [int(q) for q in img]
    return ["X", "Z"], None


def upper_bound(Hx, Hz, time_limit=10.0, sector=None, target=None, seed=0, log=None) -> UpperResult:
    """Search for light nontrivial logical operators for `time_limit` seconds on one core (no lower bound).

    sector 'X' or 'Z' bounds d_X or d_Z; None bounds d = min(d_X, d_Z): with a verified X<->Z duality only sector X
    is searched, otherwise the two sectors get half the time each. The search stops early once a logical of weight
    <= `target` is found."""
    Hx, Hz = _as_matrix(Hx, "Hx"), _as_matrix(Hz, "Hz")
    n, _ = _check_code(Hx, Hz)
    program = _program("upper", log)
    from .verify.verifier import SectorVerifier

    run = _Context(n, time_limit, seed, None, log)
    run.files = {}  # no certificates; submit() records logicals
    run.start()
    sectors, dual = _sectors(Hx, Hz, sector)
    for i, s in enumerate(sectors):
        left = run.time_left()
        if left <= 0:
            break
        share = left if i == len(sectors) - 1 else left / (len(sectors) - i)
        piece = _SectorRun(run, s, share, target=target)
        with _quiet(log):
            program.solve(Hx, Hz, s, piece)
        if target is not None and piece.best_weight is not None and piece.best_weight <= target:
            break
    seconds = run.elapsed()
    verifiers = {s: SectorVerifier(Hx, Hz, s) for s in SECTORS}
    timeline, best, logical = [], None, None
    for t, s, support in run.logicals:
        if best is not None and len(support) >= best:
            continue
        vr = verifiers[s].verify(support)
        if vr.valid:
            best, logical = vr.weight, (s, list(support))
            timeline.append((round(t, 4), best))
    return UpperResult(upper=best, logical=logical, duality=dual, timeline=timeline, seconds=round(seconds, 3))


def lower_bound(
    Hx, Hz, time_limit=100.0, sector=None, upper=None, seed=0, verify=True, certificate_dir=None, log=None
) -> Result:
    """Prove lower bounds for `time_limit` seconds on one core, level by level, with certificates.

    sector 'X' or 'Z' bounds d_X or d_Z; None bounds d (with a verified X<->Z duality only sector X is proved,
    otherwise the sectors get half the time each). `upper`, if given, is a known upper bound u: the prover then
    aims at d >= u and stops there. Without it the prover goes up level by level; a level that fails yields a
    logical operator of that weight, so the result can still be exact. Certificates are checked as in
    compute_distance (Result.lower is the checked bound)."""
    Hx, Hz = _as_matrix(Hx, "Hx"), _as_matrix(Hz, "Hz")
    n, _ = _check_code(Hx, Hz)
    program = _program("lower", log)
    keep = certificate_dir is not None
    workdir = Path(certificate_dir) if keep else Path(tempfile.mkdtemp(prefix="distcert-"))
    workdir.mkdir(parents=True, exist_ok=True)
    try:
        run = _Context(n, time_limit, seed, workdir, log)
        run.start()
        run.enforce = True
        sectors, dual = _sectors(Hx, Hz, sector)
        u = int(upper) if upper is not None else n + 1
        try:
            for i, s in enumerate(sectors):
                left = run.time_left()
                if left <= 0:
                    break
                share = left if i == len(sectors) - 1 else left / (len(sectors) - i)
                with _quiet(log):
                    program.solve(Hx, Hz, s, _SectorRun(run, s, share, upper_bound=u))
        except _OutOfTime:
            pass
        finally:
            seconds = run.elapsed()
            run.close()
        run.dual = dual
        return _evaluate(Hx, Hz, run, seconds, verify, keep, sectors=sectors if dual is None else SECTORS)
    finally:
        if not keep:
            shutil.rmtree(workdir, ignore_errors=True)
