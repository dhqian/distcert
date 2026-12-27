"""Entry point of the exact search.

solve(Hx, Hz, ctx) first tries the provers for a few special classes of codes: codes with wide checks and high qubit
degree (blocks, wide_cover), codes whose qubits split into sheets (sheets), and codes of odd length with even-weight
checks, in particular those with identical X and Z checks and one logical qubit (kit.triangle, nested, kit.wide_rows).
Otherwise it runs the general search of general. In both cases the upper-bound witness search of witness_clock
gets short time slices when certificate data is written.
"""

import gc
import numpy as np
from . import general
from . import wide_cover
from . import xz_duality
from . import copies
from . import blocks
from . import nested
from . import sheets
from .witness_clock import Combined, restartable
from .kit import classproof, triangle, wide_rows, fiber_algebra, handoff
from .kit.fiber_algebra import row_words
from .kit.layout import row_masks
from .kit.encoding import header, initial_two
from .incidence import scan, adjacency


class OneSide:
    def __init__(self, session, sector="X"):
        self.session, self.sector = session, sector
        self.submitted = False

    def __getattr__(self, key):
        return getattr(self.session, key)

    @property
    def upper_bound(self):
        return self.session.best_weight or self.n + 1

    def submit(self, support):
        return self.session.submit(self.sector, support)

    def proof(self, payload):
        self.session.proof(self.sector, payload)
        self.submitted = True


def prefix(session, side, matrix, inc):
    n = matrix.shape[1]
    pt, rows = inc[2:4]
    if np.any(np.diff(pt) == 0):
        return
    columns = {tuple(rows[a:b]) for a, b in zip(pt, pt[1:])}
    if len(columns) == n:
        session.proof(side, header(n, len(matrix), np.arange(n)) + initial_two(rows[pt[:-1]]).tobytes())


def warmup(ctx):
    thresholds = gc.get_threshold()
    try:
        gc.set_threshold(50000, 10, 10)
        _warm_kernels(ctx)
    finally:
        gc.set_threshold(*thresholds)
    gc.collect()
    general.mask_storage.reserve()


def _warm_kernels(ctx):
    general.warmup(ctx)
    copies.warmup(ctx)
    restartable.warmup(ctx)
    wide_cover.warmup()
    classproof.warmup(ctx)
    triangle.warmup()
    wide_rows.warm()
    fiber_algebra.warm()
    xz_duality.find(*ctx.toy_codes()["toric3"])
    blocks.warmup()
    nested.warmup()
    sheets.warmup()
    check = ctx.toy_codes()["toric3"][1]
    scan(np.asfortranarray(check))
    data = scan(np.ascontiguousarray(check))
    adjacency(data)
    row_words(*data[:2], check.shape[1])
    header(3, 2, np.arange(3))
    initial_two(np.array([0, 0, 1], np.int64))
    handoff.warmup(OneSide(ctx))


def special(hx, hz, session):
    n = hx.shape[1]
    gap = n - len(hx) - len(hz)
    if gap > 1:
        if n > 24 * 64:
            return False
        check, stab = session.incidence(0), session.incidence(1)
        width = max(check[4].max(initial=0), stab[4].max(initial=0))
        if width <= 32:
            return False
        if max(np.diff(check[2]).max(initial=0), np.diff(stab[2]).max(initial=0)) < 64:
            return False
        if blocks.prove(hx, hz, session):
            return True
        session.opening("X", 0.012)
        prefix(session, "X", hz, check)
        prefix(session, "Z", hx, stab)
        image = xz_duality.find(hx, hz)
        if image is not None:
            session.duality(image)
        else:
            session.opening("Z", 0.012)
        for side in "X" if image is not None else "XZ":
            if session.time_left() > 0.01:
                wide_cover.try_cover(hx, hz, OneSide(session, side))
        return True
    if hx.shape != hz.shape or not len(hx):
        return False
    check = session.incidence(0)
    degree = np.diff(check[2])
    size = check[4].max(initial=0)
    if gap < 0 and size <= 12 and degree.max() <= 8 and degree.min() >= 2:
        stab = session.incidence(1)
        if stab[4].max(initial=0) <= 12 and sheets.prove(check, stab, session):
            return True
    if size <= 32 and not (degree.min() == 1 and degree.max() == 3 and size <= 6):
        return False
    if not n % 2 or np.any(check[4] % 2):
        return False
    if size <= 6 and gap == 1:
        if triangle.try_strip(hz, check, session.incidence(1), OneSide(session)):
            return True
    if sorted(row_masks(hx)) != sorted(row_masks(hz)):
        return False
    if 2 * fiber_algebra.rank_owned(row_words(*check[:2], n), n) + 1 != n:
        return False
    session.duality(list(range(n)))
    ctx = OneSide(session)
    if size > 32:
        if nested.prove(hz, check, ctx):
            return True
        session.opening("X", 0.024)
        wide_rows.try_dp(hz, hx, ctx)
        return ctx.submitted
    stab = session.incidence(1)
    if not np.any(stab[4] % 2):
        return triangle.prove(hz, check, stab, ctx)
    return False


def solve(Hx, Hz, ctx):
    enabled = gc.isenabled()
    gc.disable()
    try:
        session = Combined(Hx, Hz, ctx)
        if not special(Hx, Hz, session):
            general.run_solver(Hx, Hz, session)
        session.finish()
    finally:
        if enabled:
            gc.enable()
