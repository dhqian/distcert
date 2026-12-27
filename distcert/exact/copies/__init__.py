"""Searches for codes with very uneven qubit degrees: a few heavy qubits, or isomorphic copies of one local code.

prepare applies to codes with rows of mean weight at least 16 whose highest qubit degree exceeds the mean by more
than 30 %. If it is at least eight times the mean and the Tanner-graph automorphisms leave at most 16 qubit orbits,
small_orbits proves the levels of both sectors (one sector when an X-Z duality exists) with tree.Engine; for large
codes prepare also samples witnesses in connected qubit domains (Sampler). repeated applies to codes with an X-Z
duality whose Tanner graph, without its heavy qubits, splits into isomorphic copies: it samples witnesses in one copy
and, when the copies are small, proves sector X with replay.Replay.
"""

import numpy as np
from . import css
from ..binary import row_ints
from .search import sparse, grow_compact, growth_buffers, packed_columns, reduction_buffers, restricted
from .replay import decompose, Replay, relocate
from .tree import Engine


class Sampler:
    def __init__(self, checks, tags, rng, image=None, incidence=None):
        self.nrows, self.size = checks.shape
        if incidence is None:
            packed = np.packbits(checks, axis=1, bitorder="little")
            if packed.shape[1] % 8:
                packed = np.pad(packed, ((0, 0), (0, -packed.shape[1] % 8)))
            words = np.ascontiguousarray(packed).view(np.uint64)
            self.adj = sparse(words, self.size)
        else:
            self.adj = tuple(array.astype(np.int32) for array in incidence[:4])
        width = min(self.size, 640)
        self.growth = growth_buffers(self.size, self.nrows, len(self.adj[1]), width)
        self.reduction = reduction_buffers(self.nrows, width)
        self.columns = packed_columns(*self.adj[2:], self.nrows)
        self.order = np.arange(self.size, dtype=np.int32)
        self.tags = tags if image is None else tags[image]
        self.rng = rng
        self.image = image

    def sample(self, upper):
        order = self.rng.permutation(self.order)
        domain = grow_compact(*self.adj, order, self.growth, 2)
        support = restricted(self.columns, domain, self.tags, self.reduction, upper)
        return support if self.image is None else self.image[support]


def warmup(ctx):
    checks, stabs = ctx.toy_codes()["toric3"]
    size = checks.shape[1]
    pivots = css.echelon(row_ints(stabs), size)
    engine = Engine(checks, stabs, [], "X", pivots)
    list(engine.level(2, ctx.proof, ctx.submit))
    dummy = np.zeros(1, np.int32)
    relocate(np.frombuffer(b"\x10\0", np.uint8), dummy, dummy, np.empty(16, np.uint8))
    rng = np.random.default_rng(1)
    Sampler(checks, rng.bit_generator.random_raw(size), rng).sample(size)


def small_orbits(run):
    checks, stabs = run.source
    dual, syms = css.symmetries(checks, stabs)
    if not syms or len(css.orbits(range(run.size), syms)) > 16:
        return False
    ctx = run.ctx
    if dual is not None:
        ctx.duality(dual)
    engines = []
    for side in range(1 if dual is not None else 2):
        checks, stabs = run.source[side], run.source[1 - side]
        pivots = css.echelon(row_ints(stabs), run.size)
        engines.append(
            Engine(
                checks, stabs, syms, "XZ"[side], pivots, slope=0.30, rounds=32, adj=(run.adj[side], run.adj[1 - side])
            )
        )
    lower = [0] * len(engines)
    while ctx.time_left() > 0:
        side = lower.index(min(lower))
        if ctx.best_weight and lower[side] >= ctx.best_weight:
            break
        limit = min(lower[side] or 6, (ctx.best_weight or run.size + 1) - 1)
        if not limit:
            return False
        level = engines[side].level(limit, ctx.proof, ctx.submit_if_better)
        while ctx.time_left() > 0:
            try:
                next(level)
            except StopIteration as outcome:
                if outcome.value:
                    lower[side] = limit + 1
                break
    return True


def prepare(run):
    degrees = run.degrees[0]
    if degrees.min() < 3 or degrees.max() <= 1.3 * degrees.mean():
        return False
    if any(rows[:, 0].mean() < 16 for rows, cols in run.adj):
        return False
    if degrees.max() >= 8 * degrees.mean():
        if small_orbits(run):
            return True
    if run.edges > 30000:
        lookup = getattr(run.ctx, "incidence", None)
        sampler = Sampler(run.source[0], run.fac[1][3], run.rng, incidence=lookup(0) if lookup else None)
        for attempt in range(5):
            run.submit(0, sampler.sample(run.upper))
            if run.ctx.elapsed() >= 0.04:
                break
    return False


def repeated(run):
    if run.dual is None or run.expanded or not run.gens:
        return False
    if run.adj[0][0][:, 0].mean() < 16:
        return False
    parts = decompose(run.source[0], run.gens[:16], run.adj[0])
    if not parts:
        return False
    local, _, images, _ = parts
    sampler = Sampler(local, run.fac[1][3], run.rng, images[0][0])
    ctx = run.ctx
    ctx.component_sampler = sampler
    ctx.due = 0.0
    ctx.restart()
    proof = run.proofs[0]
    if (
        not proof.bound
        and proof.state is None
        and proof.step == 1
        and local.sum(0).max() <= 16
        and local.sum(1).max() <= 32
        and len(local) >= 64
        and len(images) >= 3
    ):
        checks, stabs = run.source
        pivots = css.echelon(row_ints(stabs), run.size)
        engine = Replay(checks, stabs, run.gens[:16], "X", pivots, parts, adj=run.adj)
        if engine.stop > 0:

            def submit(sector, support):
                run.submit(0, support)

            while ctx.time_left() > 0 and proof.bound < run.upper:
                limit = min(proof.bound or 8, run.upper - 1)
                if not 1 <= limit <= 62:
                    break
                level = engine.level(limit, ctx.proof, submit)
                try:
                    while ctx.time_left() > 0:
                        next(level)
                    return True
                except StopIteration as result:
                    if not result.value:
                        break
                    proof.bound = limit + 1
    run.lower(ctx.time_limit)
    return True
