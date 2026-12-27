"""Proof search for both sectors of codes without an X-Z duality and with rows of unequal weights.

eligible accepts codes whose kernels contain odd-weight vectors, with rows of weight at most nine and qubits of
degree at most six. Without symmetries (regional mode) the header declares regions, sets of qubits that every
nontrivial logical operator meets, which the packings can use. With symmetries, which must fix at least four qubits
and have at least four larger orbits, a training run (Side.fit) selects sums of two checks as extra checks (cancel)
when rows have weight at most eight and no two checks share two qubits (mixed mode). paired proves the two sectors
level by level and decides how far to raise the target level from the growth of the certificates.
"""

import numpy as np
from .. import polish
from ..kit import handoff
from .geometry import sparse, header, orbit_order, parameters, varint, coordinates, build, allocate
from .geometry import contacts, partitions
from .engine import generate
from .cancel import assemble


def align(order, offsets, perms):
    root = order[0]
    action = {root: np.arange(len(order))}
    queue = [root]
    aligned = np.ones(len(order), dtype=bool)
    for source in queue:
        for perm in perms:
            target = perm[source]
            if target in action:
                aligned &= action[target] == perm[action[source]]
            else:
                action[target] = perm[action[source]]
                queue.append(target)
    for left, right in zip(offsets[:-1], offsets[1:]):
        if len(queue) != right - left:
            continue
        bundle = order[left:right]
        candidates = bundle[aligned[bundle]]
        if len(candidates) == 1:
            bundle[:] = [action[pos][candidates[0]] for pos in queue]


class Side:
    def __init__(self, sector, matrix, rng):
        self.sector = sector
        self.checks, self.qubits = sparse(matrix)
        self.size = matrix.shape[1]
        self.basis, self.tag, self.even, self.rank = coordinates(self.checks, rng.bit_generator.random_raw(self.size))
        self.bound = 0
        self.sent = False

    def setup(self, opposite, group, perms, params=None, mixed=False):
        self.opposite = opposite
        other = opposite.qubits
        checks = self.checks
        qubits = self.qubits
        if params is None:
            params = parameters(qubits, group)
        self.order, self.offsets = orbit_order(checks, qubits, other, group, params)
        if mixed and len(perms):
            align(self.order, self.offsets, perms)
        self.tables, self.free = build(checks, qubits, opposite.checks, other, self.order, params)
        self.set_regions(perms, int(params[10]))
        self.sym = b"\x13" + varint(len(perms)) + b"".join(varint(idx) for idx in range(len(perms)))
        blank = np.empty((0, 0, 0), np.int32)
        self.ext = blank, blank, np.empty((0, 0), np.uint8), 0

    def fit(self, limit, buf, perms):
        weights = np.zeros((self.size, 64, 64), np.int32)
        self.ext = self.ext[0], weights, self.ext[2], 1
        for _ in self.stream(limit, buf, private=True):
            pass
        links, priority, extra = assemble(self.checks, self.qubits, self.tables[2], weights)
        self.ext = links, np.empty((0, 0, 0), np.int32), priority, 2
        self.extra_count = len(extra)
        self.body = header(self.size, len(self.checks), self.order, perms, extra, [])
        self.sent = False

    def set_regions(self, perms, capacity):
        areas, groups = partitions(self, self.opposite, 20, capacity) if capacity else ([], [])
        self.regions = contacts(areas, groups, self.checks, self.qubits, self.order)
        self.extra_count = 0
        self.body = header(self.size, len(self.checks), self.order, perms, [], areas)
        self.sent = False

    def stream(self, limit, buf, instrument=False, private=False):
        if not private:
            if not self.sent:
                yield self.body
                self.sent = True
            yield b"\1" + varint(limit) + self.sym
        if limit == 0:
            self.result = 1
            if not private:
                yield b"\2"
                self.bound = max(self.bound, 1 + int(self.even))
            return
        state = allocate(self.tables, self.free, limit, self.order, self.offsets)
        self.state = state
        short = len(self.checks) + self.extra_count + self.regions[-1].shape[1] <= 1 << 14
        while True:
            length, result = generate(
                self.tables, state, self.opposite.basis, int(limit), buf, instrument, self.regions, self.ext, short
            )
            self.result = result
            if not private:
                yield buf[:length].tobytes()
            if result:
                break
        if result == 1 and not private:
            self.bound = max(self.bound, limit + 1 + int(self.even and not limit % 2))


def warmup(ctx):
    rng = np.random.default_rng(1)
    hx, hz = ctx.toy_codes()["toric3"]
    here = Side("X", hz, rng)
    away = Side("Z", hx, rng)
    group = np.arange(here.size, dtype=np.int32)
    params = parameters(here.qubits, group)
    params[10] = 2
    here.setup(away, group, [], params)
    buf = np.empty(65536, np.uint8)
    list(here.stream(3, buf))
    here.setup(away, group, [])
    here.fit(2, buf, [])
    list(here.stream(3, buf))


def eligible(run):
    if run.dual is not None or run.expanded or any(run.even):
        return False
    if not all(
        len(rows) ** 2 <= 2500000 and rows.shape[1] <= 10 and cols.shape[1] <= 7 and np.ptp(rows[:, 0])
        for rows, cols in run.adj
    ):
        return False
    if not run.gens:
        return all(item.singletons for item in run.proofs)
    orbit = run.proofs[0].problem[0][3]
    sizes = np.bincount(orbit)
    return (
        np.count_nonzero(sizes == 1) >= 4
        and np.count_nonzero(sizes > 1) >= 4
        and all(degree.min() == 2 for degree in run.degrees)
    )


def setup(run, regional, mixed):
    group = run.proofs[0].problem[0][3]
    perms = run.proofs[0].syms
    sides = [Side(name, matrix, run.rng) for name, matrix in zip("XZ", run.source)]
    for side, here in enumerate(sides):
        proof = run.proofs[side]
        if proof.state is not None:
            run.ctx.proof(here.sector, b"\3")
        here.bound = proof.bound
        params = parameters(here.qubits, group)
        # empirical adjustments of the default settings for the three modes
        if regional:
            params[[0, 4, 6, 8, 10, 12]] = [1.5, 0.55, 0.0, 1.2, 11, 2]
        elif mixed:
            params[[0, 2, 4, 5, 6, 7, 8, 11]] = [0.85, 0.23, 1.0, 0.1, 0.25, -0.2, 0.6, 0.25]
        else:
            params[[0, 2, 4, 5, 6, 7, 8, 11]] = [0.85, 0.23, 1.0, -0.15, 0.25, -0.2, 1.2, 0.25]
        here.setup(sides[1 - side], group, perms, params, mixed)
    return sides


def paired(run):
    ctx = run.ctx
    regional = not run.gens
    mixed = (
        not regional
        and all(rows.shape[1] <= 9 for rows, cols in run.adj)
        and all(proof.single_intersection for proof in run.proofs)
    )
    if mixed and handoff.small_orbits(run):
        return
    if not regional and not mixed and run.lower(min(ctx.time_limit, 2.8), 18):
        return
    sides = setup(run, regional, mixed)
    lower = min(here.bound for here in sides)
    recover = mixed and run.upper >= 18 and 9 <= lower < 15
    if mixed:
        for side, here in enumerate(sides):
            here.fit(13 if recover else min(13, max(1, lower - 1)), run.buf, run.proofs[0].syms)
            if here.result < 0:
                run.submit(side, here.state[9][1 : 1 - here.result].astype(np.int32))
    volume = 0
    growth = 2.5 if regional else 2.15
    reprice = regional
    sprint = False
    seconds = 0.0
    while ctx.time_left() > 0 and lower < min(run.upper, 62):
        now = ctx.elapsed()
        span = 1
        if not volume and regional and now < 0.4:
            span = min(5, max(1, 17 - lower))
        elif regional:
            if reprice and now > 1.0:
                for here in sides:
                    away = here.opposite
                    params = parameters(here.qubits, run.proofs[0].problem[0][3])
                    params[[4, 6, 8, 11, 12]] = [0.70, 0.0, 0.65, 0.15, 2]
                    here.tables, here.free = build(
                        here.checks, here.qubits, away.checks, away.qubits, here.order, params
                    )
                reprice = False
            if 2.15 < growth < 2.75 and 10.0 < now < 21.5 and 60.0e6 < volume < 103.0e6:
                span = 2
        elif mixed:
            if sprint:
                span = 2
            elif recover and not volume and now < 0.6 and lower < 15:
                span = 18 - lower
            elif not volume and now < 0.6 and lower >= 13:
                span = min(3, max(1, 18 - lower))
            elif run.upper - lower == 3 and 4.0 < now < 17.0 and 0 < volume < 100.0e6 and growth < 2.7:
                span = 3
                ratio = max(2.12, growth)
                cost = max(seconds, volume / 11.5e6)
                if now + cost * ratio < 26.0 and 1.6 + cost * (ratio + ratio**3) < ctx.time_left() - 5.0:
                    for here in sides:
                        here.fit(min(17, lower - 1), run.buf, run.proofs[0].syms)
                        here.tables[7][4] = 1
                    span = 1
                    sprint = True
            elif 1.3 < now < 26.0 and growth < 2.85 and volume < 127.0e6:
                span = 2
        elif 3.0 < now < 9.0 and growth < 2.85 and volume < 63.0e6:
            span = 2
        target = min(run.upper, lower + span, 62)
        previous = volume
        volume = 0
        for side, here in enumerate(sides):
            if here.bound >= target:
                continue
            for data in here.stream(target - 1, run.buf):
                ctx.proof(here.sector, data)
                volume += len(data)
                if ctx.time_left() <= 0:
                    return
            if here.result < 0:
                run.submit(side, here.state[9][1 : 1 - here.result].astype(np.int32))
                volume = 0
                break
            run.proofs[side].bound = here.bound
        seconds = ctx.elapsed() - now
        if previous and volume:
            growth = (volume / previous) ** (1.0 / (target - lower))
        lower = min(here.bound for here in sides)
        if regional and hasattr(run, "polished") and run.upper > lower + 2:
            polish.search(run, ctx.elapsed() + 0.018)
