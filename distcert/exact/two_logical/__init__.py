"""Proof search for codes of at most 256 qubits with two logical qubits, Tanner-graph automorphisms and no X-Z duality.

Each check matrix must have constant row weight and admit extra checks (geometry.blocks) after which every qubit has
the same degree. For each sector, build_pair collects two pools of light representatives of distinct logical classes
of the other sector; they become the class rows and class terms of a layout-5 header. take_over proves the levels of
both sectors with engine.Engine when the upper bound exceeds the lower bounds by 3 to 6.
"""

import numpy as np
from .search import balance, harvest, library, signatures, Sampler, diffuse, kernel, nullspace
from .engine import Engine
from .geometry import adjacent, blocks, matches, overlap, symmetry, vint, words


def warmup(ctx):
    rng = np.random.default_rng(0)
    left, right = ctx.toy_codes()["toric3"]
    overlap(adjacent(left.T), len(left))
    matches(words(left), np.arange(3, dtype=np.int32), 2)
    mat, stab = blocks(left), blocks(right)
    main = Sampler(left, mat[0], rng)
    side = Sampler(right, stab[0], rng)
    order = diffuse(main.graph, 0, np.ones(main.size), 3, main.visits)
    harvest(nullspace(main.rows, order), side.labels, side.stab, 16)
    signatures(left, right)
    balance(np.arange(1), np.arange(2), np.arange(1), 1, 5)
    balance(np.arange(2), np.arange(3), np.arange(4)[::2], 2, 5)
    solver = Engine(mat, stab, len(left), [], side.kernel)
    solver.install(left, [np.tile(left[:1], (64, 1))] * 2)
    solver.prepare(4)
    solver.emit()


def build_pair(ctx, raw):
    size = raw[0].shape[1]
    if size > 256 or any(not len(mat) or mat.sum(0).min() == 0 for mat in raw):
        return None
    bases = [kernel(adjacent(mat), size) for mat in raw]
    if sum(map(len, bases)) - size != 2:
        return None
    full = [blocks(mat) for mat in raw]
    if any(
        len(rows) <= len(mat) or np.ptp(rows.sum(0)) or rows.sum(0).max() > 12 for (rows, src), mat in zip(full, raw)
    ):
        return None
    gens, dual = symmetry(full[0][0], full[1][0])
    if not gens or dual is not None:
        return None
    engines = []
    rng = np.random.default_rng(ctx.seed)
    for side in range(2):
        mat, stab = full[side], full[1 - side]
        pools = library(raw[1 - side], raw[side], mat, stab, gens, rng, 3000, 5)
        if len(pools) < 2 or min(map(len, pools[:2])) < 1024:
            return None
        tags = []
        for pool in pools:
            if np.any(signatures(pool, raw[1 - side])):
                return None
            exact = signatures(pool, bases[side])
            if not exact[0].any() or np.any(exact != exact[0]):
                return None
            tags.append(exact[0].tobytes())
            best = pool[np.argmin(pool.sum(1))]
            ctx.submit_if_better("ZX"[side], np.flatnonzero(best).tolist())
        if tags[0] == tags[1]:
            return None
        solver = Engine(mat, stab, len(raw[side]), gens, bases[1 - side])
        # empirical settings for the take-over
        solver.params[:] = 3, 4, 4, 0, 0, 2, 3, 0, -1, 1, 9
        solver.install(mat[0], pools[:2])
        engines.append(solver)
    return engines


def take_over(ctx, raw, bounds):
    best = ctx.best_weight
    if best is None or not 3 <= best - min(bounds) <= 6 or ctx.time_left() < 40.0:
        return False
    engines = build_pair(ctx, raw)
    if engines is None:
        return False
    lower = list(bounds)
    for side, solver in enumerate(engines):
        ctx.proof("XZ"[side], solver.head)
    while min(lower) < ctx.best_weight and ctx.time_left() > 0:
        side = int(np.argmin(lower))
        solver = engines[side]
        sector = "XZ"[side]
        gap = ctx.best_weight - lower[side]
        level = lower[side] + int(gap == 3)
        solver.prepare(level)
        ctx.proof(sector, vint(1, level) + solver.split)
        while ctx.time_left() > 0:
            chunk, support = solver.emit()
            if support is not None and len(support):
                ctx.submit_if_better(sector, support.tolist())
            ctx.proof(sector, chunk)
            if support is not None:
                if not len(support):
                    lower[side] = level + 1
                break
    return True
