"""Witness searches with information sets ordered by diffusion on the Tanner graph.

diffuse spreads weight from seed qubits through the checks; heat, anchored, clustered and patch_search order the
qubits by the resulting field (or its reverse), take the information set of that order and submit the lightest
nontrivial logical among the basis vectors and sums of two of them. improve adds stabilizers that cover more than half
of their qubits to a support while that lowers its weight. project and explore search the code folded by a partition of
the qubits, whose words lift to unions of parts, and subgraph restricts the tables to a subset of the qubits.
"""

import numpy as np
from numba import njit
from .witness_algebra import factor, systematic, short_pairs, walk, probe as sample


@njit(cache=True, no_cfunc_wrapper=True)
def diffuse(rows, cols, seeds, steps, bias):
    field = np.zeros(len(cols), np.float64)
    for col in seeds:
        field[col] = 1.0
    flow = np.empty(len(rows), np.float64)
    for step in range(steps):
        for row in range(len(rows)):
            total = 0.0
            for pos in range(1, rows[row, 0] + 1):
                total += field[rows[row, pos]]
            flow[row] = total / max(1, rows[row, 0])
        for col in range(len(cols)):
            total = 0.0
            for pos in range(1, cols[col, 0] + 1):
                total += flow[cols[col, pos]]
            field[col] = total / max(1, cols[col, 0])
    if bias:
        for col in range(len(cols)):
            field[col] /= max(1, cols[col, 0]) ** bias
    return field


def heat(run, side, steps, sources, bias, pairs, graph=0):
    seeds = run.rng.integers(run.size, size=sources)
    field = diffuse(*run.adj[side ^ graph], seeds, steps, bias)
    perm = np.argsort(-field).astype(np.int32)
    ans = sample(run.adj[side][0], run.fac[1 - side][3], perm, run.size + 1, pairs)
    run.submit(side, ans)


def anchored(run, roots, graph, steps, cold, pairs, deadline, stop=0.0):
    seed = np.empty(1, np.int64)
    for root in roots:
        if run.ctx.elapsed() >= deadline or run.upper**2 <= stop * run.size:
            return
        seed[0] = root
        field = diffuse(*run.adj[graph], seed, steps, 0)
        perm = np.argsort(field if cold else -field).astype(np.int32)
        ans = sample(run.adj[0][0], run.fac[1][3], perm, run.size + 1, pairs)
        run.submit(0, ans)


@njit(cache=True, no_cfunc_wrapper=True)
def shared_seeds(rows, cols, stabs, stabcols, roots, orbit):
    pairs = np.empty((len(roots) * cols.shape[1] * rows.shape[1], 2), np.int64)
    seen = np.full(len(cols), -1, np.int32)
    count = 0
    for root in roots:
        for idx in range(1, stabcols[root, 0] + 1):
            row = stabcols[root, idx]
            for pos in range(1, stabs[row, 0] + 1):
                seen[stabs[row, pos]] = root
        for idx in range(1, cols[root, 0] + 1):
            row = cols[root, idx]
            for pos in range(1, rows[row, 0] + 1):
                other = rows[row, pos]
                if root != other and seen[other] == root and orbit[other] >= orbit[root]:
                    seen[other] = -1
                    pairs[count, 0] = root
                    pairs[count, 1] = other
                    count += 1
    return pairs[:count]


def clustered(run, deadline):
    roots, orbit = run.proofs[0].problem[0][2:4]
    dim = run.size - run.fac[0][2]
    if len(roots) > 24 or run.adj[0][0].shape[1] > 32:
        return
    if dim > run.size * 0.55 and dim * len(roots) > 4000:
        if run.adj[0][1].shape[1] == 5 and run.proofs[0].single_intersection:
            deadline = max(deadline, run.ctx.elapsed() + 0.024)
        anchored(run, roots, 1, 25, False, dim // 2, deadline, 1.7)
        if run.upper**2 <= run.size * 1.7:
            return
    anchored(run, roots, 0, 5, True, run.size, deadline)
    if dim * len(roots) > 4000 or run.ctx.elapsed() >= deadline:
        return
    seeds = shared_seeds(*run.adj[0], *run.adj[1], roots, orbit)
    for seed in seeds:
        if run.ctx.elapsed() >= deadline:
            return
        field = diffuse(*run.adj[0], seed, 3, 0)
        perm = np.argsort(-field).astype(np.int32)
        ans = sample(run.adj[0][0], run.fac[1][3], perm, run.size + 1, min(dim, 128))
        run.submit(0, ans)


@njit(cache=True, no_cfunc_wrapper=True)
def improve(stabs, support, size):
    selected = np.zeros(size, np.uint8)
    selected[support] = 1
    changed = True
    while changed:
        changed = False
        for row in range(len(stabs)):
            common = 0
            for pos in range(1, stabs[row, 0] + 1):
                common += selected[stabs[row, pos]]
            if 2 * common > stabs[row, 0]:
                changed = True
                for pos in range(1, stabs[row, 0] + 1):
                    selected[stabs[row, pos]] ^= 1
    return np.flatnonzero(selected).astype(np.int32)


@njit(cache=True, no_cfunc_wrapper=True)
def project(rows, groups, tags, count):
    values = np.zeros(count, np.uint64)
    for idx in range(len(tags)):
        values[groups[idx]] ^= tags[idx]
    smaller = np.empty_like(rows)
    for row in range(len(rows)):
        width = 0
        for idx in range(1, rows[row, 0] + 1):
            slot = groups[rows[row, idx]]
            for pos in range(1, width + 1):
                if smaller[row, pos] == slot:
                    smaller[row, pos] = smaller[row, width]
                    width -= 1
                    break
            else:
                width += 1
                smaller[row, width] = slot
        smaller[row, 0] = width
    return smaller, values


@njit(cache=True, no_cfunc_wrapper=True)
def explore(rows, tags, groups, count, order, bound, steps, seed):
    reduced, values = project(rows, groups, tags, count)
    perm = np.arange(count, dtype=np.int32)
    echelon, marked, rank, _, _ = factor(reduced, perm, values)
    state, _ = systematic(echelon, marked, rank, perm, values)
    if not np.any(state[1]):
        return np.empty(0, np.int32)
    limit = (bound + order - 1) // order
    ans = short_pairs(state, limit, True)
    if steps:
        alt = walk(state, len(ans) or limit, steps // state[0].size + 1, seed)
        if len(alt):
            ans = alt
    chosen = np.zeros(count, np.uint8)
    chosen[ans] = 1
    return np.flatnonzero(chosen[groups]).astype(np.int32)


@njit(cache=True, no_cfunc_wrapper=True)
def subgraph(rows, cols, chosen):
    links = cols[chosen]
    reduced = np.zeros_like(rows)
    for idx in range(len(chosen)):
        for pos in range(1, links[idx, 0] + 1):
            row = links[idx, pos]
            reduced[row, 0] += 1
            reduced[row, reduced[row, 0]] = idx
    return reduced, links


def patch_search(run, side, deadline, trials):
    rows, cols, chosen, tags = run.patch
    opening = run.edges > 30000 and trials in (2, 8)
    for turn in range(trials):
        if turn and run.ctx.elapsed() >= deadline:
            break
        if turn and trials == 8 and run.upper**2 <= run.size // 18:
            break
        if opening:
            cold = cols[0, 0] <= 3
            seeds = run.rng.integers(len(chosen), size=1)
            field = diffuse(rows, cols, seeds, 6 if cold else 12, 0)
            perm = np.argsort(field if cold else -field, kind="stable").astype(np.int32)
        else:
            seeds = run.rng.integers(len(chosen), size=1 if not turn else 3 + turn % 6)
            field = diffuse(rows, cols, seeds, 6 + turn % 5 * 3, 0)
            perm = np.argsort(-field).astype(np.int32)
        ans = sample(rows, tags, perm, run.upper, len(chosen))
        run.submit(side, chosen[ans].astype(np.int32))
