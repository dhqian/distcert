"""Witness search on a patch: the largest set of qubits of minimum degree that is connected through shared checks.

local picks the patch, stores it in run.patch and searches the code restricted to it, whose kernel vectors are the
kernel vectors of the full check matrix supported inside the patch. fold_component computes the automorphism group of
the patch, stores its generators in run.component_group, and searches the codes folded by the orbits of its cyclic
subgroups, whose words lift to unions of orbits.
"""

import numpy as np
import igraph as ig
from numba import njit
from .witness_algebra import factor, systematic, short_pairs, walk, popcount, bit, forward, find
from .action import subgroups
from .spread import subgraph, patch_search, project
from .complete import transpose


@njit(cache=True, no_cfunc_wrapper=True)
def components(rows, cols):
    minimum = cols[:, 0].min()
    seen = np.zeros(len(cols), np.uint8)
    reached = np.zeros(len(rows), np.uint8)
    labels = np.full(len(cols), -1, np.int32)
    lengths = np.empty(len(cols), np.int32)
    pending = np.empty(len(cols), np.int32)
    count = 0
    for start in range(len(cols)):
        if seen[start] or cols[start, 0] != minimum:
            continue
        pending[0] = start
        seen[start] = 1
        head = 0
        tail = 1
        while head < tail:
            col = pending[head]
            labels[col] = count
            head += 1
            for idx in range(1, minimum + 1):
                row = cols[col, idx]
                if reached[row]:
                    continue
                reached[row] = 1
                for pos in range(1, rows[row, 0] + 1):
                    other = rows[row, pos]
                    if not seen[other] and cols[other, 0] == minimum:
                        pending[tail] = other
                        tail += 1
                        seen[other] = 1
        lengths[count] = tail
        count += 1
    return labels, lengths[:count]


@njit(cache=True, no_cfunc_wrapper=True)
def restriction(rows, cols, tags, chosen):
    subset = np.zeros((len(rows), rows.shape[1]), np.int32)
    index = np.full(len(rows), -1, np.int32)
    count = 0
    for loc in range(len(chosen)):
        col = chosen[loc]
        for idx in range(1, cols[col, 0] + 1):
            row = cols[col, idx]
            if index[row] == -1:
                index[row] = count
                count += 1
            subrow = index[row]
            subset[subrow, 0] += 1
            subset[subrow, subset[subrow, 0]] = loc
    order = np.arange(len(chosen), dtype=np.int32)
    values = tags[chosen]
    echelon, marked, rank, _, _ = factor(subset[:count], order, values)
    state, even = systematic(echelon, marked, rank, order, values)
    return state


def restrict(run, side, chosen, effort):
    state = restriction(*run.adj[side], run.fac[1 - side][3], chosen)
    basis, labels, free, pivots = state
    if not np.any(labels):
        return
    run.submit(side, chosen[short_pairs(state, run.upper, True)])
    if effort:
        answer = walk(state, run.upper, effort // basis.size + 1, int(run.rng.integers(1 << 31)))
        run.submit(side, chosen[answer])


def local(run, side, effort):
    labels, sizes = components(*run.adj[side])
    if not len(sizes) or sizes.max() <= 8 or sizes.max() * 2 >= run.size:
        return False
    component = np.argmax(sizes)
    chosen = np.flatnonzero(labels == component)
    rows, cols = subgraph(*run.adj[side], chosen)
    if run.edges > 30000:
        rows = rows[rows[:, 0] > 0]
        cols = transpose(rows, len(chosen))
    run.patch = rows, cols, chosen, run.fac[1 - side][3][chosen]
    patch_search(run, side, run.ctx.elapsed() + 0.002, 2)
    if run.upper**2 > run.size and effort > 1000000:
        restrict(run, side, chosen, effort // 4)
    return True


@njit(cache=True, no_cfunc_wrapper=True)
def small_words(state, limit):
    basis, tags, free, pivots = state
    answer = find(state, limit, len(free))
    remaining = 350000
    best = len(answer) or limit
    top = middle = end = -1
    for row in range(2, len(free)):
        remaining -= row * (row - 1) // 2 * basis.shape[1]
        if remaining < 0:
            break
        for other in range(1, row):
            key = tags[row] ^ tags[other]
            if basis.shape[1] == 2:
                low = basis[row, 0] ^ basis[other, 0]
                high = basis[row, 1] ^ basis[other, 1]
                for last in range(other):
                    weight = 3 + popcount(low ^ basis[last, 0]) + popcount(high ^ basis[last, 1])
                    if weight < best and key != tags[last]:
                        top, middle, end, best = row, other, last, weight
            else:
                for last in range(other):
                    weight = 3
                    for idx in range(basis.shape[1]):
                        weight += popcount(basis[row, idx] ^ basis[other, idx] ^ basis[last, idx])
                    if weight < best and key != tags[last]:
                        top, middle, end, best = row, other, last, weight
    if top < 0:
        return answer
    result = np.empty(best, np.int32)
    result[0], result[1], result[2] = free[top], free[middle], free[end]
    count = 3
    for col in range(len(pivots)):
        idx = col >> 6
        if (basis[top, idx] ^ basis[middle, idx] ^ basis[end, idx]) & bit(col):
            result[count] = pivots[col]
            count += 1
    return result


def fold_component(run, side, deadline):
    rows, cols = run.adj[side]
    reduced, _, chosen, values = run.patch
    deg = cols[chosen[0], 0]
    count = len(chosen)
    used, checks = np.unique(cols[chosen, 1 : deg + 1].ravel(), return_inverse=True)
    checks = checks.ravel()
    graph = ig.Graph(
        n=count + len(used), edges=list(zip(np.repeat(np.arange(count), deg).tolist(), (checks + count).tolist()))
    )
    gens = [np.array(perm[:count], np.int32) for perm in graph.automorphism_group(color=[0] * count + [1] * len(used))]
    pair_work = count * (count - 1) // 2 * len(gens)
    if gens and pair_work <= 2000000:
        run.component_group = np.asarray(gens, np.int32)
    first = True
    for groups, dim, order in sorted(subgroups(gens), key=lambda record: record[2]):
        if not first and run.ctx.elapsed() >= deadline:
            break
        if dim * dim * len(reduced) > 50000000 or order >= run.upper:
            continue
        folded, tags = project(reduced, groups, values, dim)
        folded = folded[folded[:, 0] > 0]
        if first:
            deadline = max(deadline, run.ctx.elapsed() + 0.0045)
            first = False
        for attempt in range(min(48, 1 + dim * dim // 360)):
            if run.ctx.elapsed() >= deadline:
                break
            perm = run.rng.permutation(dim).astype(np.int32)
            state = forward(folded, tags, perm)
            if not np.any(state[1]):
                break
            ans = small_words(state, (run.upper + order - 1) // order)
            if len(ans):
                mask = np.zeros(dim, np.uint8)
                mask[ans] = 1
                run.submit(side, chosen[mask[groups] != 0].astype(np.int32))
