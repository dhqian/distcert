"""Symmetries of the code from the automorphism group of its coloured Tanner graph.

group returns generators of the qubit permutations that map X checks onto X checks and Z checks onto Z checks, and an
X<->Z duality if the graph has an automorphism that exchanges the two check types. subgroups lists the orbit
partitions of cyclic subgroups of these symmetries.
"""

import igraph as ig
import numpy as np
from numba import njit


@njit(cache=True, no_cfunc_wrapper=True)
def cycle_colors(rows, cols):
    """For each check, the number of pairs of walks check-qubit-check-qubit from it that end at the same qubit.

    Used as a check colour that speeds up the automorphism search.
    """
    score = np.zeros(len(rows), np.int64)
    hits = np.zeros(len(cols), np.int32)
    for start in range(len(rows)):
        hits[:] = 0
        total = 0
        for idx in range(1, rows[start, 0] + 1):
            col = rows[start, idx]
            for pos in range(1, cols[col, 0] + 1):
                other = cols[col, pos]
                for loc in range(1, rows[other, 0] + 1):
                    end = rows[other, loc]
                    total += hits[end]
                    hits[end] += 1
        score[start] = total
    return score


def group(adj, expanded=False):
    size = len(adj[0][1])
    top = size + sum(len(rows) for rows, cols in adj)
    edges = []
    offset = size
    for side, (rows, cols) in enumerate(adj):
        checks = np.arange(offset, offset + len(rows))
        edges.extend(
            zip(
                np.repeat(checks, rows[:, 0]).tolist(), rows[:, 1:][np.arange(rows.shape[1] - 1) < rows[:, :1]].tolist()
            )
        )
        edges.extend(zip(checks.tolist(), [top + side] * len(rows)))
        offset += len(rows)
    graph = ig.Graph(n=top + 2, edges=edges)
    colors = [0] * size + [1] * (top - size) + [2, 2]
    mixed = not expanded and all(
        rows.shape[1] <= 9 and cols[:, 0].min() == 3 and cols.shape[1] == 5 for rows, cols in adj
    )
    if mixed or expanded and len(edges) > 6000:
        values = np.concatenate([cycle_colors(rows, cols) for rows, cols in adj])
        colors[size:top] = (np.unique(values, return_inverse=True)[1] + 3).tolist()
    short = max(rows.shape[1] for rows, cols in adj) <= 10 and np.ptp(adj[0][1][:, 0])
    autos = graph.automorphism_group(sh="fs" if expanded or short else "fl", color=colors)
    dual = None
    gens = []
    for perm in autos:
        img = np.array(perm[:size], np.int32)
        if perm[top] != top:
            if dual is None:
                dual = img
            img = dual[img]
        if np.any(img != np.arange(size)):
            gens.append(img)
    if dual is not None:
        reverse = np.argsort(dual)
        gens += [dual[img[reverse]] for img in gens]
    return gens, dual


@njit(cache=True, no_cfunc_wrapper=True)
def cycles(perm):
    seen = np.zeros(len(perm), np.uint8)
    labels = np.empty(len(perm), np.int32)
    lengths = np.zeros(len(perm), np.int32)
    count = 0
    for start in range(len(perm)):
        if seen[start]:
            continue
        here = start
        while not seen[here]:
            seen[here] = 1
            labels[here] = count
            lengths[count] += 1
            here = perm[here]
        count += 1
    return labels, lengths[:count]


def subgroups(gens):
    """Yield (orbit labels, number of orbits, subgroup order) for cyclic subgroups of the generators.

    Only generators whose cycles all have the same length are used. For such a generator of order m, each power whose
    exponent is a proper divisor e of m with m / e at most 48 generates a subgroup of order m / e; partitions that
    were already yielded are skipped.
    """
    seen = set()
    for img in gens:
        labels, sizes = cycles(img)
        order = int(sizes.max())
        if sizes.min() != order:
            continue
        for idx in range(1, order):
            if order % idx == 0 and order // idx <= 48:
                power = img
                for digit in bin(idx)[3:]:
                    power = power[power]
                    if digit == "1":
                        power = img[power]
                labels, sizes = cycles(power)
                key = labels.tobytes()
                if key not in seen:
                    seen.add(key)
                    yield labels, len(sizes), order // idx
            if idx >= order // 2:
                break
