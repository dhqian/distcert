"""Code automorphisms from the Tanner graph. discover() computes generators of the automorphism group of the coloured
Tanner graph of H and G with igraph, keeps at most 256 generators that merge qubit orbits (orbit_generators), and
returns them with the qubit orbits listed in the given order; the runner declares them as header symmetries."""

import numpy as np
import igraph as ig
from numba import njit


@njit(cache=True)
def orbit_generators(permutations):
    n = permutations.shape[1]
    parent = np.arange(n)
    selected = np.empty(min(256, len(permutations)), dtype=np.int64)
    count = 0
    for j in range(len(permutations)):
        useful = False
        for q in range(n):
            a, b = q, permutations[j, q]
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            while parent[b] != b:
                parent[b] = parent[parent[b]]
                b = parent[b]
            if a != b:
                parent[a] = b
                useful = True
        if useful:
            selected[count] = j
            count += 1
            if count == 256:
                break
    for q in range(n):
        a = q
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        parent[q] = a
    return selected[:count], parent


def discover(H, G, order, data=None, cache=None, colors=None):
    n, m = H.shape[1], H.shape[0]
    # If H and G have the same rows, an automorphism of the Tanner graph of H also preserves G,
    # so the checks of G are left out of the graph.
    same = False
    if len(H) == len(G):
        hrows = {row.tobytes() for row in np.packbits(H, axis=1)}
        grows = {row.tobytes() for row in np.packbits(G, axis=1)}
        same = hrows == grows
    if data is None:
        a, b = np.nonzero(H)
        c, d = np.nonzero(G)
    else:
        cp, a, _, _, gp, c = data[:6]
        b = np.repeat(np.arange(n, dtype=np.int64), np.diff(cp))
        d = np.repeat(np.arange(n, dtype=np.int64), np.diff(gp))
    edges = list(zip(b.tolist(), (a + n).tolist()))
    if not same:
        edges.extend(zip(d.tolist(), (c + n + m).tolist()))
    graph = ig.Graph(n=n + m + (0 if same else len(G)), edges=edges, directed=False)
    labels = [0] * n if colors is None else (np.unique(colors, return_inverse=True)[1] + 3).tolist()
    generators = graph.automorphism_group(color=labels + [1] * m + ([] if same else [2] * len(G)))
    permutations = np.asarray([gen[:n] for gen in generators], dtype=np.int64).reshape(len(generators), n)
    if cache is not None:
        # Store all generators, not only the orbit-merging ones selected below, together with the inputs.
        cache.update(H=H, G=G, permutations=permutations, graph=None if same else graph, data=data)
    selected, labels = orbit_generators(permutations)
    syms = [permutations[j].copy() for j in selected]
    groups = {}
    for q in order:
        groups.setdefault(int(labels[q]), []).append(int(q))
    return syms, list(groups.values())
