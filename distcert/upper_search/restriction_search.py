"""Qubit subsets (domains) to which the upper-bound search restricts its logicals.

A domain is a connected piece, through the rows of H, of a set of qubits with equal column weight in H (or in G),
or of one side of a two-colouring of the graph that joins the two common qubits of each pair (row of G, row of H)
that meets in exactly two qubits. The kernel of H restricted to a domain is the set of vectors of ker H supported in
it; enumerate_kernel searches a small one exhaustively and lift maps a restricted vector back to all qubits.
"""

import numpy as np
from numba import njit


@njit(cache=True)
def overlap_edges(hci, hcl, sci, scl, mh, ms):
    counts = np.zeros((ms, mh), np.uint32)
    first = np.full((ms, mh), -1, np.int64)
    second = np.full((ms, mh), -1, np.int64)
    for q in range(len(hcl)):
        for a in range(scl[q]):
            i = sci[q, a]
            for b in range(hcl[q]):
                j = hci[q, b]
                count = counts[i, j]
                if count == 0:
                    first[i, j] = q
                elif count == 1:
                    second[i, j] = q
                counts[i, j] += 1
    edges = np.empty((np.count_nonzero(counts == 2), 2), np.int64)
    pos = 0
    for i in range(ms):
        for j in range(mh):
            if counts[i, j] == 2:
                edges[pos, 0] = first[i, j]
                edges[pos, 1] = second[i, j]
                pos += 1
    return edges


@njit(cache=True)
def bipartition(edges, n, orientation):
    degree = np.zeros(n, np.int64)
    for a, b in edges:
        degree[a] += 1
        degree[b] += 1
    ptr = np.zeros(n + 1, np.int64)
    for c in range(n):
        ptr[c + 1] = ptr[c] + degree[c]
    adj = np.empty(ptr[n], np.int64)
    count = np.zeros(n, np.int64)
    for a, b in edges:
        adj[ptr[a] + count[a]] = b
        count[a] += 1
        adj[ptr[b] + count[b]] = a
        count[b] += 1
    color = np.full(n, -1, np.int64)
    queue = np.empty(n, np.int64)
    for root in range(n):
        if color[root] >= 0:
            continue
        color[root] = orientation[root]
        queue[0] = root
        head, tail = 0, 1
        while head < tail:
            c = queue[head]
            head += 1
            for p in range(ptr[c], ptr[c + 1]):
                q = adj[p]
                if color[q] < 0:
                    color[q] = 1 - color[c]
                    queue[tail] = q
                    tail += 1
                elif color[q] == color[c]:
                    return color, False
    return color, True


@njit(cache=True)
def component_ids(hi, hl, selected):
    n = len(selected)
    parent = np.arange(n)
    for i in range(len(hl)):
        first = -1
        for z in range(hl[i]):
            q = hi[i, z]
            if not selected[q]:
                continue
            a = q
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            if first < 0:
                first = a
            else:
                parent[a] = first
    for q in range(n):
        a = q
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        parent[q] = a
    return parent


def domains(graphs, n, rng, cap=16):
    hi, hl, hci, hcl = graphs[1]
    si, sl, sci, scl = graphs[2]
    masks = []
    for degrees in (hcl, scl):
        for degree in np.unique(degrees):
            ix = np.flatnonzero(degrees == degree)
            if 1 < len(ix) < n:
                masks.append(ix)
    # overlap_edges needs three arrays of len(sl) x len(hl) entries and time proportional to dot(hcl, scl), so it is
    # skipped for large matrices.
    if len(hl) * len(sl) <= 8000000 and np.dot(hcl, scl) <= 2000000:
        edges = overlap_edges(hci, hcl, sci, scl, len(hl), len(sl))
        if len(edges):
            orientation = rng.integers(0, 2, n, dtype=np.int64)
            colors, valid = bipartition(edges, n, orientation)
            if valid:
                for c in range(2):
                    ix = np.flatnonzero(colors == c)
                    if 1 < len(ix) < n:
                        masks.append(ix)
    found = []
    seen_masks = set()
    seen_domains = set()
    for ix in masks:
        key = tuple(ix)
        if key in seen_masks:
            continue
        seen_masks.add(key)
        selected = np.zeros(n, np.uint8)
        selected[ix] = 1
        ids = component_ids(hi, hl, selected)[ix]
        for root in np.unique(ids):
            idx = np.ascontiguousarray(ix[ids == root])
            if len(idx) < 2:
                continue
            key = tuple(idx)
            if key not in seen_domains:
                seen_domains.add(key)
                found.append(idx)
    # Splitting into components can give many small domains; keep the `cap` largest.
    found.sort(key=len, reverse=True)
    return found[:cap]


@njit(cache=True)
def enumerate_kernel(g, w):
    d, total = g.shape
    current = np.zeros(total, np.uint64)
    out = np.zeros(w, np.uint64)
    best = 1 << 30
    for index in range(1, 1 << d):
        value = index
        bit = 0
        while not (value & 1):
            value >>= 1
            bit += 1
        for z in range(total):
            current[z] ^= g[bit, z]
        nonzero = False
        for z in range(w, total):
            if current[z]:
                nonzero = True
        if not nonzero:
            continue
        weight = 0
        for z in range(w):
            x = current[z]
            while x:
                x &= x - np.uint64(1)
                weight += 1
        if weight < best:
            best = weight
            out[:] = current[:w]
    return out, best


@njit(cache=True)
def lift(v, ix, n):
    out = np.zeros((n + 63) // 64, np.uint64)
    for j in range(len(ix)):
        if v[j // 64] & (np.uint64(1) << np.uint64(j % 64)):
            c = ix[j]
            out[c // 64] |= np.uint64(1) << np.uint64(c % 64)
    return out
