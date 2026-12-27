"""Qubit subsets (domains) in which the upper-bound search looks for logical operators supported inside the subset.

A domain is a connected part, in the Tanner graph of H, of a class of qubits with equal degree in H or in G, or of
one colour of a two-colouring of the qubits whose edges join the two common qubits of a stabilizer and a check that
overlap in exactly two qubits. enumerate_kernel searches a small restricted kernel exhaustively, and lift maps a
restricted vector back to the full code.
"""

import numpy as np
from numba import njit


@njit(cache=True, no_cfunc_wrapper=True)
def overlap_edges(hci, hcl, sci, scl, mh, ms):
    n = len(hcl)
    incidences = 0
    for qubit in range(n):
        incidences += hcl[qubit] * scl[qubit]
    if mh * ms > max(4096, 8 * incidences) and n > 0 and mh > 0:
        keys = np.empty(incidences, np.int64)
        offset = 0
        for qubit in range(n):
            for left in range(scl[qubit]):
                first_row = sci[qubit, left] * mh
                for right in range(hcl[qubit]):
                    pair = first_row + hci[qubit, right]
                    keys[offset] = pair * n + qubit
                    offset += 1
        keys.sort()
        edges = np.empty((incidences // 2, 2), np.int64)
        start = size = 0
        while start < incidences:
            pair = keys[start] // n
            end = start + 1
            while end < incidences and keys[end] // n == pair:
                end += 1
            if end == start + 2:
                edges[size, 0] = keys[start] % n
                edges[size, 1] = keys[start + 1] % n
                size += 1
            start = end
        return edges[:size].copy()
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


@njit(cache=True, no_cfunc_wrapper=True)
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


@njit(cache=True, no_cfunc_wrapper=True)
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
    # Skip the two-colouring when the table of (stabilizer, check) pairs or the incidence products would be too large.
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
    # Splitting into components can produce many small domains, so keep the largest ones.
    found.sort(key=len, reverse=True)
    return found[:cap]


@njit(cache=True, no_cfunc_wrapper=True)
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


@njit(cache=True, no_cfunc_wrapper=True)
def lift(v, ix, n):
    out = np.zeros((n + 63) // 64, np.uint64)
    for j in range(len(ix)):
        if v[j // 64] & (np.uint64(1) << np.uint64(j % 64)):
            c = ix[j]
            out[c // 64] |= np.uint64(1) << np.uint64(c % 64)
    return out
