"""Bijections between fibers (groups of qubits) induced by the rows of H, for fiber_stage. transport() links two
fibers of equal size when the rows of H that meet each of them in exactly one qubit define a bijection between all of
their qubits, and composes these bijections over every connected family of fibers; decomposition() returns the fibers
and, for each family, the qubits of every member that correspond to the qubits of the family's root fiber.
row_words() and transpose_words() pack sparse rows or columns as bit rows."""

import numpy as np
from numba import njit


@njit(cache=True)
def transport(rp, ri, labels):
    n = labels.size
    ids = np.full(n, -1, np.int64)
    which = np.empty(n, np.int64)
    local = np.empty(n, np.int64)
    sizes = np.zeros(n, np.int64)
    nf = 0
    for q in range(n):
        root = labels[q]
        if ids[root] < 0:
            ids[root] = nf
            nf += 1
        a = ids[root]
        which[q] = a
        local[q] = sizes[a]
        sizes[a] += 1
    fp = np.zeros(nf + 1, np.int64)
    for a in range(nf):
        fp[a + 1] = fp[a] + sizes[a]
    fq = np.empty(n, np.int64)
    for q in range(n):
        fq[fp[which[q]] + local[q]] = q
    capacity = 0
    max_row = 0
    for r in range(rp.size - 1):
        weight = rp[r + 1] - rp[r]
        capacity += weight * (weight - 1) // 2
        max_row = max(max_row, weight)
    xs = np.empty(capacity, np.int64)
    ys = np.empty(capacity, np.int64)
    links = np.empty(capacity, np.int64)
    heads = np.full(capacity, -1, np.int64)
    edge_a = np.empty(capacity, np.int64)
    edge_b = np.empty(capacity, np.int64)
    entries = np.empty(capacity, np.int64)
    lookup = {np.int64(-1): np.int64(-1)}
    dense_lookup = np.full(nf * nf if nf <= 1024 else 0, -1, np.int64)
    hits = np.full(nf, -1, np.int64)
    touched = np.empty(max_row, np.int64)
    count, edge_count = 0, 0
    for r in range(rp.size - 1):
        nt = 0
        for t in range(rp[r], rp[r + 1]):
            q = ri[t]
            a = which[q]
            if hits[a] == -1:
                touched[nt] = a
                nt += 1
                hits[a] = q
            else:
                hits[a] = -2
        for i in range(1, nt):
            a, j = touched[i], i
            while j > 0 and a < touched[j - 1]:
                touched[j] = touched[j - 1]
                j -= 1
            touched[j] = a
        for i in range(nt):
            a = touched[i]
            x = hits[a]
            if x < 0 or sizes[a] < 2 or sizes[a] > 512:
                continue
            for j in range(i + 1, nt):
                b = touched[j]
                y = hits[b]
                if y >= 0 and sizes[a] == sizes[b]:
                    key = a * nf + b
                    if dense_lookup.size:
                        e = dense_lookup[key]
                    elif key in lookup:
                        e = lookup[key]
                    else:
                        e = -1
                    if e < 0:
                        e = edge_count
                        edge_count += 1
                        if dense_lookup.size:
                            dense_lookup[key] = e
                        else:
                            lookup[key] = e
                        edge_a[e], edge_b[e] = a, b
                        entries[e] = 0
                    entries[e] += 1
                    xs[count] = local[x]
                    ys[count] = local[y]
                    links[count] = heads[e]
                    heads[e] = count
                    count += 1
        for i in range(nt):
            hits[touched[i]] = -1
    # Keep a link only if its qubit pairs form a bijection that covers every qubit of both fibers.
    ea = np.empty(count, np.int64)
    eb = np.empty(count, np.int64)
    offsets = np.empty(count + 1, np.int64)
    forward = np.empty(count, np.int64)
    backward = np.empty(count, np.int64)
    xy = np.empty(512, np.int64)
    yx = np.empty(512, np.int64)
    ne, used = 0, 0
    offsets[0] = 0
    for edge in range(edge_count):
        a, b = edge_a[edge], edge_b[edge]
        width = sizes[a]
        if entries[edge] < width:
            continue
        xy[:width] = -1
        yx[:width] = -1
        valid, populated = True, 0
        e = heads[edge]
        while e >= 0:
            x, y = xs[e], ys[e]
            if (xy[x] >= 0 and xy[x] != y) or (yx[y] >= 0 and yx[y] != x):
                valid = False
            if xy[x] == -1:
                populated += 1
            xy[x], yx[y] = y, x
            e = links[e]
        if valid and populated == width:
            ea[ne], eb[ne] = a, b
            for j in range(width):
                forward[used + j] = xy[j]
                backward[used + j] = yx[j]
            used += width
            offsets[ne + 1] = used
            ne += 1
    gp = np.zeros(nf + 1, np.int64)
    for e in range(ne):
        gp[ea[e] + 1] += 1
        gp[eb[e] + 1] += 1
    for a in range(nf):
        gp[a + 1] += gp[a]
    cursor = gp[:-1].copy()
    ge = np.empty(2 * ne, np.int64)
    for e in range(ne):
        a, b = ea[e], eb[e]
        ge[cursor[a]] = e
        ge[cursor[b]] = e
        cursor[a] += 1
        cursor[b] += 1
    seen = np.zeros(nf, np.uint8)
    images = np.empty(n, np.int64)
    members = np.empty(nf, np.int64)
    family_ptr = np.empty(nf + 1, np.int64)
    roots = np.empty(nf, np.int64)
    families, tail = 0, 0
    family_ptr[0] = 0
    for a in range(nf):
        if seen[a] or gp[a] == gp[a + 1]:
            continue
        roots[families] = a
        seen[a] = 1
        images[fp[a] : fp[a + 1]] = fq[fp[a] : fp[a + 1]]
        head = tail
        members[tail] = a
        tail += 1
        while head < tail:
            b = members[head]
            head += 1
            for s in range(gp[b], gp[b + 1]):
                e = ge[s]
                c = eb[e] if b == ea[e] else ea[e]
                if seen[c]:
                    continue
                seen[c] = 1
                members[tail] = c
                tail += 1
                for j in range(sizes[b]):
                    q = images[fp[b] + j]
                    pos = offsets[e] + local[q]
                    target = forward[pos] if b == ea[e] else backward[pos]
                    images[fp[c] + j] = fq[fp[c] + target]
        families += 1
        family_ptr[families] = tail
    return fp, fq, roots[:families], family_ptr[: families + 1], members[:tail], images


def decomposition(rp, ri, labels):
    fp, fq, roots, family_ptr, members, images = transport(rp, ri, labels)
    fibers = [fq[fp[a] : fp[a + 1]].tolist() for a in range(len(fp) - 1)]
    families = []
    for i, a in enumerate(roots):
        maps = {int(b): images[fp[b] : fp[b + 1]].tolist() for b in members[family_ptr[i] : family_ptr[i + 1]]}
        families.append((int(a), maps))
    return fibers, families


@njit(cache=True)
def row_words(rp, ri, n):
    result = np.zeros((rp.size - 1, (n + 63) // 64), np.uint64)
    for r in range(rp.size - 1):
        for t in range(rp[r], rp[r + 1]):
            q = ri[t]
            result[r, q // 64] |= np.uint64(1) << np.uint64(q % 64)
    return result


@njit(cache=True)
def transpose_words(cp, ci, m):
    n = cp.size - 1
    result = np.zeros((m, (n + 63) // 64), np.uint64)
    for q in range(n):
        for t in range(cp[q], cp[q + 1]):
            result[ci[t], q // 64] |= np.uint64(1) << np.uint64(q % 64)
    return result
