"""Recognition of hypergraph product codes from the sparse incidences of H and G, used by hgp_certificate. recognize()
splits the qubits into the two blocks of the product by 2-colouring, labels every qubit by a pair of classical indices
and returns the two classical matrices and the qubit layout if (H, G) is exactly their hypergraph product and the qubit
graph is connected, and None otherwise; find() returns the same as a dictionary."""

import numpy as np
from numba import njit


@njit(cache=True)
def _root(parent, q):
    while parent[q] != q:
        parent[q] = parent[parent[q]]
        q = parent[q]
    return q


@njit(cache=True)
def _join(parent, a, b):
    a, b = _root(parent, a), _root(parent, b)
    if a != b:
        parent[max(a, b)] = min(a, b)


@njit(cache=True)
def _labels(parent):
    labels = np.empty(parent.size, dtype=np.int64)
    mapping = np.full(parent.size, -1, dtype=np.int64)
    count = 0
    for q in range(parent.size):
        r = _root(parent, q)
        if mapping[r] < 0:
            mapping[r] = count
            count += 1
        labels[q] = mapping[r]
    return count, labels


@njit(cache=True)
def _label(color, side, hrp, hri, hcp, hci, grp, gri, gcp, gci):
    n, mh, mg = color.size, hrp.size - 1, grp.size - 1
    pu, pt = np.arange(mg), np.arange(mg)
    qs, qr = np.arange(mh), np.arange(mh)
    nleft = 0
    for q in range(n):
        h0, g0 = hci[hcp[q]], gci[gcp[q]]
        if color[q] == side:
            nleft += 1
            for j in range(hcp[q] + 1, hcp[q + 1]):
                _join(qs, h0, hci[j])
            for j in range(gcp[q] + 1, gcp[q + 1]):
                _join(pu, g0, gci[j])
        else:
            for j in range(hcp[q] + 1, hcp[q + 1]):
                _join(qr, h0, hci[j])
            for j in range(gcp[q] + 1, gcp[q + 1]):
                _join(pt, g0, gci[j])
    nu, u = _labels(pu)
    nt, t = _labels(pt)
    ns, s = _labels(qs)
    nr, r = _labels(qr)
    if nleft != ns * nu or n - nleft != nt * nr or mg != nt * nu or mh != ns * nr:
        return None
    seen_p = np.zeros(mg, dtype=np.uint8)
    seen_q = np.zeros(mh, dtype=np.uint8)
    for c in range(mg):
        p = t[c] * nu + u[c]
        if seen_p[p]:
            return None
        seen_p[p] = 1
    for c in range(mh):
        p = s[c] * nr + r[c]
        if seen_q[p]:
            return None
        seen_q[p] = 1
    left = np.full((ns, nu), -1, dtype=np.int64)
    right = np.full((nt, nr), -1, dtype=np.int64)
    a, b = np.empty(n, dtype=np.int64), np.empty(n, dtype=np.int64)
    for q in range(n):
        h0, g0 = hci[hcp[q]], gci[gcp[q]]
        if color[q] == side:
            a[q], b[q] = s[h0], u[g0]
            if left[a[q], b[q]] >= 0:
                return None
            left[a[q], b[q]] = q
        else:
            a[q], b[q] = t[g0], r[h0]
            if right[a[q], b[q]] >= 0:
                return None
            right[a[q], b[q]] = q
    A = np.zeros((nt, ns), dtype=np.uint8)
    B = np.zeros((nr, nu), dtype=np.uint8)
    for c in range(mg):
        for j in range(grp[c], grp[c + 1]):
            q = gri[j]
            if color[q] == side:
                if b[q] != u[c]:
                    return None
                A[t[c], a[q]] = 1
            else:
                if a[q] != t[c]:
                    return None
                B[b[q], u[c]] = 1
    AA, BB = np.zeros_like(A), np.zeros_like(B)
    for c in range(mh):
        for j in range(hrp[c], hrp[c + 1]):
            q = hri[j]
            if color[q] == side:
                if a[q] != s[c]:
                    return None
                BB[r[c], b[q]] = 1
            else:
                if b[q] != r[c]:
                    return None
                AA[a[q], s[c]] = 1
    if not np.array_equal(A, AA) or not np.array_equal(B, BB):
        return None
    wa, wb = A.sum(), B.sum()
    # Every entry agrees with the product, and equal entry counts show that none of its entries is missing.
    if gri.size != wa * nu + nt * wb or hri.size != ns * wb + wa * nr:
        return None
    return A, B, left, right


@njit(cache=True)
def recognize(hrp, hri, hcp, hci, grp, gri, gcp, gci):
    n = hcp.size - 1
    if not n or hrp.size <= 1 or grp.size <= 1:
        return None
    for q in range(n):
        if hcp[q] == hcp[q + 1] or gcp[q] == gcp[q + 1]:
            return None
    work = 0
    for c in range(hrp.size - 1):
        w = hrp[c + 1] - hrp[c]
        work += w * w
    for c in range(grp.size - 1):
        w = grp[c + 1] - grp[c]
        work += w * w
    if work > 1 << 24:
        return None
    color = np.full(n, -1, dtype=np.int8)
    marks = np.zeros(n, dtype=np.int64)
    queue = np.empty(n, dtype=np.int64)
    queue[0], color[0] = 0, 0
    head, tail = 0, 1
    # Two qubits are adjacent when they share a row of H and a row of G. In a hypergraph product they then lie in
    # different blocks, so a 2-colouring of this graph gives the blocks; the graph is traversed without building it.
    while head < tail:
        q = queue[head]
        head += 1
        for j in range(hcp[q], hcp[q + 1]):
            c = hci[j]
            for k in range(hrp[c], hrp[c + 1]):
                marks[hri[k]] = q + 1
        for j in range(gcp[q], gcp[q + 1]):
            c = gci[j]
            for k in range(grp[c], grp[c + 1]):
                p = gri[k]
                if p == q or marks[p] != q + 1:
                    continue
                if color[p] == color[q]:
                    return None
                if color[p] < 0:
                    color[p] = 1 - color[q]
                    queue[tail] = p
                    tail += 1
    if tail != n:
        return None
    for side in range(2):
        got = _label(color, side, hrp, hri, hcp, hci, grp, gri, gcp, gci)
        if got is not None:
            return got
    return None


def find(hdata, gdata):
    got = recognize(*hdata, *gdata)
    if got is None:
        return None
    A, B, left, right = got
    return {"H1": A, "H2": B, "left": left, "right": right}


def warm():
    rp = np.array([0, 1, 2, 3], dtype=np.int64)
    ri = np.arange(3, dtype=np.int64)
    recognize(rp, ri, rp, ri, rp, ri, rp, ri)
