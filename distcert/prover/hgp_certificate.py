"""Layout-5 certificates for hypergraph product codes, recognized from the check matrices.

A CSS code is a hypergraph product HGP(H1, H2) when, after renaming qubits and checks,
    P = [H1 (x) I_n2 | I_m1 (x) H2^T]      (rows: the checks of the other type, G of the sector)
    Q = [I_n1 (x) H2 | H1^T (x) I_m2]      (rows: the sector's H; the logicals v satisfy Q v = 0)
with left qubits (s, u) in [n1] x [n2] and right qubits (t, r) in [m1] x [m2].  try_sparse() recognizes
this structure with hgp_recognize.find from the sparse row and column tables of the runner and builds the certificate
with product_plan; the module also holds the encoding helpers that product_plan uses.

The certificate is one layout-5 level (docs/certificates.md). The class rows
are the left vectors b (x) e_u (b in a basis of ker H1, u outside the pivots of H2) and the right vectors e_t (x) c
(c in a basis of ker H2^T, t outside the pivots of H1^T); together they form a basis of ker P modulo rowspace(Q).
There is one projection per b, with groups {(s, u') : s in supp b} for u' in [n2] and projected rows H2 (their lifts
are sums of the Q-checks (s, r), s in supp b, because H1 b = 0), and one per c, with groups {(t', r) : r in supp c}
for t' in [m1] and projected rows H1^T. Each class has one projection term with y = e_u (resp. e_t) and D the least
weight of a word of ker H2 with bit u (of ker H1^T with bit t): by the correctness argument of CLOSE_PROJ, a logical
in that class projects onto such a word. The level is LEVEL B-1, SPLIT_CLASS, one CLOSE_PROJ per class and END,
where B is the least D, so that d >= B. The checker verifies all of it (the span of the class rows, the lifts, the
terms and the D values)."""

from __future__ import annotations


import numpy as np
from numba import njit
from .front.header_fast import put
from . import hgp_recognize

MAX_PROJ_DIM = 20  # the checker enumerates ker H' of at most this dimension


@njit(cache=True)
def _encode(values):
    out = np.empty(5 * len(values), dtype=np.uint8)
    pos = 0
    for v in values:
        pos = put(out, pos, v)
    return out[:pos]


@njit(cache=True)
def _color(order, pred, n):
    color = np.zeros(n, dtype=np.int8)
    for q in order[1:]:
        color[q] = 1 - color[pred[q]]
    return color


def warm():
    hgp_recognize.warm()
    _encode(np.array([0, 127, 128, 16384], dtype=np.int64))
    for dtype in (np.int32, np.int64):
        _color(np.array([0, 1], dtype=dtype), np.array([-1, 0], dtype=dtype), 2)
    _rref_native(np.eye(3, dtype=np.uint8))
    from .product_plan import warm as plan_warm

    plan_warm()


@njit(cache=True)
def _rref_native(M):
    A = M.copy()
    m, n = A.shape
    piv = np.empty(min(m, n), dtype=np.int64)
    r = 0
    for c in range(n):
        if r == m:
            break
        p = r
        while p < m and not A[p, c]:
            p += 1
        if p == m:
            continue
        if p != r:
            for j in range(c, n):
                A[r, j], A[p, j] = A[p, j], A[r, j]
        for i in range(m):
            if i != r and A[i, c]:
                for j in range(c, n):
                    A[i, j] ^= A[r, j]
        piv[r] = c
        r += 1
    return A[:r], piv[:r]


def try_sparse(H, G, hdata, gdata, upper):
    """Certificate and proved bound for a hypergraph product, recognized from the sparse row and column tables that
    the runner has already built (hdata, gdata) and encoded by product_plan; None if there is no product structure."""
    n = H.shape[1]
    desc = hgp_recognize.find(hdata, gdata)
    if desc is None:
        return None
    from .product_plan import certificate as native_certificate

    return native_certificate(desc, n, len(H), upper)


def _varint(x):
    out = bytearray()
    while True:
        byte = x & 0x7F
        x >>= 7
        if x:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)
