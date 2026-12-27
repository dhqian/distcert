"""X<->Z dualities: qubit permutations that map rowspace(Hz) onto rowspace(Hx) and rowspace(Hx) onto rowspace(Hz).

Such a permutation maps the nontrivial X logicals onto the nontrivial Z logicals of the same weight, so d_X = d_Z.
The candidate is an isomorphism of the coloured Tanner graph onto the same graph with the X and Z checks swapped
(bliss, through python-igraph); it is verified here before it is declared (the caller verifies it again).
"""

import numpy as np


class Basis:
    """GF(2) row space with rows as Python ints (bit j = column j)."""

    def __init__(self, rows=()):
        self.rows = {}
        for r in rows:
            self.add(r)

    def reduce(self, v):
        while v:
            r = self.rows.get(v.bit_length() - 1)
            if r is None:
                return v
            v ^= r
        return 0

    def add(self, v):
        v = self.reduce(v)
        if v:
            self.rows[v.bit_length() - 1] = v

    def contains(self, v):
        return self.reduce(v) == 0


def pack(support):
    v = 0
    for q in support:
        v |= 1 << int(q)
    return v


def verify(Hx, Hz, img):
    """Return whether img maps every row of Hz into rowspace(Hx) and every row of Hx into rowspace(Hz)."""
    for rows, target in ((Hz, Hx), (Hx, Hz)):
        basis = Basis(pack(np.flatnonzero(r)) for r in target)
        for r in rows:
            if not basis.contains(pack(img[q] for q in np.flatnonzero(r))):
                return False
    return True


def find(Hx, Hz):
    """Return a verified X<->Z duality as a list img (qubit q maps to img[q]), or None."""
    if Hx.shape[0] != Hz.shape[0]:
        return None  # a graph isomorphism matches the checks one to one
    try:
        import igraph as ig
    except Exception:
        return None
    n, m = Hx.shape[1], Hx.shape[0]

    def tanner(A, B):  # qubits, then the checks of A (colour 1), then those of B (colour 2)
        edges = [(int(q), n + c) for c in range(m) for q in np.flatnonzero(A[c])]
        edges += [(int(q), n + m + c) for c in range(m) for q in np.flatnonzero(B[c])]
        return ig.Graph(n=n + 2 * m, edges=edges)

    colours = [0] * n + [1] * m + [2] * m
    try:
        iso, mapping, _ = tanner(Hx, Hz).isomorphic_bliss(
            tanner(Hz, Hx), return_mapping_12=True, color1=colours, color2=colours
        )
    except Exception:
        return None
    if not iso:
        return None
    img = [int(v) for v in mapping[:n]]
    return img if verify(Hx, Hz, img) else None
