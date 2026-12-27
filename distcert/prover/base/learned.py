"""Logical class labels of one sector, by GF(2) elimination on rows packed into 64-bit words.

algebra(H, G) returns (labels, even): labels[q] holds the bits <l_k, e_q> for vectors l_k of ker G that are independent
modulo rowspace(H), so a vector of ker H is a nontrivial logical exactly when the XOR of the labels of its qubits is
nonzero; even tells whether every vector of ker H has even weight. dp_root uses the labels for its logical rows."""

import numpy as np
from numba import njit

try:
    import igraph as ig
except ImportError:
    ig = None


@njit
def kernel_vectors(packed, pivot):
    """Return the free columns and a basis of the null space of the rows of an echelon basis.

    packed[q] is the basis row with leading (highest) bit q where pivot[q] is set; basis vector j has a 1 in the j-th
    free column and none in the others.
    """
    n, words = packed.shape
    dimension = n - int(pivot.sum())
    expression = np.zeros((n, (dimension + 63) // 64), np.uint64)
    free = np.empty(dimension, np.int32)
    j = 0
    for q in range(n):
        if pivot[q] == 0:
            free[j] = q
            expression[q, j // 64] = np.uint64(1) << np.uint64(j % 64)
            j += 1
        else:
            for z in range(q // 64 + 1):
                bits = packed[q, z]
                b = 0
                while bits:
                    if bits & np.uint64(1):
                        r = z * 64 + b
                        if r < q:
                            for t in range(expression.shape[1]):
                                expression[q, t] ^= expression[r, t]
                    bits >>= np.uint64(1)
                    b += 1
    vectors = np.zeros((dimension, words), np.uint64)
    for j in range(dimension):
        for q in range(n):
            if (expression[q, j // 64] >> np.uint64(j % 64)) & np.uint64(1):
                vectors[j, q // 64] |= np.uint64(1) << np.uint64(q % 64)
    return free, vectors


@njit(inline="always")
def highest_bit(v):
    """Return the index of the highest set bit of a nonzero 64-bit word."""
    bit = 0
    if v >> np.uint64(32):
        v >>= np.uint64(32)
        bit += 32
    if v >> np.uint64(16):
        v >>= np.uint64(16)
        bit += 16
    if v >> np.uint64(8):
        v >>= np.uint64(8)
        bit += 8
    if v >> np.uint64(4):
        v >>= np.uint64(4)
        bit += 4
    if v >> np.uint64(2):
        v >>= np.uint64(2)
        bit += 2
    if v >> np.uint64(1):
        bit += 1
    return bit


@njit
def reduce_packed(v, basis, pivot):
    """Reduce v in place by the echelon basis; return its new leading bit, or -1 if v lies in the span."""
    for z in range(len(v) - 1, -1, -1):
        while v[z]:
            p = z * 64 + highest_bit(v[z])
            if pivot[p] == 0:
                return p
            for j in range(z + 1):
                v[j] ^= basis[p, j]
    return -1


@njit
def echelon_packed(rows, n):
    """Return (basis, pivot): an echelon basis of the packed rows, indexed by leading bit, and its pivot flags."""
    basis = np.zeros((n, rows.shape[1]), np.uint64)
    pivot = np.zeros(n, np.uint8)
    v = np.empty(rows.shape[1], np.uint64)
    for i in range(len(rows)):
        v[:] = rows[i]
        p = reduce_packed(v, basis, pivot)
        if p >= 0:
            pivot[p] = 1
            basis[p] = v
    return basis, pivot


@njit
def quotient_labels(hrows, grows, n):
    """Return `labels_from_basis` for the packed check rows hrows and stabilizer rows grows."""
    hb, hp = echelon_packed(hrows, n)
    gb, gp = echelon_packed(grows, n)
    return labels_from_basis(hb, hp, gb, gp, n)


@njit
def labels_from_basis(hb, hp, gb, gp, n):
    """Return (labels, even) from echelon bases of H (hb, hp; extended in place) and G (gb, gp).

    Vectors ℓ_k of ker G that are independent modulo rowspace(H) represent the logical classes; labels[q] holds the
    bits ⟨ℓ_k, e_q⟩. A vector v of ker H is a nontrivial logical exactly when the XOR of labels over v is nonzero.
    even tells whether the all-ones vector lies in rowspace(H), i.e. whether every vector of ker H has even weight.
    """
    ones = np.full(hb.shape[1], np.uint64(0xFFFFFFFFFFFFFFFF), np.uint64)
    if n % 64:
        ones[-1] = (np.uint64(1) << np.uint64(n % 64)) - np.uint64(1)
    even = reduce_packed(ones, hb, hp) < 0
    dimension = n - int(hp.sum()) - int(gp.sum())
    labels = np.zeros((n, max(1, (dimension + 63) // 64)), np.uint64)
    if dimension > 0:
        _, vectors = kernel_vectors(gb, gp)
        k = 0
        for i in range(len(vectors)):
            reduced = vectors[i].copy()
            p = reduce_packed(reduced, hb, hp)
            if p < 0:
                continue
            hp[p] = 1
            hb[p] = reduced
            for q in range(n):
                if (vectors[i, q // 64] >> np.uint64(q % 64)) & np.uint64(1):
                    labels[q, k // 64] |= np.uint64(1) << np.uint64(k % 64)
            k += 1
            if k == dimension:
                break
    return labels, even


def pack_matrix(A):
    """Return a 0/1 matrix with each row packed into 64-bit words (bit q is column q)."""
    words = (A.shape[1] + 63) // 64
    packed = np.packbits(A, axis=1, bitorder="little")
    aligned = np.zeros((len(A), words * 8), np.uint8)
    aligned[:, : packed.shape[1]] = packed
    return aligned.view(np.uint64).reshape(len(A), words)


def algebra(H, G, prepared=None):
    """Return (labels, even) of `labels_from_basis`; prepared holds precomputed echelon bases (hb, hp, gb, gp)."""
    if prepared is None:
        return quotient_labels(pack_matrix(H), pack_matrix(G), H.shape[1])
    hb, hp, gb, gp = prepared
    return labels_from_basis(hb.copy(), hp.copy(), gb, gp, H.shape[1])
