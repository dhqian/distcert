"""Systematic kernel basis of H from a reduced row echelon form, as packed rows followed by label words.

make_basis has one row per non-pivot column c, the kernel vector that is 1 on c and 0 on the other non-pivot
columns. The label words of a row are the XOR of the per-qubit words qmap over its support; the searches use
labels that are coordinates in ker H / rowspace(G), so a kernel vector is a nontrivial logical exactly when its
label is nonzero.
"""

import numpy as np
from numba import njit, types
from numba.extending import intrinsic
from llvmlite import ir


@intrinsic
def trailing(typingctx, x):
    sig = types.int64(types.uint64)

    def codegen(context, builder, signature, args):
        return builder.cttz(args[0], ir.Constant(ir.IntType(1), 0))

    return sig, codegen


@intrinsic
def countbits(typingctx, x):
    sig = types.int64(types.uint64)

    def codegen(context, builder, signature, args):
        return builder.ctpop(args[0])

    return sig, codegen


@njit(cache=True)
def make_basis(hr, piv, n, qmap):
    w = (n + 63) // 64
    tw = qmap.shape[1]
    used = np.zeros(n, np.uint8)
    for c in piv:
        used[c] = 1
    d = n - len(piv)
    g = np.zeros((d, w + tw), np.uint64)
    weights = np.zeros(d, np.int64)
    free = np.empty(d, np.int64)
    index = np.empty(n, np.int64)
    masks = np.zeros(w, np.uint64)
    row = 0
    for c in range(n):
        if used[c]:
            continue
        free[row] = c
        index[c] = row
        bit = np.uint64(1) << np.uint64(c % 64)
        masks[c // 64] |= bit
        g[row, c // 64] |= bit
        for t in range(tw):
            g[row, w + t] = qmap[c, t]
        row += 1
    for i in range(len(piv)):
        c = piv[i]
        b = c // 64
        bit = np.uint64(1) << np.uint64(c % 64)
        for z in range(w):
            remaining = hr[i, z] & masks[z]
            while remaining:
                q = z * 64 + trailing(remaining)
                remaining &= remaining - np.uint64(1)
                row = index[q]
                g[row, b] |= bit
                for t in range(tw):
                    g[row, w + t] ^= qmap[c, t]
    for i in range(d):
        for z in range(w):
            weights[i] += countbits(g[i, z])
    return g, free, weights
