"""Helpers shared by the handoff engines.

body encodes the header fields n, m, ORDER, the extra checks and the symmetries as varints, and sparse builds row and
column adjacency lists (count first, then the entries) from compressed column data. packed_basis and is_stab test
membership in rowspace(G) on bit-packed rows; two_steps and recurrent compute statistics of the Tanner graph.
"""

import numpy as np
from numba import njit, types
from numba.extending import intrinsic
from ..encoding import put, leading_zeros


@njit(cache=True)
def body(n, m, order, eptr, eidx, permutations):
    count = 5 + order.size + eptr.size - 1 + eidx.size + permutations.size
    out = np.empty(5 * count, np.uint8)
    pos = put(out, 0, n)
    pos = put(out, pos, m)
    pos = put(out, pos, 1)
    for q in order:
        pos = put(out, pos, q)
    pos = put(out, pos, eptr.size - 1)
    for j in range(eptr.size - 1):
        pos = put(out, pos, eptr[j + 1] - eptr[j])
        for k in range(eptr[j], eptr[j + 1]):
            pos = put(out, pos, eidx[k])
    pos = put(out, pos, permutations.shape[0])
    for j in range(permutations.shape[0]):
        for q in permutations[j]:
            pos = put(out, pos, q)
    return out[:pos]


@njit(cache=True)
def two_steps(rlist, clist):
    """paths[a, b]: the number of non-backtracking paths check a - qubit - check - qubit - check b."""
    paths = np.zeros((len(rlist), len(rlist)), np.int16)
    for row in range(len(rlist)):
        for first in range(1, rlist[row, 0] + 1):
            qubit = rlist[row, first]
            for col in range(1, clist[qubit, 0] + 1):
                mid = clist[qubit, col]
                if mid == row:
                    continue
                for second in range(1, rlist[mid, 0] + 1):
                    dest = rlist[mid, second]
                    if dest != qubit:
                        for index in range(1, clist[dest, 0] + 1):
                            end = clist[dest, index]
                            if end != mid:
                                paths[row, end] += 1
    return paths


@njit(cache=True)
def sparse(columns, checks, weights, order):
    rlist = np.zeros((len(weights), weights.max() + 2), np.int32)
    clist = np.zeros((len(order), np.diff(columns).max() + 1), np.int32)
    for bit in order:
        clist[bit, 0] = columns[bit + 1] - columns[bit]
        for index in range(columns[bit], columns[bit + 1]):
            row = checks[index]
            clist[bit, index - columns[bit] + 1] = row
            rlist[row, 0] += 1
            rlist[row, rlist[row, 0]] = bit
    return rlist, clist


@njit(cache=True)
def packed_basis(rows, n):
    echelon = np.zeros((n, rows.shape[1]), dtype=np.uint64)
    rank = 0
    for i in range(rows.shape[0]):
        x = rows[i].copy()
        high = (n + 63) // 64 - 1
        while high >= 0:
            if x[high] == 0:
                high -= 1
                continue
            p = high * 64 + 63 - leading_zeros(x[high])
            if echelon[p, high] == 0:
                echelon[p] = x
                rank += 1
                break
            for j in range(high + 1):
                x[j] ^= echelon[p, j]
    return rank, echelon


@njit(cache=True)
def is_stab(state, echelon, temp):
    temp[:] = 0
    for q in range(state.size):
        if state[q] == 1:
            temp[q // 64] ^= np.uint64(1) << np.uint64(q % 64)
    high = temp.size - 1
    while high >= 0:
        if temp[high] == 0:
            high -= 1
            continue
        q = high * 64 + 63 - leading_zeros(temp[high])
        if echelon[q, high] == 0:
            return False
        for j in range(high + 1):
            temp[j] ^= echelon[q, j]
    return True


@intrinsic
def popcount(context, value):
    def emit(context, builder, signature, args):
        return builder.ctpop(args[0])

    return types.int64(types.uint64), emit


@intrinsic
def low(context, value):
    def emit(context, builder, signature, args):
        return builder.cttz(args[0], context.get_constant(types.boolean, False))

    return types.int64(types.uint64), emit


@njit(cache=True)
def recurrent(rlist, clist):
    """0 unless every check contains exactly six qubits of column weight 3; then 6 if every check shares a second
    check with two of these qubits (a 4-cycle), and 7 otherwise."""
    seen = np.full(len(rlist), -1, np.int32)
    short = True
    for row in range(len(rlist)):
        degree = 0
        repeated = False
        for pos in range(1, rlist[row, 0] + 1):
            bit = rlist[row, pos]
            if clist[bit, 0] == 3:
                degree += 1
                for slot in range(1, 4):
                    other = clist[bit, slot]
                    if other != row:
                        repeated |= seen[other] == row
                        seen[other] = row
        if degree != 6:
            return 0
        short &= repeated
    return 6 if short else 7
