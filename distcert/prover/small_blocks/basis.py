"""Helpers of the small_blocks search: popcount and trailing-zero intrinsics, varint records, the layout-5 header, a
GF(2) echelon form on Python integers for stabilizer membership tests, the level step given by even- or odd-weight
rounding, and a priority order that takes the orbit groups one at a time, preferring groups whose first qubit lies in
rows with few remaining qubits."""

import numpy as np
from llvmlite import ir
from numba import njit, types
from numba.extending import intrinsic


@intrinsic
def pop(typingctx, value):
    def codegen(context, builder, signature, args):
        return builder.ctpop(args[0])

    return types.int64(types.int64), codegen


@intrinsic
def low(typingctx, value):
    def codegen(context, builder, signature, args):
        return builder.cttz(args[0], ir.Constant(ir.IntType(1), 0))

    return types.int64(types.int64), codegen


@njit(cache=True, inline="always")
def put(buf, pos, value):
    while value >= 128:
        buf[pos] = (value & 127) | 128
        pos += 1
        value >>= 7
    buf[pos] = value
    return pos + 1


@njit(cache=True)
def encode(series):
    buf = np.empty(len(series) * 5, np.uint8)
    pos = 0
    for value in series:
        pos = put(buf, pos, value)
    return buf[:pos]


def record(*args):
    return encode(np.asarray(args, np.int64)).tobytes()


def header(mat, order, generators, refs):
    images = np.asarray(generators, np.int64).ravel()
    stream = np.r_[mat.shape[1], len(mat), 1, order, refs, len(generators), images, np.zeros(6, np.int64)]
    content = encode(stream).tobytes()
    return b"FDLB\x05" + len(content).to_bytes(4, "little") + content


def symroot(generators):
    return record(19, len(generators), *range(len(generators)))


def reduce_row(pivots, row):
    while row:
        pivot = pivots.get(row.bit_length())
        if pivot is None:
            break
        row ^= pivot
    return row


def echelon(mat):
    pivots = {}
    for bits in np.packbits(mat, axis=1, bitorder="little"):
        row = reduce_row(pivots, int.from_bytes(bits, "little"))
        if row:
            pivots[row.bit_length()] = row
    return pivots


def parity(check, stab):
    pivots = echelon(check)
    if not reduce_row(pivots, (1 << check.shape[1]) - 1):
        return 2, 0
    if not (stab.sum(1) % 2).any() and len(echelon(stab)) + len(pivots) + 1 == check.shape[1]:
        return 2, 1
    return 1, 0


@njit(cache=True)
def peel(labels, ptr, rows, lengths, square):
    width = len(labels)
    groups = labels.max() + 1
    heads = np.full(groups, -1, np.int64)
    links = np.empty(width, np.int64)
    for col in range(width - 1, -1, -1):
        group = labels[col]
        links[col] = heads[group]
        heads[group] = col
    order = np.empty(width, np.int64)
    cuts = np.zeros(groups + 1, np.int64)
    end = 0
    for step in range(groups):
        best = -1.0
        chosen = -1
        for group in range(groups):
            col = heads[group]
            if col < 0:
                continue
            score = 0.0
            for offset in range(ptr[col], ptr[col + 1]):
                size = lengths[rows[offset]]
                score += 1.0 / (size * size if square else size)
            if score > best + 1e-10:
                best = score
                chosen = group
        col = heads[chosen]
        heads[chosen] = -1
        while col >= 0:
            for offset in range(ptr[col], ptr[col + 1]):
                lengths[rows[offset]] -= 1
            order[end] = col
            end += 1
            col = links[col]
        cuts[step + 1] = end
    return order, cuts


def layout(labels, mat, square):
    ptr, rows = neighbors(mat.T)
    return peel(labels, ptr, rows, mat.sum(1, dtype=np.int64), square)


@njit(cache=True)
def neighbors(mat):
    ptr = np.zeros(len(mat) + 1, np.int64)
    cols = np.empty(mat.sum(), np.int64)
    count = 0
    for row in range(len(mat)):
        for col in range(mat.shape[1]):
            if mat[row, col]:
                cols[count] = col
                count += 1
        ptr[row + 1] = count
    return ptr, cols
