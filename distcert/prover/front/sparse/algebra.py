"""Helpers for the start of the prover: packed 64-bit rows of a 0/1 matrix, varints, layout-3 and layout-4
certificate headers, and initial_two(), the level W = 2 written at the start (SPLIT_SYM without generators, then
CLOSE_TAIL on a check through each qubit)."""

import numpy as np
from numba import njit
from .kernels import put


def words(rows, n):
    packed = np.packbits(np.asarray(rows, dtype=np.uint8), axis=1, bitorder="little")
    padded = np.zeros((len(rows), ((n + 63) // 64) * 8), dtype=np.uint8)
    padded[:, : packed.shape[1]] = packed
    return padded.view(np.uint64)


def varint(v):
    out = bytearray()
    v = int(v)
    while v >= 128:
        out.append((v & 127) | 128)
        v >>= 7
    out.append(v)
    return out


@njit(cache=True)
def initial_two(first):
    out = np.empty(6 * first.size + 5, dtype=np.uint8)
    out[:4] = np.array([1, 2, 0x13, 0], dtype=np.uint8)
    pos = 4
    for row in first:
        out[pos] = 0x26
        pos = put(out, pos + 1, row)
    out[pos] = 2
    return out[: pos + 1]


@njit(cache=True)
def compact_header(n, m, order, permutations, explicit_order):
    out = np.empty(5 * (10 + order.size * (1 + len(permutations))), dtype=np.uint8)
    pos = put(out, 0, n)
    pos = put(out, pos, m)
    pos = put(out, pos, explicit_order)
    if explicit_order:
        for q in order:
            pos = put(out, pos, q)
    pos = put(out, pos, 0)
    pos = put(out, pos, len(permutations))
    for permutation in permutations:
        for q in permutation:
            pos = put(out, pos, q)
    pos = put(out, pos, 0)
    return out[:pos]


def header(n, m, order, extras=(), syms=(), regions=()):
    explicit_order = not np.array_equal(order, np.arange(n))
    if not extras and not regions:
        permutations = np.asarray(syms, dtype=np.int64).reshape(len(syms), n)
        out = compact_header(n, m, order, permutations, int(explicit_order)).tobytes()
        return b"FDLB\x03" + len(out).to_bytes(4, "little") + out
    out = varint(n) + varint(m) + varint(int(explicit_order))
    if explicit_order:
        for q in order:
            out += varint(q)
    out += varint(len(extras))
    for row in extras:
        out += varint(len(row))
        for c in row:
            out += varint(c)
    out += varint(len(syms))
    for sym in syms:
        for q in sym:
            out += varint(q)
    out += varint(0)
    if regions:
        out += varint(len(regions))
        for row in regions:
            out += varint(len(row))
            for q in row:
                out += varint(q)
    layout = 4 if regions else 3
    return b"FDLB" + bytes([layout]) + len(out).to_bytes(4, "little") + out
