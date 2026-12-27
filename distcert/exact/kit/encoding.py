"""Byte encoding of lower-bound certificates (docs/certificates.md, section 8).

Unsigned LEB128 varints in Python and in compiled code, certificate headers (layout 3, or layout 4 when regions
are declared), a proof of level W = 2 that splits on every qubit with SPLIT_SYM (no generators) and closes each child
with CLOSE_TAIL on a given check, and a 64-bit count-leading-zeros intrinsic.
"""

import numpy as np
from numba.extending import register_jitable
from numba import njit, types
from numba.extending import intrinsic
from llvmlite import ir


def number(value):
    value = int(value)
    if value < 128:
        return bytes([value])
    return bytes([128 | (value & 127)]) + number(value >> 7)


def numbers(values):
    return b"".join(map(number, values))


def vector(items):
    return number(len(items)) + numbers(items)


@register_jitable(cache=True, no_cfunc_wrapper=True)
def put(out, pos, value):
    while value >= 128:
        out[pos] = (value & 127) | 128
        pos += 1
        value >>= 7
    out[pos] = value
    return pos + 1


@njit(cache=True, no_cfunc_wrapper=True)
def encode_values(values):
    out = np.empty(5 * values.size, np.uint8)
    pos = 0
    for value in values:
        pos = put(out, pos, value)
    return out[:pos]


@intrinsic
def leading_zeros(typingctx, value):
    if value != types.uint64:
        return None
    signature = types.int64(types.uint64)

    def codegen(context, builder, sig, args):
        return builder.ctlz(args[0], ir.Constant(ir.IntType(1), 0))

    return signature, codegen


def varint(v):
    out = bytearray()
    v = int(v)
    while v >= 128:
        out.append((v & 127) | 128)
        v >>= 7
    out.append(v)
    return out


@njit(cache=True, no_cfunc_wrapper=True)
def initial_two(first):
    out = np.empty(6 * first.size + 5, dtype=np.uint8)
    out[:4] = np.array([1, 2, 0x13, 0], dtype=np.uint8)
    pos = 4
    for row in first:
        out[pos] = 0x26
        pos = put(out, pos + 1, row)
    out[pos] = 2
    return out[: pos + 1]


@njit(cache=True, no_cfunc_wrapper=True)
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
