"""Bit-level helpers shared by the searches.

They pack binary matrices into 64-bit words or Python integers, provide popcount and trailing-zero intrinsics for
numba, reduce integer rows over GF(2), compute the orbits of a set of qubit permutations, transpose CSR structures and
encode varints.
"""

import numpy as np
from numba import njit, types
from llvmlite import ir
from numba.extending import intrinsic


@njit(cache=True, no_cfunc_wrapper=True)
def orbit_partition(images, ncols):
    parent = np.arange(ncols, dtype=np.int32)
    for image in images:
        for col in range(ncols):
            left = col
            right = image[col]
            while parent[left] != left:
                left = parent[left]
            while parent[right] != right:
                right = parent[right]
            if left < right:
                parent[right] = left
            else:
                parent[left] = right
    ptr = np.zeros(ncols + 1, np.int32)
    for col in range(ncols):
        parent[col] = parent[parent[col]]
        ptr[parent[col] + 1] += 1
    for col in range(ncols):
        ptr[col + 1] += ptr[col]
    cursors = ptr[:-1].copy()
    members = np.empty(ncols, np.int32)
    for col in range(ncols):
        rep = parent[col]
        members[cursors[rep]] = col
        cursors[rep] += 1
    return ptr, members


@intrinsic
def popcount(typing_context, value):
    signature = types.int64(types.uint64)

    def codegen(context, builder, sig, args):
        return builder.ctpop(args[0])

    return signature, codegen


@intrinsic
def trailing(typing_context, value):
    signature = types.int64(types.uint64)

    def codegen(context, builder, sig, args):
        return builder.cttz(args[0], ir.Constant(ir.IntType(1), 0))

    return signature, codegen


def pack(matrix):
    width = matrix.shape[1]
    padded = np.zeros((len(matrix), (width + 63) // 64 * 64), np.uint8)
    padded[:, :width] = matrix
    return np.packbits(padded, axis=1, bitorder="little").view(np.uint64)


def integers(matrix):
    return [int.from_bytes(row.tobytes(), "little") for row in pack(matrix)]


def integer(vector):
    return int.from_bytes(vector.tobytes(), "little")


def support(value):
    result = []
    while value:
        bit = value & -value
        result.append(bit.bit_length() - 1)
        value ^= bit
    return result


def basis(rows):
    pivots = {}
    for row in rows:
        while row:
            pivot = row.bit_length() - 1
            other = pivots.get(pivot)
            if other is None:
                pivots[pivot] = row
                break
            row ^= other
    return pivots


def residual(row, pivots):
    while row:
        other = pivots.get(row.bit_length() - 1)
        if other is None:
            break
        row ^= other
    return row


def sparse(lists):
    offsets = np.zeros(len(lists) + 1, np.int32)
    for idx, row in enumerate(lists):
        offsets[idx + 1] = offsets[idx] + len(row)
    data = np.fromiter((item for row in lists for item in row), np.int32, count=int(offsets[-1]))
    return offsets, data


def compact_orbits(permutations, size):
    images = np.asarray(permutations, np.int32).reshape(len(permutations), size)
    ptr, members = orbit_partition(images, size)
    return np.concatenate((ptr[:1], ptr[1:][np.diff(ptr) > 0])), members


@njit(cache=True, no_cfunc_wrapper=True)
def transpose_csr(row_ptr, row_bits, size):
    offsets = np.zeros(size + 1, np.int32)
    for bit in row_bits:
        offsets[bit + 1] += 1
    for idx in range(size):
        offsets[idx + 1] += offsets[idx]
    tail = offsets.copy()
    data = np.empty(len(row_bits), np.int32)
    for row in range(len(row_ptr) - 1):
        for pos in range(row_ptr[row], row_ptr[row + 1]):
            bit = row_bits[pos]
            data[tail[bit]] = row
            tail[bit] += 1
    return offsets, data


@intrinsic
def pop(typingctx, arg):
    def gen(context, builder, signature, arguments):
        return builder.ctpop(arguments[0])

    return types.int64(types.uint64), gen


@intrinsic
def low(typingctx, arg):
    def gen(context, builder, signature, arguments):
        return builder.cttz(arguments[0], context.get_constant(types.boolean, False))

    return types.int64(types.uint64), gen


one = np.uint64(1)


def row_ints(matrix):
    return [int.from_bytes(row, "little") for row in np.packbits(matrix, axis=1, bitorder="little")]


@njit(inline="always")
def bit(index):
    return np.uint64(1) << np.uint64(index & 63)


def varint(value):
    value = int(value)
    result = bytearray()
    while value >= 128:
        result.append(128 | (value & 127))
        value >>= 7
    result.append(value)
    return result
