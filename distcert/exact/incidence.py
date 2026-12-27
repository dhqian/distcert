"""Sparse incidence structure of a dense binary matrix.

scan reads the matrix once in memory order, skipping zero 64-byte blocks, and returns the row CSR arrays, the column
CSR arrays, the row weights and the first column of each row. adjacency turns the two CSR structures into padded
tables whose column 0 holds the length of each list.
"""

import numpy as np
from llvmlite import ir
from numba.extending import register_jitable
from numba import njit, types
from numba.cpython.unsafe.numbers import trailing_zeros
from numba.extending import intrinsic


@intrinsic
def mask64(typingctx, data, start):
    def codegen(context, builder, signature, args):
        source = context.make_array(signature.args[0])(context, builder, args[0]).data
        vector = ir.VectorType(ir.IntType(8), 64)
        address = builder.bitcast(builder.gep(source, [args[1]]), vector.as_pointer())
        lanes = builder.load(address, align=1)
        active = builder.icmp_unsigned("!=", lanes, ir.Constant(vector, None))
        return builder.bitcast(active, ir.IntType(64))

    return types.uint64(data, start), codegen


@register_jitable(cache=True, no_cfunc_wrapper=True)
def nonempty(data):
    blocks = len(data) // 64
    masks = np.empty(blocks + 1, np.uint64)
    offsets = np.empty(blocks + 1, np.int64)
    count = 0
    for block in range(blocks):
        start = block * 64
        mask = mask64(data, start)
        offsets[count] = start
        masks[count] = mask
        count += mask != 0
    start = blocks * 64
    mask = np.uint64(0)
    for index in range(start, len(data)):
        if data[index]:
            mask |= np.uint64(1) << np.uint64(index - start)
    if mask:
        offsets[count] = start
        masks[count] = mask
        count += 1
    return offsets[:count], masks[:count]


@njit(cache=True, no_cfunc_wrapper=True)
def ordered(data, height, width, transposed):
    offsets, masks = nonempty(data)
    total = 0
    for mask in masks:
        while mask:
            total += 1
            mask &= mask - np.uint64(1)
    indices = np.empty(total, np.int64)
    starts = np.zeros(height + 1, np.int64)
    ptr = np.zeros(width + 1, np.int64)
    count = 0
    for slot in range(len(masks)):
        mask = masks[slot]
        while mask:
            address = offsets[slot] + trailing_zeros(mask)
            row = address // width
            col = address - row * width
            starts[row + 1] += 1
            ptr[col + 1] += 1
            indices[count] = col
            count += 1
            mask &= mask - np.uint64(1)
    for row in range(height):
        starts[row + 1] += starts[row]
    for col in range(width):
        ptr[col + 1] += ptr[col]
    rows = np.empty(total, np.int64)
    cursor = ptr[:-1].copy()
    for row in range(height):
        for pos in range(starts[row], starts[row + 1]):
            col = indices[pos]
            rows[cursor[col]] = row
            cursor[col] += 1
    if transposed:
        starts, indices, ptr, rows = ptr, rows, starts, indices
    weights = np.diff(starts)
    tops = np.zeros(len(weights), np.int64)
    for row in range(len(weights)):
        if weights[row]:
            tops[row] = indices[starts[row]]
    return starts, indices, ptr, rows, weights, tops


def scan(matrix):
    transposed = matrix.flags.f_contiguous and not matrix.flags.c_contiguous
    source = matrix.T if transposed else np.ascontiguousarray(matrix)
    data = source.reshape(-1)
    data.flags.writeable = False
    return ordered(data, *source.shape, transposed)


@njit(cache=True, no_cfunc_wrapper=True)
def padded(ptr, entries):
    width = 0
    for row in range(len(ptr) - 1):
        width = max(width, ptr[row + 1] - ptr[row])
    result = np.zeros((len(ptr) - 1, width + 1), np.int32)
    for row in range(len(result)):
        first = ptr[row]
        weight = ptr[row + 1] - first
        result[row, 0] = weight
        for slot in range(weight):
            result[row, slot + 1] = entries[first + slot]
    return result


def adjacency(incidence):
    return padded(*incidence[:2]), padded(*incidence[2:4])
