"""Qubit orders, tables and certificate headers for the proof search of large_levels.

roots orders the qubits orbit by orbit under the symmetry generators, greedily preferring orbits whose qubits lie in
checks with few qubits left to place, and returns the orbit boundaries. csr, positions and paths build the padded
adjacency tables in that order, the bit position of every qubit in its checks and the counts of short paths from
qubits to checks. label_matrix gives every qubit a bit vector whose XOR over a support is zero exactly when the
support lies in the row space of the matrix. header writes a layout 5 header with the qubit order and the symmetry
generators.
"""

import igraph as ig
import numpy as np
from numba.extending import register_jitable
from numba import njit


@register_jitable(cache=True, no_cfunc_wrapper=True)
def pop(bits):
    value = np.uint64(bits)
    value -= (value >> np.uint64(1)) & np.uint64(0x5555555555555555)
    value = (value & np.uint64(0x3333333333333333)) + ((value >> np.uint64(2)) & np.uint64(0x3333333333333333))
    value = (value + (value >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return np.int64((value * np.uint64(0x0101010101010101)) >> np.uint64(56))


@njit(cache=True, inline="always")
def bit_index(bits):
    return pop((bits & -bits) - 1)


@njit(cache=True, no_cfunc_wrapper=True)
def echelon(words, size):
    piv = np.full(size, -1, np.int32)
    for row in range(len(words)):
        for offset in range(words.shape[1]):
            while words[row, offset]:
                lead = 64 * offset + bit_index(words[row, offset])
                other = piv[lead]
                if other == -1:
                    piv[lead] = row
                    break
                for block in range(offset, words.shape[1]):
                    words[row, block] ^= words[other, block]
            if words[row, offset]:
                break
    return piv


def packed(mat):
    padded = np.pad(np.ascontiguousarray(mat), ((0, 0), (0, -mat.shape[1] % 64)))
    return np.packbits(padded, axis=1, bitorder="little").view(np.uint64)


@njit(cache=True, no_cfunc_wrapper=True)
def quotient(words, piv):
    size = len(piv)
    labels = np.zeros((size, words.shape[1]), np.uint64)
    for col in range(size - 1, -1, -1):
        row = piv[col]
        if row < 0:
            labels[col, col // 64] = np.uint64(1) << np.uint64(col % 64)
            continue
        for block in range(col // 64, words.shape[1]):
            bits = words[row, block]
            while bits:
                other = 64 * block + bit_index(bits)
                if other != col:
                    for idx in range(col // 64, words.shape[1]):
                        labels[col, idx] ^= labels[other, idx]
                bits &= bits - np.uint64(1)
    return labels


def label_matrix(mat):
    words = packed(mat)
    piv = echelon(words, mat.shape[1])
    return quotient(words, piv)


def orbits(size, gens):
    if not gens:
        return np.arange(size, dtype=np.int32)
    edges = [(src, dst) for gen in gens for src, dst in enumerate(gen)]
    return np.array(ig.Graph(size, edges).connected_components().membership, np.int32)


@njit(cache=True, no_cfunc_wrapper=True)
def arrange(row_idx, qubits, width, degree, group, obj):
    count = group.max() + 1
    sizes = np.bincount(group)
    cols = np.full((len(group), int(degree.max()) + 1), -1, np.int32)
    rows = np.full((len(width), int(width.max()) + 1), -1, np.int32)
    cpos, rpos = np.zeros_like(degree), np.zeros_like(width)
    priority = np.zeros(count)
    for edge in range(len(qubits)):
        row, col = row_idx[edge], qubits[edge]
        cols[col, cpos[col]] = row
        cpos[col] += 1
        rows[row, rpos[row]] = col
        rpos[row] += 1
        priority[group[col]] += (1.0 / width[row] + obj[col]) / sizes[group[col]]
    remain = width.copy()
    order = np.empty(len(group), np.int32)
    starts = np.zeros(count + 1, np.int32)
    members = np.full(count, -1, np.int32)
    link = np.empty(len(group), np.int32)
    for col in range(len(group) - 1, -1, -1):
        block = group[col]
        link[col] = members[block]
        members[block] = col
    for pos in range(count):
        target = np.argmax(priority)
        priority[target] = -1e30
        index = starts[pos]
        col = members[target]
        while col != -1:
            order[index] = col
            index += 1
            for jj in range(degree[col]):
                row = cols[col, jj]
                remain[row] -= 1
                if remain[row] > 0:
                    bonus = 1.0 / (remain[row] * (remain[row] + 1))
                    for kk in range(width[row]):
                        block = group[rows[row, kk]]
                        priority[block] += bonus / sizes[block]
            col = link[col]
        starts[pos + 1] = index
    return order, starts


@njit(cache=True, no_cfunc_wrapper=True)
def multiplicity(rows, cols, degree, width):
    score = np.zeros(len(degree))
    count = np.zeros(len(degree), np.int32)
    for col in range(len(degree)):
        for jj in range(degree[col]):
            row = cols[col, jj]
            for kk in range(width[row]):
                other = rows[row, kk]
                if col != other:
                    score[col] += count[other]
                    count[other] += 1
        for jj in range(degree[col]):
            row = cols[col, jj]
            for kk in range(width[row]):
                count[rows[row, kk]] = 0
    return score


def roots(mat, gens, column_price=0.0, penalty=0.0, first=-1):
    rows, cols = mat.nonzero()
    width = np.bincount(rows, minlength=len(mat)).astype(np.int32)
    degree = np.bincount(cols, minlength=mat.shape[1]).astype(np.int32)
    group = orbits(len(degree), gens)
    obj = np.full(len(degree), column_price, dtype=np.float64)
    if first >= 0:
        obj[group == group[first]] += 100.0
    if penalty:
        table = incidence(rows, cols, width, degree, np.arange(len(degree), dtype=np.int32))
        obj -= penalty * multiplicity(*table) / np.maximum(1, degree)
    return arrange(rows, cols, width, degree, group, obj)


@njit(cache=True, no_cfunc_wrapper=True)
def incidence(row_idx, qubits, width, degree, order):
    rank = np.empty_like(order)
    for pos, col in enumerate(order):
        rank[col] = pos
    cols = np.full((len(degree), int(degree.max()) + 1), -1, np.int32)
    rows = np.full((len(width), int(width.max()) + 1), -1, np.int32)
    cpos, rpos = np.zeros_like(degree), np.zeros_like(width)
    for edge in range(len(qubits)):
        row, col = row_idx[edge], qubits[edge]
        cols[col, cpos[col]] = row
        cpos[col] += 1
    for col in order:
        for pos in range(degree[col]):
            row = cols[col, pos]
            rows[row, rpos[row]] = col
            rpos[row] += 1
    return rows, cols, degree, width


def csr(mat, order):
    ridx, qidx = mat.nonzero()
    width = np.bincount(ridx, minlength=len(mat)).astype(np.int32)
    degree = np.bincount(qidx, minlength=len(order)).astype(np.int32)
    return incidence(ridx, qidx, width, degree, order)


@njit(cache=True, no_cfunc_wrapper=True)
def positions(rows, cols, degree, width):
    masks = np.zeros(cols.shape, np.int64)
    joint = np.zeros((len(rows), len(rows)), np.uint32)
    for col in range(len(cols)):
        for index in range(degree[col]):
            row = cols[col, index]
            pos = 0
            while rows[row, pos] != col:
                pos += 1
            masks[col, index] = 1 << pos
            for other in range(degree[col]):
                joint[row, cols[col, other]] |= 1 << pos
    return masks, joint


@njit(cache=True, no_cfunc_wrapper=True)
def paths(rows, cols, degree, width):
    table = np.zeros((len(cols), len(rows)), np.int8)
    for col in range(len(cols)):
        for jj in range(degree[col]):
            row = cols[col, jj]
            for kk in range(width[row]):
                other = rows[row, kk]
                if col == other or degree[other] > degree[col]:
                    continue
                for tt in range(degree[other]):
                    target = cols[other, tt]
                    if target != row:
                        table[col, target] += 1
    return table


def numbers(data):
    out = bytearray()
    for value in data:
        value = int(value)
        while value >= 128:
            out.append(value & 127 | 128)
            value >>= 7
        out.append(value)
    return bytes(out)


def header(mat, order, gens):
    head = numbers((len(order), len(mat), 1)) + numbers(order) + numbers((0, len(gens)))
    head += b"".join(numbers(img) for img in gens) + bytes(6)
    return b"FDLB\x05" + len(head).to_bytes(4, "little") + head


@njit(cache=True, inline="always")
def toggle(free, masks, cols, degree, col):
    for idx in range(degree[col]):
        free[cols[col, idx]] ^= masks[col, idx]
