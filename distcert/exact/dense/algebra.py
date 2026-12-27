"""GF(2) helpers, qubit orders and the certificate header of dense.

Basis row-reduces a matrix and tells whether every vector of its kernel has even weight. order_for orders the qubits
orbit by orbit, and header writes the layout-5 certificate header.
"""

import numpy as np
from numba import njit, types
from numba.extending import intrinsic
from ..binary import varint, bit


@intrinsic
def popcount(typingctx, value):
    def codegen(context, builder, signature, args):
        return builder.ctpop(args[0])

    return types.int64(types.uint64), codegen


@njit(inline="always")
def first(word):
    return popcount((word & (np.uint64(0) - word)) - np.uint64(1))


def packed(mat):
    rows, size = mat.shape
    words = np.zeros((rows, (size + 63) // 64), np.uint64)
    words.view(np.uint8)[:, : (size + 7) // 8] = np.packbits(mat, axis=1, bitorder="little")
    return words


@njit(cache=True, no_cfunc_wrapper=True)
def echelon(matrix, size):
    entry = np.full(size, -1, np.int32)
    for row in range(len(matrix)):
        for offset in range(matrix.shape[1]):
            while matrix[row, offset]:
                col = 64 * offset + first(matrix[row, offset])
                pivot = entry[col]
                if pivot < 0:
                    entry[col] = row
                    break
                for idx in range(offset, matrix.shape[1]):
                    matrix[row, idx] ^= matrix[pivot, idx]
            if matrix[row, offset]:
                break
    even = True
    ones = np.full(matrix.shape[1], ~np.uint64(0), np.uint64)
    for col in range(size):
        if ones[col // 64] & bit(col):
            row = entry[col]
            if row < 0:
                even = False
                break
            for idx in range(col // 64, matrix.shape[1]):
                ones[idx] ^= matrix[row, idx]
    return entry, even


class Basis:
    def __init__(self, matrix):
        self.rows = packed(matrix)
        self.pivot, self.even = echelon(self.rows, matrix.shape[1])
        self.rank = int((self.pivot >= 0).sum())


@njit(cache=True, no_cfunc_wrapper=True)
def peel(rows, cols, degree, width):
    size = len(degree)
    links = np.empty((size, max(1, degree.max())), np.int32)
    counters = np.zeros(size, np.int32)
    start = np.zeros(len(width) + 1, np.int32)
    score = degree.astype(np.float64) * 1.0e6
    for row in range(len(width)):
        start[row + 1] = start[row] + width[row]
    for idx in range(len(rows)):
        row, col = rows[idx], cols[idx]
        links[col, counters[col]] = row
        counters[col] += 1
        score[col] += 1.0 / width[row]
    order = np.empty(size, np.int32)
    for idx in range(size):
        chosen = np.argmax(score)
        order[idx] = chosen
        score[chosen] = -np.inf
        for slot in range(degree[chosen]):
            row = links[chosen, slot]
            width[row] -= 1
            if width[row]:
                increment = 1.0 / (width[row] * (width[row] + 1))
                for offset in range(start[row], start[row + 1]):
                    score[cols[offset]] += increment
    return order


@njit(cache=True, no_cfunc_wrapper=True)
def tilted(rows, cols, degree, width):
    links = np.empty((len(degree), max(1, degree.max())), np.int32)
    counts = np.zeros(len(degree), np.int32)
    costs = 2.0 ** (-0.45 * degree.astype(np.float64))
    prices = np.zeros(len(width), np.float64)
    mass = np.zeros(len(width), np.float64)
    for idx in range(len(rows)):
        row, col = rows[idx], cols[idx]
        mass[row] += costs[col]
        links[col, counts[col]] = row
        counts[col] += 1
    for row in range(len(width)):
        prices[row] = max(1.0e-12, mass[row]) ** (-8)
    order = np.empty(len(degree), np.int32)
    pending = np.arange(len(degree), dtype=np.int32)
    scale = 2.0 ** (0.8 * degree) / np.maximum(1, degree)
    for step in range(len(degree)):
        best = -1.0
        choice = step
        for idx in range(step, len(degree)):
            col = pending[idx]
            total = 0.0
            for slot in range(degree[col]):
                total += prices[links[col, slot]]
            if total * scale[col] > best:
                best = total * scale[col]
                choice = idx
        col = pending[choice]
        pending[choice] = pending[step]
        order[step] = col
        for slot in range(degree[col]):
            row = links[col, slot]
            mass[row] -= costs[col]
            prices[row] = max(1.0e-12, mass[row]) ** (-8)
    return order


def order_for(matrix, groups, mode):
    deg = matrix.sum(0).astype(np.int32)
    if mode == 7 and len(groups) == matrix.shape[1]:
        return tilted(*matrix.nonzero(), deg, matrix.sum(1, dtype=np.int32)), np.arange(len(groups) + 1, dtype=np.int32)
    if mode == 6 and len(groups) == matrix.shape[1]:
        return peel(*matrix.nonzero(), deg, matrix.sum(1, dtype=np.int32)), np.arange(len(groups) + 1, dtype=np.int32)
    if mode == 6:
        reps = np.array([group[0] for group in groups], np.int32)
        hits = matrix[:, reps].T.astype(np.float32)
        chosen = []
        residual = matrix.sum(1).astype(np.float32)
        selected = np.zeros(len(groups), bool)
        for _ in groups:
            score = deg[reps] * 1.0e8
            score = score + (hits @ (1 / np.maximum(1.0, residual)))
            score[selected] = -np.inf
            nxt = int(np.argmax(score))
            selected[nxt] = True
            chosen.append(groups[nxt])
            residual -= matrix[:, groups[nxt]].sum(1)
    else:
        chosen = sorted(groups, key=lambda group: -int(deg[group[0]]))
    prefix = np.cumsum([0] + [len(group) for group in chosen], dtype=np.int32)
    return np.asarray([col for group in chosen for col in group], np.int32), prefix


def header(matrix, order, syms):
    body = varint(len(order)) + varint(len(matrix)) + b"\1"
    for col in order:
        body.extend(varint(col))
    body.extend(b"\0" + varint(len(syms)))
    for img in syms:
        for col in img:
            body.extend(varint(col))
    body.extend(bytes(6))
    return b"FDLB\5" + len(body).to_bytes(4, "little") + bytes(body)
