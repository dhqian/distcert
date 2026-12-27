"""Light sums of two or three overlapping rows, which the runner adds to the general tree search as extra checks.
expand() keeps the sums whose weight is positive and at most the largest weight of their summands (and at most four
times the smallest row weight), drops sums equal to a row or to an earlier sum, and returns the row indices of each sum
with the sparse form of the matrix extended by the new rows."""

import numpy as np
from numba import njit
from .fiber_transport import row_words
from .front.sparse.conversion import sparse_matrix
from .popcount import popcount


@njit(cache=True)
def combinations(data, cutoff, cap):
    rows, qubits, columns, indices, weights = data
    count = len(weights)
    overlap = np.zeros((count, count), np.int32)
    for bit in range(len(columns) - 1):
        for slot in range(columns[bit], columns[bit + 1]):
            row = indices[slot]
            for pos in range(slot + 1, columns[bit + 1]):
                other = indices[pos]
                overlap[row, other] += 1
                overlap[other, row] += 1
    packed = row_words(rows, qubits, len(columns) - 1)
    output = np.empty((cap, 4), np.int64)
    length = 0
    adjacent = np.empty(count, np.int32)
    scans = 0
    for row in range(count):
        size = 0
        for other in range(row + 1, count):
            if overlap[row, other]:
                adjacent[size] = other
                size += 1
        for idx in range(size):
            other = adjacent[idx]
            weight = weights[row] + weights[other] - 2 * overlap[row, other]
            if 0 < weight <= min(cutoff, max(weights[row], weights[other])):
                output[length, 0] = weight
                output[length, 1] = row
                output[length, 2] = other
                output[length, 3] = -1
                length += 1
                if length >= cap:
                    return output
            if overlap[row, other] < 2:
                continue
            for pos in range(idx + 1, size):
                third = adjacent[pos]
                if not overlap[other, third]:
                    continue
                bound = min(cutoff, max(weights[row], weights[other], weights[third]))
                if weight + weights[third] - 2 * (overlap[row, third] + overlap[other, third]) > bound:
                    continue
                scans += 1
                total = 0
                for word in range(packed.shape[1]):
                    total += popcount(packed[row, word] ^ packed[other, word] ^ packed[third, word])
                if 0 < total <= bound:
                    output[length, 0] = total
                    output[length, 1] = row
                    output[length, 2] = other
                    output[length, 3] = third
                    length += 1
                if length >= cap or scans >= 100000:
                    return output[:length]
    return output[:length]


def expand(matrix, data, order):
    if not len(matrix) or len(matrix) > 2048 or data[4].max() > 32 or data[4].min() == 0:
        return (), data
    degree = np.diff(data[2])
    if degree @ degree > 1000000:
        return (), data
    candidates = combinations(data[:5], 4 * int(data[4].min()), 5 * len(matrix))
    if not len(candidates):
        return (), data
    keep = np.argsort(candidates[:, 0], kind="stable")
    weights, first, second, third = candidates[keep].T
    added = matrix[first] ^ matrix[second]
    use = third >= 0
    added[use] ^= matrix[third[use]]
    seen = {row.tobytes() for row in np.packbits(matrix, axis=1)}
    unique = []
    refs = []
    for idx, row in enumerate(np.packbits(added, axis=1)):
        key = row.tobytes()
        if key in seen:
            continue
        seen.add(key)
        unique.append(idx)
        refs.append(tuple(candidates[keep[idx], 1 : 4 if use[idx] else 3].tolist()))
        if len(unique) == len(matrix):
            break
    if not unique:
        return (), data
    return refs, sparse_matrix(np.vstack((matrix, added[unique])), order)
