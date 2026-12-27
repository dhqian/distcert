"""Extra checks that make the Tanner graph regular.

complete groups the checks into clusters connected by sharing exactly a third of their qubits, and adds every sum of
two or more checks of a cluster that has the same weight as the checks, together with the rows it is the sum of.
regularize applies this to both check matrices of a code whose checks all have the same weight, and returns the
enlarged tables and their sources if every qubit then has the same degree. transpose builds the padded column table of
a padded row table.
"""

import numpy as np
from numba.extending import register_jitable
from numba import njit
from .witness_algebra import bit, popcount


@register_jitable(cache=True, no_cfunc_wrapper=True)
def clusters(rows, cols, required):
    size = len(rows)
    visits = np.zeros(size, np.int32)
    seen = np.zeros(size, np.uint8)
    order = np.empty(size, np.int32)
    starts = np.zeros(size + 1, np.int32)
    end = head = count = 0
    for start in range(size):
        if seen[start]:
            continue
        order[end] = start
        seen[start] = 1
        end += 1
        while head < end:
            row = order[head]
            head += 1
            for pos in range(1, rows[row, 0] + 1):
                col = rows[row, pos]
                for idx in range(1, cols[col, 0] + 1):
                    visits[cols[col, idx]] += 1
            for pos in range(1, rows[row, 0] + 1):
                col = rows[row, pos]
                for idx in range(1, cols[col, 0] + 1):
                    other = cols[col, idx]
                    if not seen[other] and visits[other] == required:
                        seen[other] = 1
                        order[end] = other
                        end += 1
                    visits[other] = 0
        count += 1
        starts[count] = end
    return order, starts[: count + 1]


@njit(cache=True, no_cfunc_wrapper=True)
def complete(rows, cols):
    width = rows.shape[1] - 1
    order, starts = clusters(rows, cols, width // 3)
    size = len(rows)
    result = np.zeros((size * 2, width + 1), np.int32)
    result[:size] = rows
    refs = np.zeros((size * 2, 12), np.int32)
    refs[:size, 0] = 1
    refs[:size, 1] = np.arange(size)
    ids = np.full(len(cols), -1, np.int32)
    keys = np.empty(len(cols), np.int32)
    local = np.empty(11, np.uint64)
    table = np.zeros(1 << 11, np.uint64)
    used = size
    terms = 0
    for group in range(len(starts) - 1):
        subset = order[starts[group] : starts[group + 1]]
        if len(subset) < 3 or len(subset) > 11:
            continue
        length = 0
        for idx, row in enumerate(subset):
            mask = np.uint64(0)
            for pos in range(1, width + 1):
                col = rows[row, pos]
                if ids[col] < 0:
                    ids[col] = length
                    keys[length] = col
                    length += 1
                mask |= bit(ids[col])
            local[idx] = mask
        for idx in range(length):
            ids[keys[idx]] = -1
        if length > 64:
            continue
        for idx in range(len(subset)):
            for prev in range(1 << idx):
                code = prev + (1 << idx)
                mask = table[prev] ^ local[idx]
                table[code] = mask
                if not prev or popcount(mask) != width:
                    continue
                terms += popcount(np.uint64(code))
                if used >= size * 2 or terms > 4 * size:
                    return rows, refs[:size]
                for pos in range(idx + 1):
                    if code >> pos & 1:
                        refs[used, 0] += 1
                        refs[used, refs[used, 0]] = subset[pos]
                for pos in range(length):
                    if mask & bit(pos):
                        result[used, 0] += 1
                        result[used, result[used, 0]] = keys[pos]
                used += 1
    return result[:used], refs[:used]


@njit(cache=True, no_cfunc_wrapper=True)
def transpose(rows, size):
    degrees = np.zeros(size, np.int32)
    for row in rows:
        for pos in range(1, row[0] + 1):
            degrees[row[pos]] += 1
    cols = np.zeros((size, degrees.max() + 1), np.int32)
    for idx, row in enumerate(rows):
        for pos in range(1, row[0] + 1):
            col = row[pos]
            cols[col, 0] += 1
            cols[col, cols[col, 0]] = idx
    return cols


def regularize(adj):
    for rows, cols in adj:
        if not (7 <= rows.shape[1] <= 15) or cols[:, 0].min() >= 3 or np.ptp(rows[:, 0]):
            return None
    expanded = []
    refs = []
    for rows, cols in adj:
        more, source = complete(rows, cols)
        if len(more) <= len(rows):
            return None
        full = transpose(more, len(cols))
        if np.ptp(full[:, 0]):
            return None
        expanded.append((more, full))
        refs.append(source)
    return expanded, refs
