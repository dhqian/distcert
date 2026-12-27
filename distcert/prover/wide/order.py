"""Priority order of the wide search. arrange() collects the qubit orbits of the symmetries and takes them one at a
time, preferring large orbits whose first qubit lies in rows with few remaining qubits; rank_rows() re-sorts the row
lists by priority."""

import numpy as np
from numba import njit


@njit(cache=True)
def arrange(perms, cols, degrees, sizes, bias):
    bits = len(cols)
    index = np.full(bits, -1, np.int32)
    members = np.empty(bits, np.int32)
    offsets = np.empty(bits + 1, np.int32)
    tail = 0
    count = 0
    for bit in range(bits):
        if index[bit] >= 0:
            continue
        offsets[count] = tail
        head = tail
        members[tail] = bit
        index[bit] = count
        tail += 1
        while head < tail:
            for perm in perms:
                other = perm[members[head]]
                if index[other] < 0:
                    members[tail] = other
                    index[other] = count
                    tail += 1
            head += 1
        count += 1
    offsets[count] = bits
    left = sizes.copy()
    choices = np.arange(count, dtype=np.int32)
    order = np.empty(bits, np.int32)
    starts = np.empty(count + 1, np.int32)
    tail = 0
    for step in range(count):
        best = 1e30
        first = step
        for pos in range(step, count):
            orbit = choices[pos]
            bit = members[offsets[orbit]]
            degree = degrees[bit]
            width = 0
            least = 1000000
            for slot in range(degree):
                cost = left[cols[bit, slot]]
                least = min(least, cost)
                width += cost
            score = (width + bias * least) / max(1, degree + bias) - degree - 2 * (offsets[orbit + 1] - offsets[orbit])
            if score < best:
                best = score
                first = pos
        orbit = choices[first]
        choices[first] = choices[step]
        starts[step] = tail
        for pos in range(offsets[orbit], offsets[orbit + 1]):
            bit = members[pos]
            for slot in range(degrees[bit]):
                left[cols[bit, slot]] -= 1
            order[tail] = bit
            tail += 1
    starts[count] = bits
    return order, starts


@njit(cache=True)
def rank_rows(order, cols, degrees, rows):
    offsets = np.zeros(len(rows), np.int32)
    for bit in order:
        for slot in range(degrees[bit]):
            row = cols[bit, slot]
            rows[row, offsets[row]] = bit
            offsets[row] += 1
