"""Choice of the branching check in the triple-shell search. select() scores every odd check by summing, over its free
qubits, how adding the qubit would change the graph of odd checks that share a qubit, skips qubits whose child a
stabilizer closes at once, and returns the odd check of least score."""

import numpy as np
from numba import njit


@njit(inline="always")
def degree(row, neighbors, active):
    total = 0
    for word in range(8):
        bits = neighbors[row, word] & active[word]
        while bits:
            bits &= bits - np.uint64(1)
            total += 1
    return total


@njit(cache=True, _nrt=False)
def select(
    rows, cols, state, odd, where, count, neighbors, active, gain, penalty, arity, touches, grows, gcols, glens, force
):
    for word in range(8):
        active[word] = 0
    for slot in range(count):
        row = odd[slot]
        active[row >> 6] |= np.uint64(1) << np.uint64(row & 63)
    best = 1 << 60
    choice = -1
    for slot in range(count):
        row = odd[slot]
        removed = degree(row, neighbors, active)
        score = 0
        for col in rows[row]:
            if col < 0:
                break
            if state[col]:
                continue
            cheap = 0
            for check in gcols[col]:
                if check < 0:
                    break
                limit = glens[check] - 2 * touches[check] - 2
                if limit < 0 or (limit == 0 and grows[check, 0] != col and state[grows[check, 0]] != 1):
                    cheap = 100
                elif limit <= 2 and force > cheap:
                    cheap = force
            if cheap == 100:
                continue
            hits = 1
            delta = -removed
            for index in range(arity):
                other = cols[col, index]
                if other != row:
                    amount = degree(other, neighbors, active)
                    present = where[other] >= 0
                    hits += present
                    delta += -amount if present else amount
            delta += hits * (hits - 1) // 2 - hits * (arity - hits)
            value = 100 + gain * delta - cheap
            if penalty >= 0:
                score += value + (hits - 1) * penalty
            else:
                value = max(10, 100 + gain * delta + gain * gain * delta * delta // 240)
                for step in range(hits - 1):
                    value = value * (-penalty) // 100
                score += value
            if score >= best and penalty < 0:
                break
        if score < best:
            best = score
            choice = row
    return choice
