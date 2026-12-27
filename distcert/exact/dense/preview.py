"""Look-ahead choice of the odd check to branch on, for the densest codes searched by dense.

For each free qubit of an odd check, estimate counts the free qubits that would lie in four or more, and in five or
more, odd checks after the qubit is added to In; preview branches on the odd check with the lowest total estimate.
"""

import numpy as np
from numba.extending import register_jitable
from numba import njit
from .algebra import bit, popcount


@njit(inline="always")
def estimate(data, state, temp, col, count):
    updated = 0
    for idx in range(count):
        row = state.odd[idx]
        if not (data.bits[row, col // 64] & bit(col)):
            temp.rows[updated] = row
            updated += 1
    for slot in range(data.deg[col]):
        row = data.checks[col, slot]
        if state.loc[row] < 0:
            temp.rows[updated] = row
            updated += 1
    fours = 0
    fives = 0
    for block in range(len(state.free)):
        low = np.uint64(0)
        mid = np.uint64(0)
        high = np.uint64(0)
        overflow = np.uint64(0)
        for idx in range(updated):
            places = data.bits[temp.rows[idx], block]
            carry = low & places
            low ^= places
            higher = mid & carry
            mid ^= carry
            overflow |= high & higher
            high ^= higher
        free = state.free[block]
        if block == col // 64:
            free ^= bit(col)
        fours += popcount((overflow | high) & free)
        fives += popcount((overflow | (high & (mid | low))) & free)
    return temp.discount[updated] * (10 + fours + 2 * fives) ** 2


@register_jitable(cache=True, no_cfunc_wrapper=True)
def preview(data, state, temp, count):
    for idx in range(count):
        row = state.odd[idx]
        for slot in range(data.width[row]):
            temp.values[data.members[row, slot]] = -1.0
    minimum = 1.0e90
    chosen = state.odd[0]
    for idx in range(count):
        row = state.odd[idx]
        value = 0.0
        for slot in range(data.width[row]):
            col = data.members[row, slot]
            if state.free[col // 64] & bit(col):
                if temp.values[col] < 0:
                    temp.values[col] = estimate(data, state, temp, col, count)
                value += temp.values[col]
                if value >= minimum:
                    break
        if value < minimum:
            minimum = value
            chosen = row
    return chosen
