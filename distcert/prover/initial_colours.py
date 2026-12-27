"""Initial qubit colours for refine_more. tint() colours every qubit by its column weight and, for the qubits of weight
`pivot`, adds a hash of how often each neighbouring qubit is reached through rows of H (bit 1 of `channel`) and of G
(bit 2)."""

import numpy as np
from numba import njit
from .refine_automorphisms import gather, mix


@njit(cache=True)
def tint(check, stab, pivot, channel):
    size = len(check[2]) - 1
    marks = np.zeros(size, np.int64)
    queue = np.empty(size, np.int64)
    keys = np.empty(size, np.uint64)
    for bit in range(size):
        degree = check[2][bit + 1] - check[2][bit]
        value = np.uint64(degree)
        if degree == pivot:
            length = 0
            if channel & 1:
                length = gather(bit, check, marks, queue, length, 1)
            if channel & 2:
                length = gather(bit, stab, marks, queue, length, 65536)
            for idx in range(length):
                dest = queue[idx]
                value += mix(np.uint64(marks[dest]))
                marks[dest] = 0
        keys[bit] = value
    return keys
