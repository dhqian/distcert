"""Direct proof of level 4 for large sparse codes whose columns are distinct and nonzero. four() writes SPLIT_SYM
without generators over all qubits, then for each qubit a SPLIT_CHECK on its check with the fewest later qubits and a
CLOSE_TAIL for every second qubit; it returns an empty array if the column hashes cannot rule out some completion."""

import numpy as np
from numba import njit
from .front.header_fast import put
from .front.sparse.kernels import make_table
from .general_tree import possible


@njit(cache=True)
def four(rows, qubits, columns, checks, hashes):
    size = len(columns) - 1
    table = make_table(hashes)
    state = np.zeros(size, np.uint8)
    sigma = np.zeros(len(rows) - 1, np.uint8)
    out = np.empty(6 * (size + len(qubits) * 32) + 16, np.uint8)
    out[0], out[1], out[2], out[3] = 1, 4, 0x13, 0
    cursor = 4
    for bit in range(size):
        state[bit] = 1
        chosen = checks[columns[bit]]
        best = len(qubits) + 1
        for idx in range(columns[bit], columns[bit + 1]):
            row = checks[idx]
            sigma[row] = 1
            stop = rows[row + 1]
            pos = stop - 1
            while pos >= rows[row] and qubits[pos] > bit:
                pos -= 1
            if stop - pos - 1 < best:
                best = stop - pos - 1
                chosen = row
        out[cursor] = 0x10
        cursor = put(out, cursor + 1, chosen)
        for pos in range(rows[chosen + 1] - best, rows[chosen + 1]):
            other = qubits[pos]
            branch = -1
            for idx in range(columns[other], columns[other + 1]):
                row = checks[idx]
                if not sigma[row]:
                    branch = row
                    break
            state[other] = 1
            if branch < 0 or possible(branch, 2, rows, qubits, hashes[bit] ^ hashes[other], hashes, table, state):
                return out[:0]
            out[cursor] = 0x26
            cursor = put(out, cursor + 1, branch)
        for pos in range(rows[chosen + 1] - best, rows[chosen + 1]):
            state[qubits[pos]] = 0
        for idx in range(columns[bit], columns[bit + 1]):
            sigma[checks[idx]] = 0
    out[cursor] = 2
    return out[: cursor + 1]
