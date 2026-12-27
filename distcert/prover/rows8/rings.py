"""Ring checks of the rows8 search. For check rows of weight 8 with three qubits of column weight 5 followed by five
of column weight 3 in priority order, make_rings() forms 17 extra checks per row, each the sum of the row and one
other row through each of a selected set of its qubits; for other structures it returns an empty table."""

import numpy as np
from numba import njit


@njit(cache=True)
def make_rings(rows, cols, labels, extra):
    height = len(rows)
    width = len(cols)
    active = rows.shape[1] == 9 and cols.shape[1] == 6 and len(extra) * 2 <= height * 22
    if active:
        for row in range(height):
            if rows[row, 0] != 8:
                active = False
                break
            for slot in range(1, 9):
                if cols[rows[row, slot], 0] != (5 if slot <= 3 else 3):
                    active = False
                    break
        for bit in range(width):
            for left in range(1, cols[bit, 0] + 1):
                for right in range(left + 1, cols[bit, 0] + 1):
                    if labels[bit, left, right] < 0:
                        active = False
    count = height * 17 if active else 0
    terms = np.zeros((count, 10), np.int32)
    if not active:
        return terms
    for row in range(height):
        for variant in range(17):
            code = row * 17 + variant
            if variant < 10:
                gap = 4 + variant // 2
                first = 4
            elif variant < 15:
                gap = 4 + variant - 10
                first = 1
            else:
                gap = 0
                first = 4 if variant == 15 else 1
            terms[code, 1] = row
            length = 1
            for pos in range(first, 9):
                if pos == gap:
                    continue
                bit = rows[row, pos]
                choose = (variant + pos * 7) % (cols[bit, 0] - 1)
                index = 0
                for slot in range(1, cols[bit, 0] + 1):
                    other = cols[bit, slot]
                    if other != row:
                        if index == choose:
                            length += 1
                            terms[code, length] = other
                            break
                        index += 1
            terms[code, 0] = length
    return terms
