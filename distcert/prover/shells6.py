"""Shell checks of six rows for check matrices in which every row has exactly six qubits of column weight 3 (the
structure detected by shells_wide.compact). sample() picks for every row `width` sums of the row and five other rows
that meet it in weight-3 qubits, chosen so that all six of its weight-3 qubits cancel, or returns None if some row has
too few such sums; packing.run uses them as extra checks in a temporary header for early levels."""

import numpy as np
from numba import njit


@njit(cache=True)
def sample(rows, cols, width):
    count = len(rows)
    refs = np.empty((count * width, 6), np.int32)
    incident = np.zeros((count, len(cols)), np.uint32)
    bodies = np.empty((count * width, rows.shape[1] * 6 + 1), np.int32)
    choices = np.empty((6, 2), np.int32)
    toggle = np.zeros(len(cols), np.uint8)
    marks = np.zeros(count, np.int32)
    picked = np.zeros(count, np.uint8)
    for center in range(count):
        low = 0
        for index in range(1, rows[center, 0] + 1):
            site = rows[center, index]
            if cols[site, 0] != 3:
                continue
            if low == 6:
                return None
            pos = 0
            for slot in range(1, 4):
                other = cols[site, slot]
                if other != center:
                    choices[low, pos] = other
                    pos += 1
                    marks[other] |= 1 << low
            low += 1
        if low != 6:
            return None
        used = 0
        for step in range(64):
            trial = ((step // 2) * 13) % 32
            if step & 1:
                trial ^= 63
            parity = 63
            tag = center * width + used
            refs[tag, 0] = center
            length = 1
            for pos in range(6):
                other = choices[pos, (trial >> pos) & 1]
                if picked[other]:
                    continue
                if length == 6:
                    parity = -1
                    break
                refs[tag, length] = other
                parity ^= marks[other]
                picked[other] = 1
                length += 1
            for pos in range(1, length):
                picked[refs[tag, pos]] = 0
            if parity or length != 6:
                continue
            for row in refs[tag]:
                for slot in range(1, rows[row, 0] + 1):
                    toggle[rows[row, slot]] ^= 1
            total = 0
            for row in refs[tag]:
                for slot in range(1, rows[row, 0] + 1):
                    site = rows[row, slot]
                    if toggle[site]:
                        toggle[site] = 0
                        total += 1
                        bodies[tag, total] = site
                        incident[center, site] |= 1 << used
            bodies[tag, 0] = total
            used += 1
            if used == width:
                break
        if used != width:
            return None
        for pos in range(6):
            marks[choices[pos, 0]] = 0
            marks[choices[pos, 1]] = 0
    return refs, incident, bodies, np.empty(0, np.uint8), -100 - width
