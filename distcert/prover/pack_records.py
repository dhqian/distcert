"""Record writers shared by the packing routines of multiwalk. write_lp() writes a packing as CLOSE_PACK, or as CLOSE_LP
when qubits may be covered several times. raise_one() looks for a check of a packing whose saturated free qubits can be
covered by its sums with even checks (pair extra checks); these sums turn a packing that just reaches the threshold
into a CLOSE_LP that exceeds it."""

import numpy as np
from numba import njit
from numba.cpython.unsafe.numbers import trailing_zeros
from . import vec512


@njit(inline="always")
def put(stream, pos, value):
    if value < 128:
        stream[pos] = value
        return pos + 1
    stream[pos] = 128 | (value & 127)
    value >>= 7
    if value >= 128:
        stream[pos + 1] = 128 | (value & 127)
        pos += 1
        value >>= 7
        if value >= 128:
            stream[pos + 1] = 128 | (value & 127)
            pos += 1
            value >>= 7
    stream[pos + 1] = value
    return pos + 2


@njit(cache=True, _nrt=False)
def write_lp(stream, pos, seq, count, denom, weights, extra, boost, clean):
    if denom == 1 and extra == 0 and clean:
        stream[pos] = 32
        pos = put(stream, pos + 1, count)
        for idx in range(count):
            pos = put(stream, pos, seq[idx])
        return pos
    unique = 0
    for idx in range(count + extra):
        row = seq[idx]
        if weights[row] == 0:
            seq[unique] = row
            unique += 1
        weights[row] += extra + 1 if idx < count else 1
    if extra:
        weights[boost] += 1 - extra
    stream[pos] = 33
    pos = put(stream, pos + 1, denom * (extra + 1))
    pos = put(stream, pos, unique)
    for idx in range(unique):
        row = seq[idx]
        pos = put(stream, pos, row)
        pos = put(stream, pos, weights[row])
        weights[row] = 0
    return pos


@njit(cache=True, _nrt=False)
def raise_one(columns, pairs, loc_odd, masks, reverse, full, seq, count, seen):
    rows = len(pairs)
    for idx in range(count):
        row = seq[idx]
        if row >= rows or seen[row]:
            continue
        seen[row] = 1
        extra = 0
        failed = False
        for word in range(len(full)):
            bits = masks[row, word] & full[word]
            while bits:
                col = reverse[word * 64 + trailing_zeros(bits)]
                found = False
                for slot in range(1, columns[col, 0] + 1):
                    other = columns[col, slot]
                    if loc_odd[other] >= 0 or pairs[row, other] < 0:
                        continue
                    busy = np.uint64(0)
                    if len(full) == 8:
                        busy = np.uint64(vec512.blocks(masks, row, other, full))
                    else:
                        for part in range(len(full)):
                            busy |= full[part] & ~masks[row, part] & masks[other, part]
                    if busy == 0:
                        seq[count + extra] = pairs[row, other]
                        extra += 1
                        bits &= ~masks[other, word]
                        found = True
                        break
                if not found:
                    failed = True
                    break
            if failed:
                break
        if not failed and extra:
            return extra, row
    return 0, -1
