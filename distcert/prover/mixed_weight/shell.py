"""Shell checks and the certificate header of the mixed_weight search. A shell check is the sum of a row and
neighbouring rows through its six weight-3 qubits; short_covers() keeps sums of six distinct rows that cancel all six of
these qubits, select_shells() picks sums for rows of weight 9, and declare() writes the layout-5 header whose extra
checks are the row pairs followed by the shell checks."""

import numpy as np
from numba import njit
from ..front.header_fast import body


@njit(cache=True)
def short_covers(rows, columns, quota):
    bank = np.empty((len(rows), quota, 8), np.int32)
    neighbors = np.empty((6, 2), np.int32)
    incidence = np.zeros(len(rows), np.uint8)
    picked = np.zeros(len(rows), np.uint8)
    for center in range(len(rows)):
        low = 0
        for slot in range(1, rows[center, 0] + 1):
            bit = rows[center, slot]
            if columns[bit, 0] != 3:
                continue
            if low == 6:
                return None
            side = 0
            for pos in range(1, 4):
                other = columns[bit, pos]
                if other != center:
                    neighbors[low, side] = other
                    incidence[other] |= 1 << low
                    side += 1
            low += 1
        if low != 6:
            return None
        total = 0
        for trial in range(64):
            code = (trial * 13) & 63
            parity = 63
            length = 1
            bank[center, total, 1] = center
            for slot in range(6):
                other = neighbors[slot, (code >> slot) & 1]
                if not picked[other]:
                    picked[other] = 1
                    length += 1
                    bank[center, total, length] = other
                    parity ^= incidence[other]
            for pos in range(2, length + 1):
                picked[bank[center, total, pos]] = 0
            if length != 6 or parity:
                continue
            bank[center, total, 0] = length
            total += 1
            if total == quota:
                break
        if total < quota:
            return None
        for slot in range(6):
            for side in range(2):
                incidence[neighbors[slot, side]] = 0
    return bank


@njit(cache=True)
def select_shells(rows, columns, low, quota, mode):
    sets = np.zeros((len(rows), quota, 8), np.int32)
    neighbors = np.empty((6, 2), np.int32)
    bank = np.zeros((64, 8), np.int32)
    priority = np.empty(64, np.int32)
    coverage = np.empty(len(columns), np.uint8)
    count = quota if mode else 64
    for center in range(len(rows)):
        pair = 0
        for index in range(1, rows[center, 0] + 1):
            bit = rows[center, index]
            if not low[bit]:
                continue
            side = 0
            for slot in range(1, 4):
                other = columns[bit, slot]
                if other != center:
                    neighbors[pair, side] = other
                    side += 1
            pair += 1
        for code in range(count):
            bank[code, 1] = center
            length = 1
            for pos in range(6):
                if mode:
                    mask = (pos + 1) & code
                    side = (mask ^ (mask >> 1) ^ (mask >> 2)) & 1
                else:
                    side = (code >> pos) & 1
                other = neighbors[pos, side]
                for prior in range(2, length + 1):
                    if bank[code, prior] == other:
                        break
                else:
                    length += 1
                    bank[code, length] = other
            bank[code, 0] = length
            if mode:
                sets[center, code, :] = bank[code, :]
                continue
            coverage[:] = 0
            score = 0
            for index in range(1, length + 1):
                row = bank[code, index]
                for slot in range(1, rows[row, 0] + 1):
                    bit = rows[row, slot]
                    value = 4 if low[bit] else 1
                    score += value if not coverage[bit] else -value
                    coverage[bit] ^= 1
            priority[code] = score * 5
        if mode:
            continue
        for place in range(quota):
            top = 0
            for index in range(1, count):
                if priority[index] < priority[top]:
                    top = index
            sets[center, place, :] = bank[top, :]
            priority[top] += 100000
            for index in range(count):
                common = 0
                for slot in range(2, bank[top, 0] + 1):
                    for prior in range(2, bank[index, 0] + 1):
                        common += bank[top, slot] == bank[index, prior]
                priority[index] += common * common
    return sets


@njit(cache=True)
def compose(masks, sources, edges):
    count = len(sources)
    quota = sources.shape[1]
    extra = count * quota
    words = np.zeros((extra, masks.shape[1]), np.uint64)
    ends = np.empty(1 + len(edges) + extra, np.int64)
    refs = np.empty(2 * len(edges) + 7 * extra, np.int64)
    ends[0] = 0
    offset = 0
    for index in range(len(edges)):
        refs[offset] = edges[index, 0]
        refs[offset + 1] = edges[index, 1]
        offset += 2
        ends[index + 1] = offset
    for center in range(count):
        for place in range(quota):
            slot = center * quota + place
            for index in range(1, 1 + sources[center, place, 0]):
                row = sources[center, place, index]
                refs[offset] = row
                offset += 1
                for word in range(masks.shape[1]):
                    words[slot, word] ^= masks[row, word]
            ends[len(edges) + slot + 1] = offset
    return words, ends, refs[:offset]


def extend(data, order, sym, edges, light):
    rows, columns, masks, pairs = data
    low = columns[:, 0] == 3
    count = len(rows)
    quota = min(8 if light else 16, (128 * count - 2 * len(edges)) // (7 * count))
    if rows.shape[1] == 10 and quota:
        sources = select_shells(rows, columns, low, quota, int(light))
    else:
        sources = np.empty((count, 0, 8), np.int32)
    return declare(masks, sources, order, sym, edges)


def declare(masks, sources, order, sym, edges):
    count = len(masks)
    words, ends, refs = compose(masks, sources, edges)
    permutations = np.asarray(sym, np.int64).reshape(len(sym), len(order))
    payload = body(len(order), count, order.astype(np.int64), ends, refs, permutations).tobytes() + bytes(6)
    head = b"FDLB\x05" + len(payload).to_bytes(4, "little") + payload
    return (words, sources, count + len(edges)), head
