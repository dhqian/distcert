"""Setup for mixed_weight.Solver: adjacency tables of H, the priority order, the extra checks and the certificate
header.

priority() orders whole symmetry orbits greedily, row_pairs() lists the sums of two checks that share a qubit,
select_shells() and short_covers() choose shells (sums of a check and one other check through each of its weight-3
qubits), and reach() and price_table() give the costs used to choose the check to branch on.
"""

import numpy as np
from numba import njit
from ..support import body


def varint(value):
    value = int(value)
    if value < 128:
        return bytes([value])
    return bytes([128 | (value & 127)]) + varint(value >> 7)


def basis(matrix):
    result = {}
    for vec in np.packbits(matrix, axis=1, bitorder="little"):
        word = int.from_bytes(vec, "little")
        while word:
            high = word.bit_length() - 1
            if high not in result:
                result[high] = word
                break
            word ^= result[high]
    return result


def contains(reducer, word):
    while word:
        high = word.bit_length() - 1
        if high not in reducer:
            return False
        word ^= reducer[high]
    return True


def neighbors(matrix):
    row, col = np.nonzero(matrix)
    counts = np.bincount(row, minlength=len(matrix))
    width = int(counts.max(initial=0))
    table = np.zeros((len(matrix), 1 + width), np.int32)
    table[:, 0] = counts
    table[row, np.arange(len(col)) - (counts.cumsum() - counts)[row] + 1] = col
    return table


@njit(cache=True)
def peel(sets, columns, widths, bias, exponent, shortest):
    size = len(columns)
    order = np.empty(size, np.int32)
    offsets = np.empty(len(sets) + 1, np.int32)
    remaining = np.ones(len(sets), np.uint8)
    cursor = 0
    for index in range(len(sets)):
        offsets[index] = cursor
        best = 1.0e50
        choice = -1
        for group in range(len(sets)):
            if remaining[group] == 0:
                continue
            rep = sets[group, 1]
            degree = columns[rep, 0]
            total, least = 0.0, 1.0e20
            for pos in range(1, degree + 1):
                cost = widths[columns[rep, pos]]
                least = min(least, cost)
                total += cost
            price = (total + shortest * least) / (max(1, degree) + shortest) - bias * degree
            if price < best:
                best, choice = price, group
        remaining[choice] = 0
        for pos in range(1, sets[choice, 0] + 1):
            bit = sets[choice, pos]
            order[cursor] = bit
            cursor += 1
            for slot in range(1, columns[bit, 0] + 1):
                widths[columns[bit, slot]] -= exponent ** (columns[bit, 0] - 3)
    offsets[len(sets)] = cursor
    return order, offsets


def priority(groups, columns, rows, bias=2.0, exponent=1.0, shortest=3.0):
    sets = np.zeros((len(groups), 1 + max(map(len, groups))), np.int32)
    for idx, group in enumerate(groups):
        sets[idx, 0] = len(group)
        sets[idx, 1 : 1 + len(group)] = group
    widths = rows[:, 0].astype(np.float64)
    if exponent != 1.0:
        for index, row in enumerate(rows):
            widths[index] = sum(exponent ** (int(columns[bit, 0]) - 3) for bit in row[1 : 1 + row[0]])
    return peel(sets, columns, widths, float(bias), float(exponent), float(shortest))


@njit(cache=True)
def row_pairs(columns, count):
    labels = np.zeros((count, count), np.int32)
    edges = np.empty((64 * count, 2), np.int32)
    total = 0
    for bit in range(len(columns)):
        for first in range(1, columns[bit, 0] + 1):
            left = columns[bit, first]
            for second in range(1, first):
                right = columns[bit, second]
                if labels[left, right] == 0:
                    if total == len(edges):
                        return labels, edges, total
                    labels[left, right] = labels[right, left] = count + total
                    edges[total, 0], edges[total, 1] = left, right
                    total += 1
    return labels, edges, total


def packbits(check):
    width = (check.shape[1] + 63) // 64
    capacity = 12 if width <= 12 else width
    words = np.zeros((len(check), capacity), np.uint64)
    words.view(np.uint8)[:, : (check.shape[1] + 7) // 8] = np.packbits(check, axis=1, bitorder="little")
    return words


@njit(cache=True)
def layout(columns, count, stride, width, stab_cols, other):
    rows = np.zeros((count, stride), np.int32)
    masks = np.zeros((count, width), np.uint64)
    thresholds = np.zeros((other, 2), np.int32)
    for bit in range(len(columns)):
        for slot in range(1, columns[bit, 0] + 1):
            row = columns[bit, slot]
            rows[row, 0] += 1
            rows[row, rows[row, 0]] = bit
            masks[row, bit >> 6] |= np.uint64(1) << (bit & 63)
        for slot in range(1, stab_cols[bit, 0] + 1):
            row = stab_cols[bit, slot]
            if thresholds[row, 0] == 0:
                thresholds[row, 1] = bit
            thresholds[row, 0] += 1
    return rows, masks, thresholds


@njit(cache=True)
def reach(rows, columns, cutoff, light):
    size = len(rows)
    costs = np.zeros((size, size, 3), np.int16)
    for start in range(size):
        for first in range(1, rows[start, 0] + 1):
            slot = rows[start, first]
            if slot < cutoff or columns[slot, 0] > 3:
                continue
            for pos in range(1, columns[slot, 0] + 1):
                middle = columns[slot, pos]
                if middle == start:
                    continue
                costs[start, middle, 0] += 1
                for second in range(1, rows[middle, 0] + 1):
                    bit = rows[middle, second]
                    if bit == slot or bit < cutoff or columns[bit, 0] > 3:
                        continue
                    for index in range(1, columns[bit, 0] + 1):
                        other = columns[bit, index]
                        if other == middle:
                            continue
                        costs[start, other, 1] += 1
                        if light:
                            continue
                        for third in range(1, rows[other, 0] + 1):
                            last = rows[other, third]
                            if last == bit or last < cutoff or columns[last, 0] > 3:
                                continue
                            for step in range(1, columns[last, 0] + 1):
                                finish = columns[last, step]
                                if finish != other:
                                    costs[start, finish, 2] += 1
    return costs


@njit(cache=True)
def price_table(rows, columns, cutoff, config):
    costs = np.zeros_like(rows)
    totals = np.zeros(len(rows), np.int32)
    for check in range(len(rows)):
        for pos in range(1, rows[check, 0] + 1):
            bit = rows[check, pos]
            if bit >= cutoff:
                totals[check] += config[2] if columns[bit, 0] > 3 else 100
    for check in range(len(rows)):
        for pos in range(1, rows[check, 0] + 1):
            bit = rows[check, pos]
            base = config[2] if columns[bit, 0] > 3 else 100
            least = 500
            average = 0
            for other in range(1, columns[bit, 0] + 1):
                target = columns[bit, other]
                if check != target:
                    future = totals[target] - base
                    least = min(least, future)
                    average += future
            average //= max(1, columns[bit, 0] - 1)
            costs[check, pos] = max(
                1, base * (10000 + config[12] * (least - 450) + config[13] * (average - 450)) // 10000
            )
    return costs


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
