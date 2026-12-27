"""Dynamic program over a local set of faces that finds stabilizers for CLOSE_STAB in the search of triangle_tree.py.

solve takes the faces that meet In (and, for mode 1 or 2, their neighbours), orders them along the lattice direction of
largest spread, and searches the sums g of subsets of these faces for one with 2|In ∩ g| > |g|, or with equality and
the highest-priority qubit of g outside In (the equality case of CLOSE_STAB). If there is none, a backward pass records
for each qubit q a subset of faces that would close the node with In + q.
"""

import numpy as np
from numba.extending import register_jitable
from numba import njit


LIMIT = 128


def workspace(sides, rank, coords, width=10):
    rows, cols = sides
    slots = LIMIT << width
    return (
        rows,
        cols,
        rank,
        coords,
        np.empty(len(rows), np.int32),
        np.empty(len(cols), np.int32),
        np.empty(slots, np.int32),
        np.empty(slots, np.int32),
        np.empty(slots, np.int32),
        np.empty(slots, np.uint64),
        np.empty(slots, np.int32),
        np.empty(slots, np.int32),
        np.empty(slots, np.uint64),
        np.zeros(len(cols), np.uint64),
        np.zeros(len(cols), np.uint64),
    )


@njit(cache=True, inline="always")
def dominant(first, second):
    return first if abs(first) > abs(second) else second


@njit(cache=True, inline="always")
def odd(value):
    value ^= value >> 8
    value ^= value >> 4
    value ^= value >> 2
    return (value ^ (value >> 1)) & 1


@register_jitable(cache=True, no_cfunc_wrapper=True)
def solve(data, initial, mode, axis_bias):
    rows, cols, rank, coords, number, sign, next_code, gain, tie, trace, delta, high, trace2, upper, closers = data
    support = np.empty(LIMIT, np.int32)
    number.fill(-1)
    sign.fill(1)
    closers.fill(0)
    upper.fill(0)
    count = 0
    for index in range(len(initial) - 1, -1, -1):
        site = initial[index]
        sign[site] = -1
        for row in cols[site]:
            if row < 0:
                break
            if number[row] < 0 and count < LIMIT:
                support[count] = row
                number[row] = count
                count += 1
    if mode:
        for index in range(count):
            for site in rows[support[index]]:
                if site < 0:
                    break
                for row in cols[site]:
                    if row < 0:
                        break
                    if (
                        number[row] < 0
                        and count < LIMIT
                        and (mode == 1 or coords[0, row] <= mode - 2 or coords[0, row] <= coords[0, support[index]])
                    ):
                        support[count] = row
                        number[row] = count
                        count += 1
    axis = 1
    best = -1
    for coord in range(1, len(coords)):
        low = 1000000000
        highpos = -1000000000
        for index in range(count):
            value = coords[coord, support[index]]
            highpos = max(highpos, value)
            low = min(low, value)
        spread = highpos - low
        if coord == 1:
            spread += axis_bias
        if spread > best:
            best = spread
            axis = coord
    for index in range(1, count):
        row = support[index]
        pos = index
        while pos > 0 and coords[axis, row] < coords[axis, support[pos - 1]]:
            support[pos] = support[pos - 1]
            pos -= 1
        support[pos] = row
    for index in range(count):
        number[support[index]] = index
    last = np.empty(LIMIT, np.int32)
    for index in range(count):
        end = index
        for site in rows[support[index]]:
            if site < 0:
                break
            for row in cols[site]:
                if row < 0:
                    break
                end = max(end, number[row])
        last[index] = end
    active = np.empty(LIMIT, np.int32)
    bits = np.empty(LIMIT, np.int32)
    masks = np.zeros((LIMIT, rows.shape[1]), np.int32)
    base = np.empty(LIMIT + 1, np.int32)
    base[0] = 0
    width = 0
    for index in range(count):
        if (2 << width) > len(gain) // LIMIT:
            return support[:0], -1, np.uint64(0), np.uint64(0)
        active[width] = index
        bits[index] = 1 << width
        width += 1
        for slot, site in enumerate(rows[support[index]]):
            if site < 0:
                break
            mask = 0
            for row in cols[site]:
                if row < 0:
                    break
                where = number[row]
                if where > index:
                    mask = 0
                    break
                if where >= 0:
                    mask |= bits[where]
            masks[index, slot] = mask
        begin = base[index]
        base[index + 1] = begin + (1 << width)
        # Compact the still-live assignments after the last site using each row.
        next_code[begin] = 0
        keep = 0
        for slot in range(width):
            prev = active[slot]
            label = 0
            if last[prev] > index:
                active[keep] = prev
                label = 1 << keep
                bits[prev] = label
                keep += 1
            for code in range(1 << slot):
                next_code[begin + (1 << slot) + code] = label | next_code[begin + code]
        width = keep

    maxstates = len(gain) // LIMIT
    amounts = np.empty((2, maxstates), np.int32)
    scores = np.empty((2, maxstates), np.int32)
    choices = np.empty((2, maxstates), np.uint64)
    choices2 = np.empty_like(choices)
    amounts[0, 0] = 0
    scores[0, 0] = 0
    choices[0, 0] = 0
    choices2[0, 0] = 0
    for index in range(count):
        begin = base[index]
        end = base[index + 1]
        half = (end - begin) // 2
        for pos in range(begin, end):
            delta[pos] = 0
            high[pos] = 0
        for slot, site in enumerate(rows[support[index]]):
            mask = masks[index, slot]
            if not mask:
                continue
            score = sign[site] * (len(rank) - rank[site])
            for pos in range(begin, end):
                if odd(mask & (pos - begin)):
                    delta[pos] -= sign[site]
                    high[pos] = dominant(high[pos], score)
        side = index & 1
        other = 1 - side
        nextsize = next_code[end - 1] + 1
        for code in range(nextsize):
            amounts[other, code] = -1000000
        for pos in range(begin, end):
            before = (pos - begin) & (half - 1)
            after = next_code[pos]
            amount = amounts[side, before] + delta[pos]
            score = dominant(scores[side, before], high[pos])
            path = choices[side, before]
            path2 = choices2[side, before]
            if pos >= begin + half:
                if index < 64:
                    path |= np.uint64(1) << np.uint64(index)
                else:
                    path2 |= np.uint64(1) << np.uint64(index - 64)
            gain[pos] = amount
            tie[pos] = score
            trace[pos] = path
            trace2[pos] = path2
            if amount > amounts[other, after] or (amount == amounts[other, after] and score > scores[other, after]):
                amounts[other, after] = amount
                scores[other, after] = score
                choices[other, after] = path
                choices2[other, after] = path2
    if amounts[count & 1, 0] > 0 or scores[count & 1, 0] > 0:
        return support[:count], base[count], choices[count & 1, 0], choices2[count & 1, 0]

    amounts[count & 1, 0] = 0
    scores[count & 1, 0] = 0
    choices[count & 1, 0] = 0
    choices2[count & 1, 0] = 0
    for index in range(count - 1, -1, -1):
        begin = base[index]
        end = base[index + 1]
        half = (end - begin) // 2
        side = index & 1
        other = 1 - side
        for pos in range(begin, end):
            before = (pos - begin) & (half - 1)
            after = next_code[pos]
            amount = amounts[other, after]
            score = scores[other, after]
            path = choices[other, after]
            path2 = choices2[other, after]
            total = amount + gain[pos]
            power = dominant(score, tie[pos])
            if total > -2 or (total == -2 and power > 0):
                for slot, site in enumerate(rows[support[index]]):
                    mask = masks[index, slot]
                    if mask and odd(mask & (pos - begin)) and (total > -2 or power > len(rank) - rank[site]):
                        closers[site] = path | trace[pos]
                        upper[site] = path2 | trace2[pos]
            amount += delta[pos]
            score = dominant(score, high[pos])
            if (
                pos < begin + half
                or amount > amounts[side, before]
                or (amount == amounts[side, before] and score > scores[side, before])
            ):
                amounts[side, before] = amount
                scores[side, before] = score
                if pos >= begin + half:
                    if index < 64:
                        path |= np.uint64(1) << np.uint64(index)
                    else:
                        path2 |= np.uint64(1) << np.uint64(index - 64)
                choices[side, before] = path
                choices2[side, before] = path2
    return support[:count], base[count], np.uint64(0), np.uint64(0)
