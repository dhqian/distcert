"""Packing closures of dense.

pack looks for more than D times the remaining budget of odd checks that cover each free qubit at most D times,
after splitting on the few qubits that violate this (SPLIT_QUBIT), and writes CLOSE_PACK (D = 1) or CLOSE_LP with
unit weights; grow, thresholds, conflicts and thin search for such sets. dispatch computes a CLOSE_LP with
denominator 120 and individual weights that it lowers at heavily covered qubits.
"""

import numpy as np
from numba.extending import register_jitable
from numba import njit
from .algebra import first, bit, popcount
from collections import namedtuple


@njit(cache=True, inline="always")
def put_pair(out, pos, row, weight):
    while row >= 16384:
        out[pos] = (row & 127) | 128
        row >>= 7
        pos += 1
    high = row >> 7
    out[pos] = (row & 127) | (int(high != 0) << 7)
    out[pos + 1] = high if high else weight
    out[pos + 2] = weight
    return pos + 2 + int(high != 0)


@register_jitable(cache=True, no_cfunc_wrapper=True)
def fill(lines, starts, shares, room, count, peak, total, bound):
    for idx in range(count):
        room[idx] = peak - shares[idx]
    for group in range(2, -1, -1):
        for pos in range(group * 128, group * 128 + starts[group]):
            size = np.int32(lines[pos, 16])
            slack = 120
            for slot in range(size):
                slack -= shares[lines[pos, slot]]
            for slot in range(size):
                idx = lines[pos, slot]
                room[idx] = min(room[idx], slack)
                slack -= room[idx]
    for idx in range(count):
        total += room[idx]
    if total > bound:
        for idx in range(count):
            shares[idx] += room[idx]
    return total


@register_jitable(cache=True, no_cfunc_wrapper=True)
def dispatch(data, state, temp, stack, depth, count, left, limit, options):
    lines, shares = temp.lines, temp.shares
    starts = temp.price
    starts[0] = starts[1] = starts[2] = 0
    masks = temp.masks
    cap = max(2, options[7])
    for idx in range(len(state.loc) + 1):
        masks[idx] = np.uint64(0)
    for idx in range(count):
        row = state.odd[idx]
        masks[row] = bit(idx)
    for block in range(len(state.free)):
        mask = temp.planes[cap, block]
        while mask:
            col = block * 64 + first(mask)
            mask &= mask - np.uint64(1)
            hit = np.uint64(0)
            for slot in range(16):
                hit |= masks[data.compact[col, slot]]
            length = popcount(hit)
            if length > 16 or length < 3:
                return -1
            group = min(2, length - 3)
            pos = group * 128 + starts[group]
            if starts[group] >= 128:
                return -1
            starts[group] += 1
            for slot in range(3):
                lines[pos, slot] = first(hit)
                hit &= hit - np.uint64(1)
            for slot in range(3, length):
                lines[pos, slot] = first(hit)
                hit &= hit - np.uint64(1)
            lines[pos, 16] = length
            lines[pos, 17] = 0
            lines[pos, 18] = col
            lines[pos, 19] = max(5, 32 + options[10] * (data.deg[col] - 2 * length))
            temp.origins[length] = (65536 + length - 1) // length
    peak = 120 // cap
    bound = 120 * left
    start = (bound + count - 1) // count + options[8]
    for idx in range(count):
        shares[idx] = start
        shares[idx + 64] = 0
    total = 0
    for cuts in range(min(options[6] + 1, limit)):
        iterations = options[5] if cuts == 0 else options[9]
        if cuts and options[14] and total + options[14] < bound:
            iterations = options[15]
        for step in range(iterations - 1):
            if cuts == 0 and step == options[16] and step:
                estimate = 0
                for idx in range(count):
                    estimate += max(0, min(peak, shares[idx] + shares[idx + 64]))
                if estimate + options[17] < bound or estimate > bound + options[18]:
                    break
            for idx in range(count):
                value = shares[idx] + shares[idx + 64]
                shares[idx] = min(peak, value)
                shares[idx + 64] = value - shares[idx]
            for pos in range(256, 256 + starts[2]):
                size = np.int32(lines[pos, 16])
                excess = -120
                for slot in range(size):
                    excess += shares[lines[pos, slot]]
                delta = max(-np.int32(lines[pos, 17]), ((excess + size // 2) * temp.origins[size]) >> 16)
                lines[pos, 17] += delta
                for slot in range(size):
                    shares[lines[pos, slot]] -= delta
            for pos in range(starts[0]):
                aa, bb, cc = lines[pos, 0], lines[pos, 1], lines[pos, 2]
                prior = np.int32(lines[pos, 17])
                delta = max(-prior, ((shares[aa] + shares[bb] + shares[cc] + 1) * 21846 >> 16) - 40)
                shares[aa] -= delta
                shares[bb] -= delta
                shares[cc] -= delta
                lines[pos, 17] = prior + delta
            for pos in range(128, 128 + starts[1]):
                aa, bb, cc, dd = lines[pos, 0], lines[pos, 1], lines[pos, 2], lines[pos, 3]
                prior = np.int32(lines[pos, 17])
                delta = max(-prior, (shares[aa] + shares[bb] + shares[cc] + shares[dd] + 2 - 120) >> 2)
                shares[aa] -= delta
                shares[bb] -= delta
                shares[cc] -= delta
                shares[dd] -= delta
                lines[pos, 17] = prior + delta
        for idx in range(count):
            value = shares[idx] + shares[idx + 64]
            shares[idx] = max(0, min(peak, value))
            shares[idx + 64] = value - shares[idx]
        remove = -1
        maximum = -1
        for group in range(2, 0, -1):
            for pos in range(group * 128, group * 128 + starts[group]):
                size = np.int32(lines[pos, 16])
                excess = shares[lines[pos, 0]] + shares[lines[pos, 1]] + shares[lines[pos, 2]] - 120
                for slot in range(3, size):
                    excess += shares[lines[pos, slot]]
                if excess > 0:
                    delta = ((excess + size - 1) * temp.origins[size]) >> 16
                    lines[pos, 17] += delta
                    for slot in range(size):
                        idx = lines[pos, slot]
                        adjust = min(shares[idx], min(excess, delta))
                        shares[idx] -= adjust
                        excess -= adjust
                    if excess > 0:
                        for slot in range(size):
                            idx = lines[pos, slot]
                            adjust = min(shares[idx], excess)
                            shares[idx] -= adjust
                            excess -= adjust
                score = np.int32(lines[pos, 17]) * np.int32(lines[pos, 19])
                if score > maximum:
                    remove, maximum = pos, score
        for pos in range(starts[0]):
            aa, bb, cc = lines[pos, 0], lines[pos, 1], lines[pos, 2]
            excess = shares[aa] + shares[bb] + shares[cc] - 120
            if excess > 0:
                delta = (excess + 2) // 3
                lines[pos, 17] += delta
                shares[aa] -= delta
                second = (excess + 1) // 3
                shares[bb] -= second
                shares[cc] -= excess - delta - second
            score = np.int32(lines[pos, 17]) * np.int32(lines[pos, 19])
            if score > maximum:
                remove, maximum = pos, score
        total = 0
        for idx in range(count):
            total += shares[idx]
        if options[13] and 0 <= bound - total < options[13]:
            total = fill(lines, starts, shares, temp.cols, count, peak, total, bound)
        if total > bound:
            if options[12] > 0:
                spare = total - bound - 1
                if spare > 0:
                    for idx in range(count):
                        if shares[idx] <= min(spare, options[12]):
                            spare -= shares[idx]
                            shares[idx] = 0
                total = bound + spare + 1
            out = stack.done[depth]
            out[0] = 0x21
            out[1] = 120
            pos = 3
            length = 0
            for idx in range(count):
                if shares[idx] > 0:
                    if options[12] and total > bound + shares[idx]:
                        total -= shares[idx]
                        continue
                    pos = put_pair(out, pos, state.odd[idx], shares[idx])
                    length += 1
            out[2] = length
            stack.length[depth] = pos
            for idx in range(cuts):
                stack.children[depth, idx] = temp.path[idx]
            return cuts
        if remove < 0:
            break
        temp.path[cuts] = lines[remove, 18]
        for slot in range(lines[remove, 16]):
            shares[lines[remove, slot]] += lines[remove, 17]
        group = remove // 128
        starts[group] -= 1
        for slot in range(20):
            lines[remove, slot] = lines[128 * group + starts[group], slot]
    return -1


Scratch = namedtuple(
    "Scratch", "planes cols masks hit load costs rows values discount small lines origins price shares path"
)


def workspace(size, height):
    return Scratch(
        np.zeros((6, (size + 63) // 64), np.uint64),
        np.zeros(64, np.int32),
        np.zeros(max(64, height + 1), np.uint64),
        np.zeros(64, np.uint64),
        np.zeros(size, np.int32),
        np.zeros((size, 10), np.int32),
        np.empty(height, np.int32),
        np.empty(size),
        0.68 ** np.arange(height + 1),
        np.zeros((4, 12), np.uint64),
        np.empty((384, 20), np.uint32),
        np.empty(256, np.int32),
        np.empty(256, np.int32),
        np.empty(130, np.int32),
        np.empty(64, np.int32),
    )


@njit(cache=True, inline="always")
def put(out, pos, value):
    while value > 127:
        out[pos] = (value & 127) | 128
        pos += 1
        value >>= 7
    out[pos] = value
    return pos + 1


@register_jitable(cache=True, no_cfunc_wrapper=True)
def thresholds(bits, free, odd, count, planes, maximum):
    for block in range(len(free)):
        once = np.uint64(0)
        twice = np.uint64(0)
        four = np.uint64(0)
        many = np.uint64(0)
        if maximum == 1:
            for idx in range(count):
                places = bits[odd[idx], block]
                twice |= once & places
                once |= places
            planes[1, block] = twice & free[block]
        elif maximum == 2:
            for idx in range(count):
                places = bits[odd[idx], block]
                four |= twice & places
                twice |= once & places
                once |= places
            planes[1, block] = twice & free[block]
            planes[2, block] = four & free[block]
        else:
            for idx in range(count):
                places = bits[odd[idx], block]
                carry = once & places
                once ^= places
                upper = twice & carry
                twice ^= carry
                many |= four & upper
                four ^= upper
            planes[1, block] = (many | four | twice) & free[block]
            planes[2, block] = (many | four | (once & twice)) & free[block]
            planes[3, block] = (many | four) & free[block]
            planes[4, block] = (many | (four & (twice | once))) & free[block]
            planes[5, block] = (many | (four & twice)) & free[block]


@njit(cache=True, inline="always")
def conflicts(data, state, temp, count, denom, target):
    used = 0
    for block in range(len(state.free)):
        mask = temp.planes[denom, block]
        if used + popcount(mask) > 63:
            return -1
        while mask:
            temp.cols[used] = block * 64 + first(mask)
            mask &= mask - np.uint64(1)
            used += 1
    if used == 0 or count == target:
        return used
    for idx in range(count):
        temp.hit[idx] = np.uint64(0)
    for idx in range(used):
        col = temp.cols[idx]
        incidence = np.uint64(0)
        for slot in range(data.deg[col]):
            row = data.checks[col, slot]
            index = state.loc[row]
            if 0 <= index < count:
                incidence |= bit(index)
                temp.hit[index] |= bit(idx)
        temp.masks[idx] = incidence
    return used


@njit(inline="always")
def thin(temp, count, used, denom, target, active):
    bad = bit(used) - np.uint64(1)
    while bad and count > target:
        score = 0
        take = -1
        remaining = active
        while remaining:
            index = first(remaining)
            degree = popcount(temp.hit[index] & bad)
            if degree > score:
                take, score = index, degree
            remaining &= remaining - np.uint64(1)
        active ^= bit(take)
        count -= 1
        changed = temp.hit[take] & bad
        while changed:
            index = first(changed)
            if popcount(temp.masks[index] & active) <= denom:
                bad ^= bit(index)
            changed &= changed - np.uint64(1)
    return active, bad


@register_jitable(cache=True, no_cfunc_wrapper=True)
def grow(data, state, temp, count, left, last):
    span = len(state.free)
    prior = np.uint64(0)
    for block in range(span):
        temp.planes[0, block] = state.free[block]
    for denom in range(1, last + 1):
        for block in range(span):
            temp.planes[denom, block] = np.uint64(0)
        available = (bit(count) - np.uint64(1)) ^ prior
        while available:
            idx = first(available)
            available &= available - np.uint64(1)
            row = state.odd[idx]
            for block in range(span):
                if data.bits[row, block] & temp.planes[denom, block]:
                    break
            else:
                prior |= bit(idx)
                if popcount(prior) > left * denom:
                    return prior, denom
                for block in range(span):
                    mask = data.bits[row, block]
                    if denom >= 3:
                        temp.planes[3, block] |= temp.planes[2, block] & mask
                    if denom >= 2:
                        temp.planes[2, block] |= temp.planes[1, block] & mask
                    temp.planes[1, block] |= temp.planes[0, block] & mask
    return prior, 0


@register_jitable(cache=True, no_cfunc_wrapper=True)
def grow_small(bits, free, odd, planes, count, left, last):
    for block in range(12):
        planes[0, block] = free[block] if block < len(free) else np.uint64(0)
        planes[1, block] = np.uint64(0)
        planes[2, block] = np.uint64(0)
        planes[3, block] = np.uint64(0)
    prior = np.uint64(0)
    for denom in range(1, last + 1):
        available = (bit(count) - np.uint64(1)) ^ prior
        while available:
            idx = first(available)
            available &= available - np.uint64(1)
            row = np.uint32(odd[idx])
            blocked = np.uint64(0)
            for block in range(12):
                blocked |= bits[row, block] & planes[denom, block]
            if blocked:
                continue
            prior |= bit(idx)
            if popcount(prior) > left * denom:
                return prior, denom
            for block in range(12):
                mask = bits[row, block]
                planes[3, block] |= planes[2, block] & mask
                planes[2, block] |= planes[1, block] & mask
                planes[1, block] |= planes[0, block] & mask
    return prior, 0


@njit(cache=True, inline="always")
def pack(data, state, temp, stack, depth, count, left, limit, options):
    maximum = min(options[0], (count - 1) // left)
    fast = options[3]
    best = limit
    chosen = 0
    select = np.uint64(0)
    if fast and maximum > 1:
        if options[5] and len(state.free) <= 12:
            select, chosen = grow_small(data.bits, state.free, state.odd, temp.small, count, left, min(maximum, fast))
        else:
            select, chosen = grow(data, state, temp, count, left, min(maximum, fast))
        if chosen:
            maximum = 0
            best = 0
    cap = max(2, options[7])
    ready = options[5] and maximum >= cap and data.checks.shape[1] <= 16 and depth >= options[11]
    if maximum:
        thresholds(data.bits, state.free, state.odd, count, temp.planes, cap if ready else maximum)
    if ready:
        cuts = dispatch(data, state, temp, stack, depth, count, left, best, options)
        if cuts >= 0:
            return cuts
        if maximum > 2:
            thresholds(data.bits, state.free, state.odd, count, temp.planes, maximum)
    for denom in range(maximum, 0, -1):
        target = left * denom + 1
        used = conflicts(data, state, temp, count, denom, target)
        if used < 0:
            break
        active, bad = thin(temp, count, used, denom, target, bit(count) - np.uint64(1))
        if popcount(bad) < best:
            best = popcount(bad)
            select = active
            chosen = denom
            for idx in range(best):
                stack.children[depth, idx] = temp.cols[first(bad)]
                bad &= bad - np.uint64(1)
            if best <= options[4]:
                break
    if chosen == 0:
        return -1
    out = stack.done[depth]
    length = left * chosen + 1
    pos = 0
    if chosen == 1:
        out[pos] = 0x20
        pos += 1
    else:
        out[pos] = 0x21
        out[pos + 1] = chosen
        pos += 2
    out[pos] = length
    pos += 1
    for idx in range(length):
        row = state.odd[first(select)]
        if chosen > 1:
            pos = put_pair(out, pos, row, 1)
        else:
            pos = put(out, pos, row)
        select &= select - np.uint64(1)
    stack.length[depth] = pos
    return best
