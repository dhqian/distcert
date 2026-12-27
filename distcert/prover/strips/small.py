"""Packing closures of the strip search on row masks that span at most four 64-bit words along the strip order.
small_pack() collects odd checks, their sums with even checks (pair extra checks) and unhit regions, first disjoint and
then with D = 2, and writes CLOSE_PACK or CLOSE_LP; lift() and release() try to turn a packing of exactly 2b terms
with D = 2 into a CLOSE_LP that closes the node."""

import numpy as np
from numba import njit
from numba.cpython.unsafe.numbers import trailing_zeros
from ..front.sparse.kernels import leading_zeros
from .load import certificate, emit


def compact(graph, axis):
    _, _, cp, ci, _, _, _, _, pairs, masks, lo, end, *_ = graph
    if not len(pairs) or np.max(end - lo, initial=0) > 4:
        return None
    padded = np.pad(masks, ((0, 0), (0, 1)))
    local = padded[np.arange(len(lo))[:, None], lo[:, None] + np.arange(4)]
    offsets = np.zeros(len(axis) + 1, np.int32)
    cols = []
    for index, col in enumerate(axis):
        cols.extend(ci[cp[col] : cp[col + 1]])
        offsets[index + 1] = len(cols)
    cols = np.array(cols, np.int32)
    first, last = shared_rows(offsets, cols, masks)
    return local, offsets, cols, first, last


@njit(cache=True)
def shared_rows(offsets, cols, masks):
    entries = np.empty((len(offsets) - 1, 257), np.int32)
    neighbors = np.empty(len(cols) * 32, np.int32)
    ptr = 0
    for left in range(len(entries)):
        for delta in range(256):
            entries[left, delta] = ptr
            right = left + delta
            if right >= len(entries):
                continue
            for idx in range(offsets[left], offsets[left + 1]):
                other = cols[idx]
                if masks[other, right // 64] & (np.uint64(1) << np.uint64(right % 64)):
                    neighbors[ptr] = other
                    ptr += 1
        entries[left, 256] = ptr
    return entries, neighbors[:ptr]


@njit(inline="always")
def conflict(row, full, masks, lo):
    base = lo[row]
    return (
        (full[base] & masks[row, 0])
        | (full[base + 1] & masks[row, 1])
        | (full[base + 2] & masks[row, 2])
        | (full[base + 3] & masks[row, 3])
    )


@njit(inline="always")
def fit(row, full, masks, lo, entries, neighbors, pairs, oddpos):
    base = lo[row]
    low = full[base] & masks[row, 0]
    middle = full[base + 1] & masks[row, 1]
    upper = full[base + 2] & masks[row, 2]
    high = full[base + 3] & masks[row, 3]
    if not (low | middle | upper | high):
        return row
    if low:
        col = 64 * base + np.int64(trailing_zeros(low))
    elif middle:
        col = 64 * (base + 1) + np.int64(trailing_zeros(middle))
    elif upper:
        col = 64 * (base + 2) + np.int64(trailing_zeros(upper))
    else:
        col = 64 * (base + 3) + np.int64(trailing_zeros(high))
    if high:
        right = 64 * base + 255 - leading_zeros(high)
    elif upper:
        right = 64 * base + 191 - leading_zeros(upper)
    elif middle:
        right = 64 * base + 127 - leading_zeros(middle)
    else:
        right = 64 * base + 63 - leading_zeros(low)
    delta = right - col
    for step in range(entries[col, delta], entries[col, delta + 1]):
        other = neighbors[step]
        if oddpos[other] < 0:
            pair = pairs[row, other]
            if pair >= 0 and not conflict(pair, full, masks, lo):
                return pair
    return -1


@njit(inline="always")
def occupy(row, full, first, free, masks, lo, mode):
    base = lo[row]
    for idx in range(4):
        word = base + idx
        bits = masks[row, idx] & free[word]
        if mode:
            full[word] |= first[word] & bits
            first[word] |= bits
        else:
            full[word] |= bits


@njit(cache=True, _nrt=False)
def release(taken, num, full, lo, masks, cp, ci, pairs, odd, oddpos, count, mult, out, ptr, spare, entries, neighbors):
    blocked, sources, targets, delta = spare
    for word in range(len(full)):
        blocked[word] = full[word]
    for idx in range(num):
        center = taken[idx]
        if center >= len(oddpos):
            continue
        start = lo[center]
        for off in range(4):
            word = start + off
            active = blocked[word] & masks[center, off]
            while active:
                col = 64 * word + np.int64(trailing_zeros(active))
                bit = active & (-active)
                active ^= bit
                for pos in range(cp[col], cp[col + 1]):
                    other = ci[pos]
                    if oddpos[other] >= 0:
                        continue
                    pair = pairs[center, other]
                    if pair < 0:
                        continue
                    allowed = True
                    for step in range(4):
                        here = lo[other] + step
                        hits = full[here] & masks[other, step]
                        if start <= here < start + 4:
                            hits &= ~masks[center, here - start]
                        if hits:
                            allowed = False
                            break
                    if allowed:
                        sources[col] = center
                        targets[col] = pair
                        blocked[word] ^= bit
                        break
    for idx in range(count):
        new = fit(odd[idx], blocked, masks, lo, entries, neighbors, pairs, oddpos)
        if new < 0:
            continue
        size = 0
        for off in range(4):
            word = lo[new] + off
            active = full[word] & masks[new, off]
            while active:
                col = 64 * word + np.int64(trailing_zeros(active))
                active &= active - np.uint64(1)
                if size == 32:
                    return ptr
                delta[size] = sources[col]
                taken[num + size] = targets[col]
                size += 1
        taken[num + size] = new
        scale = size + 1
        unique = 0
        for step in range(num + size + 1):
            row = taken[step]
            if mult[row] == 0:
                taken[unique] = row
                unique += 1
            mult[row] += scale if step < num else 1
        for step in range(size):
            mult[delta[step]] -= 1
        out[ptr] = 0x21
        ptr = emit(out, ptr + 1, 2 * scale)
        ptr = emit(out, ptr, unique)
        for step in range(unique):
            row = taken[step]
            ptr = emit(out, ptr, row)
            ptr = emit(out, ptr, mult[row])
            mult[row] = 0
        return ptr
    return ptr


@njit(cache=True, _nrt=False)
def lift(taken, num, full, lo, masks, cp, ci, pairs, oddpos, mult, out, ptr):
    for idx in range(num):
        center = taken[idx]
        if center >= len(oddpos):
            continue
        start = lo[center]
        size = 0
        success = True
        for off in range(4):
            active = full[start + off] & masks[center, off]
            while active:
                col = 64 * (start + off) + np.int64(trailing_zeros(active))
                active &= active - np.uint64(1)
                found = -1
                for pos in range(cp[col], cp[col + 1]):
                    other = ci[pos]
                    if oddpos[other] >= 0:
                        continue
                    pair = pairs[center, other]
                    if pair < 0:
                        continue
                    allowed = True
                    for step in range(4):
                        word = lo[other] + step
                        both = full[word] & masks[other, step]
                        if start <= word < start + 4:
                            both &= ~masks[center, word - start]
                        if both:
                            allowed = False
                            break
                    if allowed:
                        found = pair
                        break
                if found < 0 or size >= 32:
                    success = False
                    break
                taken[num + size] = found
                size += 1
            if not success:
                break
        if not success:
            continue
        scale = size + 1
        unique = 0
        for step in range(num + size):
            row = taken[step]
            if not mult[row]:
                taken[unique] = row
                unique += 1
            mult[row] += scale if step < num else 1
        mult[center] += 1 - size
        out[ptr] = 0x21
        ptr = emit(out, ptr + 1, 2 * scale)
        ptr = emit(out, ptr, unique)
        for step in range(unique):
            row = taken[step]
            ptr = emit(out, ptr, row)
            ptr = emit(out, ptr, mult[row])
            mult[row] = 0
        return ptr
    return ptr


@njit(inline="always")
def pop(bits):
    total = 0
    while bits:
        bits &= bits - np.uint64(1)
        total += 1
    return total


@njit(cache=True, _nrt=False)
def reorder(odd, rows, marks, count, masks, lo, free, shift):
    bins = np.uint64(0)
    for idx in range(count):
        row = odd[idx]
        value = 0
        for off in range(4):
            word = lo[row] + off
            value += pop(masks[row, off] & free[word])
        mark = 8 * min(max(0, value - shift), 7)
        marks[idx] = mark
        bins += np.uint64(1) << np.uint64(mark)
    bins *= np.uint64(0x0101010101010101)
    for idx in range(count):
        mark = np.uint64(marks[idx])
        bins -= np.uint64(1) << mark
        rows[count - 1 - np.int64((bins >> mark) & np.uint64(255))] = odd[idx]


@njit(inline="always")
def small_pack(graph, local, scratch, budget, count, out, ptr, stats, params):
    masks, cp, ci, entries, neighbors = local
    pairs = graph[8]
    lo = graph[10]
    regions = graph[16]
    odd, oddpos, free, chosen, taken, first, full, mult, spare, rows, marks, again = scratch
    if count + len(regions) <= budget:
        stats[8] = -1000
        return ptr
    if params[14] and count < 256:
        reorder(odd, rows, marks, count, masks, lo, free, params[14] - 1)
        odd = rows
    num = 0
    previous = 0
    for mode in range(2):
        if mode and params[9]:
            for word in range(len(first)):
                first[word] = full[word]
        else:
            num = 0
            first[:] = 0
        full[:] = 0
        target = budget * (mode + 1)
        for repeat in range(1 + mode):
            if repeat and params[15] == 2:
                break
            forward = params[10] & (1 << (mode + repeat))
            for off in range(previous if repeat and params[15] else count):
                idx = off if forward else count - off - 1
                raw = again[previous - off - 1] if repeat and params[15] else odd[idx]
                row = fit(raw, full, masks, lo, entries, neighbors, pairs, oddpos)
                if row < 0:
                    continue
                if params[11] and not conflict(row, free, masks, lo):
                    out[ptr] = 0x10
                    stats[6] += 1
                    return emit(out, ptr + 1, row)
                taken[num] = row
                num += 1
                if mode and not repeat and params[15] == 1:
                    again[previous] = raw
                    previous += 1
                if num > target:
                    stats[2 + mode] += 1
                    return certificate(taken, num, mode != 0, mult, out, ptr)
                occupy(row, full, first, free, masks, lo, mode)
            for row in regions:
                if conflict(row, chosen, masks, lo) or conflict(row, full, masks, lo):
                    continue
                taken[num] = row
                num += 1
                if num > target:
                    stats[2 + mode] += 1
                    return certificate(taken, num, mode != 0, mult, out, ptr)
                occupy(row, full, first, free, masks, lo, mode)
        stats[8] = num - target
        if num < budget - params[0]:
            break
    if params[12] and num == 2 * budget:
        if params[13] == 1:
            moved = ptr
        else:
            moved = lift(taken, num, full, lo, masks, cp, ci, pairs, oddpos, mult, out, ptr)
        if moved == ptr and params[13]:
            moved = release(
                taken,
                num,
                full,
                lo,
                masks,
                cp,
                ci,
                pairs,
                odd,
                oddpos,
                count,
                mult,
                out,
                ptr,
                spare,
                entries,
                neighbors,
            )
        if moved != ptr:
            stats[7] += 1
            return moved
    return ptr
