"""Greedy packing closures on qubit bit masks, used by multiwalk. triple() (three mask words) and compact() (any width)
collect odd checks, replacing a check that meets qubits already used up by its sum with an even check (a pair extra
check), so that each free qubit is covered at most D times for a small D. They write CLOSE_PACK or CLOSE_LP when there
are enough terms, and otherwise return a qubit to branch on."""

import numpy as np
from numba import njit, literally
from numba.cpython.unsafe.numbers import trailing_zeros
from .pack_records import raise_one, write_lp


@njit(inline="always")
def population(bits):
    bits -= (bits >> 1) & np.uint64(0x5555555555555555)
    bits = (bits & np.uint64(0x3333333333333333)) + ((bits >> 2) & np.uint64(0x3333333333333333))
    bits = (bits + (bits >> 4)) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return np.int64((bits * np.uint64(0x0101010101010101)) >> 56)


@njit(inline="always")
def bucket(odd, amount, masks, ranked, cap0, cap1, cap2, reverse):
    first = second = third = fourth = np.uint64(0)
    for cursor in range(amount):
        row = odd[amount - 1 - cursor if reverse else cursor]
        cost = population(masks[row, 0] & cap0) + population(masks[row, 1] & cap1) + population(masks[row, 2] & cap2)
        mark = np.uint64(1) << cursor
        first |= mark * np.uint64(cost <= 1)
        second |= mark * np.uint64(cost <= 2)
        third |= mark * np.uint64(cost <= 3)
        fourth |= mark * np.uint64(cost <= 4)
    used = np.uint64(0)
    at = 0
    for layer in (first, second, third, fourth, (np.uint64(1) << amount) - np.uint64(1)):
        bits = layer ^ used
        used = layer
        while bits:
            cursor = np.int64(trailing_zeros(bits))
            ranked[at] = odd[amount - 1 - cursor if reverse else cursor]
            bits &= bits - np.uint64(1)
            at += 1


@njit(cache=True)
def triple(
    odd, loc_odd, amount, budget, columns, pairs, masks, reverse, free, workspace, stream, pos, strategy, grow, ranked
):
    layers, seq, weights, seen, paired = workspace
    full = layers[0]
    free0, free1, free2 = free[0], free[1], free[2]
    low0 = low1 = low2 = np.uint64(0)
    mid0 = mid1 = mid2 = np.uint64(0)
    cap0 = cap1 = cap2 = np.uint64(0)
    count = 0
    conflict, peak = -1, -1
    active = odd
    if amount < 64:
        for part in range(3):
            single = double = many = np.uint64(0)
            for cursor in range(amount):
                bits = masks[odd[cursor], part]
                many |= double & bits
                double |= single & bits
                single |= bits
            full[part] = free[part] & many
        bucket(odd, amount, masks, ranked, full[0], full[1], full[2], False)
        active = ranked
    for denom in range(2, 4):
        if denom == 3:
            if amount < 64:
                bucket(odd, amount, masks, ranked, cap0, cap1, cap2, True)
            mid0, mid1, mid2 = cap0, cap1, cap2
            cap0 = cap1 = cap2 = np.uint64(0)
        target = denom * budget
        for iteration in range(2):
            for cursor in range(amount):
                idx = cursor if denom == 2 or amount < 64 else amount - 1 - cursor
                row = active[idx]
                label = row
                raw0, raw1, raw2 = masks[row, 0], masks[row, 1], masks[row, 2]
                busy0, busy1, busy2 = raw0 & cap0, raw1 & cap1, raw2 & cap2
                if busy0 | busy1 | busy2:
                    if busy0:
                        hit = np.int64(trailing_zeros(busy0))
                        busy0 &= busy0 - np.uint64(1)
                    elif busy1:
                        hit = np.int64(trailing_zeros(busy1)) + 64
                        busy1 &= busy1 - np.uint64(1)
                    else:
                        hit = np.int64(trailing_zeros(busy2)) + 128
                        busy2 &= busy2 - np.uint64(1)
                    col = reverse[hit]
                    blocked = (busy0 & ~paired[col, 0]) | (busy1 & ~paired[col, 1]) | (busy2 & ~paired[col, 2])
                    best = 1 << 30
                    chosen = -1
                    if not blocked:
                        for slot in range(1, columns[col, 0] + 1):
                            other = columns[col, slot]
                            if loc_odd[other] >= 0 or pairs[row, other] < 0:
                                continue
                            diff0 = raw0 ^ masks[other, 0]
                            diff1 = raw1 ^ masks[other, 1]
                            diff2 = raw2 ^ masks[other, 2]
                            if (cap0 & diff0) | (cap1 & diff1) | (cap2 & diff2):
                                continue
                            if denom == 2:
                                near = population(diff0 & low0) + population(diff1 & low1) + population(diff2 & low2)
                            else:
                                near = population(diff0 & mid0) + population(diff1 & mid1) + population(diff2 & mid2)
                            size = population(diff0 & free0) + population(diff1 & free1) + population(diff2 & free2)
                            if 3 * near + size < best:
                                best = 3 * near + size
                                chosen = other
                    if chosen < 0:
                        if conflict == -1:
                            conflict = col
                        single = (busy0 | busy1 | busy2) == 0
                        if iteration and (single or peak < columns[col, 0]):
                            hits = 0
                            for slot in range(1, columns[col, 0] + 1):
                                hits += loc_odd[columns[col, slot]] >= 0
                            value = 8 * int(single) + hits
                            if value > peak:
                                peak = value
                                conflict = col
                        continue
                    label = pairs[row, chosen]
                    raw0 ^= masks[chosen, 0]
                    raw1 ^= masks[chosen, 1]
                    raw2 ^= masks[chosen, 2]
                seq[count] = label
                count += 1
                if count > target:
                    return write_lp(stream, pos, seq, count, denom, weights, 0, -1, True), -1
                raw0 &= free0
                raw1 &= free1
                raw2 &= free2
                if denom == 2:
                    cap0 |= low0 & raw0
                    cap1 |= low1 & raw1
                    cap2 |= low2 & raw2
                else:
                    cap0 |= mid0 & raw0
                    cap1 |= mid1 & raw1
                    cap2 |= mid2 & raw2
                    mid0 |= low0 & raw0
                    mid1 |= low1 & raw1
                    mid2 |= low2 & raw2
                low0 |= raw0
                low1 |= raw1
                low2 |= raw2
        if count == target:
            full[0], full[1], full[2] = cap0, cap1, cap2
            for idx in range(amount):
                seen[odd[idx]] = 0
            extra, boost = raise_one(columns, pairs, loc_odd, masks, reverse, full, seq, count, seen)
            if extra:
                return write_lp(stream, pos, seq, count, denom, weights, extra, boost, False), -1
        if count < target - grow:
            break
    return pos, -1 if count < target - strategy else conflict


@njit(cache=True)
def compact(
    odd,
    loc_odd,
    amount,
    budget,
    columns,
    pairs,
    masks,
    reverse,
    free,
    workspace,
    stream,
    pos,
    denom,
    strategy,
    grow,
    span,
):
    width = literally(span) or len(free)
    layers, seq, weights, seen, paired = workspace
    full = layers[0]
    for part in range(width):
        full[part] = 0
        layers[1, part] = 0
        layers[2, part] = 0
    count = 0
    target = denom * budget
    conflict = -1
    peak = -1
    rounds = denom
    starting = denom
    for iteration in range(denom + 2 if grow else denom):
        if iteration == rounds:
            if count == target:
                for idx in range(amount):
                    seen[odd[idx]] = 0
                extra, boost = raise_one(columns, pairs, loc_odd, masks, reverse, full, seq, count, seen)
                if extra:
                    return write_lp(stream, pos, seq, count, denom, weights, extra, boost, False), -1
            if count < target - grow:
                break
            for part in range(width):
                layers[denom, part] = full[part]
                full[part] = 0
            denom += 1
            target += budget
            rounds += 2
        for cursor in range(amount):
            idx = cursor if denom == starting else amount - 1 - cursor
            row = odd[idx]
            label = row
            used = len(pairs)
            hit = -1
            for part in range(width):
                bits = full[part] & masks[row, part]
                if bits:
                    hit = part * 64 + trailing_zeros(bits)
                    break
            if hit >= 0:
                col = reverse[hit]
                clash = np.uint64(0)
                impossible = np.uint64(0)
                for part in range(width):
                    raw = full[part] & masks[row, part]
                    if part == (hit >> 6):
                        raw &= raw - np.uint64(1)
                    clash |= raw
                    impossible |= raw & ~paired[col, part]
                last = 0 if impossible else columns[col, 0]
                best = 1 << 30
                for slot in range(1, last + 1):
                    other = columns[col, slot]
                    if loc_odd[other] >= 0 or pairs[row, other] < 0:
                        continue
                    busy = np.uint64(0)
                    for part in range(width):
                        busy |= full[part] & (masks[row, part] ^ masks[other, part])
                    if busy == 0:
                        if not grow:
                            used = other
                            label = pairs[row, other]
                            break
                        score = 0
                        for part in range(width):
                            raw = free[part] & (masks[row, part] ^ masks[other, part])
                            score += 3 * population(raw & layers[denom - 1, part]) + population(raw)
                        if score < best:
                            best = score
                            used = other
                            label = pairs[row, other]
                if used == len(pairs):
                    if conflict == -1:
                        conflict = col
                    if iteration == rounds - 1:
                        hits = 0
                        for slot in range(1, columns[col, 0] + 1):
                            hits += loc_odd[columns[col, slot]] >= 0
                        value = 8 * int(clash == 0) + hits
                        if value > peak:
                            peak = value
                            conflict = col
                    continue
            seq[count] = label
            count += 1
            if count > target:
                return write_lp(stream, pos, seq, count, denom, weights, 0, -1, True), -1
            for part in range(width):
                bits = (masks[row, part] ^ masks[used, part]) & free[part]
                if denom == 1:
                    full[part] |= bits
                else:
                    full[part] |= layers[denom - 1, part] & bits
                    if denom >= 4:
                        layers[3, part] |= layers[2, part] & bits
                    if denom >= 3:
                        layers[2, part] |= layers[1, part] & bits
                    layers[1, part] |= bits
    if count == target and (denom != starting or not grow):
        for idx in range(amount):
            seen[odd[idx]] = 0
        extra, boost = raise_one(columns, pairs, loc_odd, masks, reverse, full, seq, count, seen)
        if extra:
            return write_lp(stream, pos, seq, count, denom, weights, extra, boost, False), -1
    if count < target - strategy:
        conflict = -1
    return pos, conflict
