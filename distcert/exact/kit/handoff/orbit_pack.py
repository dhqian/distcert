"""Packing closures of the orbit-graph engine on bit-packed free supports.

pack and border choose odd checks with pairwise disjoint free supports, replacing a check that meets the packing by
its sum with a neighbouring check (an extra check of the header). They write CLOSE_PACK when the packing exceeds the
remaining budget, CLOSE_LP when a tight packing can be raised by one (tight), and otherwise return a qubit to branch
on; remember saves a packing that closes the children of that SPLIT_QUBIT, and bases builds the masks of the terms.
"""

import numpy as np
from numba import njit
from .vec512 import folded, insert, clashes


SMALL = (None,) * 16


WIDE = (None,) * 33


@njit(cache=True, inline="always")
def put(out, pos, val):
    while val >= 128:
        out[pos] = val | 128
        pos += 1
        val >>= 7
    out[pos] = val
    return pos + 1


@njit(cache=True, inline="always")
def bit(col):
    return np.uint64(1) << np.uint64(col & 63)


@njit(cache=True, inline="always")
def meets(base, taken, row):
    collision = np.uint64(0)
    if len(taken) == 16:
        return folded(taken, base, row, SMALL) != 0
    elif len(taken) == 33:
        return folded(taken, base, row, WIDE) != 0
    else:
        for word in range(len(taken)):
            collision |= base[row, word] & taken[word]
    return collision != 0


@njit(cache=True, inline="always")
def include(base, taken, free, row):
    if len(taken) == 16:
        insert(taken, base, row, SMALL, free)
    elif len(taken) == 33:
        insert(taken, base, row, WIDE, free)
    else:
        for word in range(len(taken)):
            taken[word] |= base[row, word] & free[word]


@njit(cache=True, inline="always")
def first_touch(row, rows, taken):
    for local in range(1, rows[row, 0] + 1):
        col = rows[row, local]
        if taken[col >> 6] & bit(col):
            return int(col)
    return -1


@njit(cache=True, inline="always")
def reroute(row, col, cols, labels, where, base, taken):
    for slot in range(1, cols[col, 0] + 1):
        other = cols[col, slot]
        if where[other] < 0:
            label = labels[row, other]
            if label >= 0 and not meets(base, taken, label):
                return int(label)
    return -1


@njit(cache=True, _nrt=False)
def tight(out, pos, count, simple, chosen, rows, cols, labels, where, base, taken, free, subs):
    for idx in range(simple):
        row = chosen[idx]
        used = 0
        for off in range(1, rows[row, 0] + 1):
            col = rows[row, off]
            if free[col >> 6] & bit(col) == 0:
                continue
            label = -1
            for slot in range(1, cols[col, 0] + 1):
                other = cols[col, slot]
                if where[other] >= 0:
                    continue
                trial = labels[row, other]
                if trial < 0:
                    continue
                overlap = np.uint64(0)
                if len(taken) == 16:
                    overlap = np.uint64(clashes(taken, base, other, row, SMALL))
                elif len(taken) == 33:
                    overlap = np.uint64(clashes(taken, base, other, row, WIDE))
                else:
                    for word in range(len(taken)):
                        overlap |= base[other, word] & taken[word] & ~base[row, word]
                if not overlap:
                    label = trial
                    break
            if label < 0:
                used = -1
                break
            duplicate = False
            for prev in range(used):
                if subs[prev] == label:
                    duplicate = True
                    break
            if not duplicate:
                subs[used] = label
                used += 1
        if used > 0:
            out[pos] = 0x21
            pos = put(out, pos + 1, used)
            pos = put(out, pos, count + used)
            for slot in range(count):
                pos = put(out, pos, chosen[slot])
                pos = put(out, pos, 1 if slot == idx else used)
            for slot in range(used):
                pos = put(out, pos, subs[slot])
                out[pos] = 1
                pos += 1
            return pos
    return pos


@njit(cache=True, _nrt=False)
def displace(row, col, tables, work, simple):
    rows, cols, labels, base = tables
    odd, where, taken, free, chosen, lost, subs, cost, banned = work
    for test in range(1, cols[col, 0] + 1):
        neighbor = cols[col, test]
        if where[neighbor] >= 0:
            continue
        trial = labels[row, neighbor]
        if trial < 0:
            continue
        clash = -1
        for word in range(len(taken)):
            overlap = taken[word] & base[trial, word]
            if overlap:
                if clash >= 0 or (overlap & (overlap - np.uint64(1))):
                    clash = -1
                    break
                clash = word
        if clash < 0:
            continue
        mask = taken[clash] & base[trial, clash]
        blocker = -1
        for idx in range(simple):
            if base[chosen[idx], clash] & mask:
                blocker = idx
                break
        if blocker < 0:
            continue
        old = chosen[blocker]
        for off in range(1, rows[old, 0] + 1):
            point = rows[old, off]
            if (point >> 6) != clash or not (bit(point) & mask):
                continue
            for slot in range(1, cols[point, 0] + 1):
                other = cols[point, slot]
                if where[other] >= 0:
                    continue
                alt = labels[old, other]
                if alt < 0:
                    continue
                bad = np.uint64(0)
                for word in range(len(taken)):
                    occupied = (taken[word] ^ base[old, word]) | base[trial, word]
                    bad |= occupied & free[word] & base[alt, word]
                if not bad:
                    for word in range(len(taken)):
                        taken[word] ^= base[old, word] & free[word]
                    include(base, taken, free, alt)
                    chosen[blocker] = chosen[simple - 1]
                    chosen[simple - 1] = alt
                    return int(trial), simple - 1
            break
    return -1, simple


@njit(cache=True, _nrt=False)
def pack(out, pos, budget, num, tables, work, binary, exchange):
    rows, cols, labels, base = tables
    odd, where, taken, free, chosen, lost, subs, cost, banned = work
    for word in range(len(taken)):
        taken[word] = 0
    count = 0
    reject = 0
    for idx in range(num):
        row = odd[idx if binary else num - 1 - idx]
        if meets(base, taken, row):
            lost[reject] = row
            reject += 1
        else:
            chosen[count] = row
            count += 1
            if count > budget:
                break
            include(base, taken, free, row)
    simple = count
    pivot = -1
    best = -1
    if count <= budget:
        for idx in range(reject):
            row = lost[reject - 1 - idx if binary else idx]
            col = first_touch(row, rows, taken)
            if exchange is None:
                label = reroute(row, col, cols, labels, where, base, taken)
            else:
                label = row if col < 0 else reroute(row, col, cols, labels, where, base, taken)
                if label < 0 and count < budget:
                    label, simple = displace(row, col, tables, work, simple)
            if label < 0:
                if binary:
                    value = 4 if banned[col] else 0
                    for slot in range(1, cols[col, 0] + 1):
                        value += int(where[cols[col, slot]] >= 0)
                    value = value * 4 + cols[col, 0] * 3
                    if value > best:
                        pivot = col
                        best = value
                elif count + reject - idx <= budget:
                    return pos, -1
                continue
            chosen[count] = label
            count += 1
            if count > budget:
                break
            include(base, taken, free, label)
    if count > budget:
        out[pos] = 0x20
        pos = put(out, pos + 1, count)
        for idx in range(count):
            pos = put(out, pos, chosen[idx])
        return pos, -1
    if count == budget:
        end = tight(out, pos, count, simple, chosen, rows, cols, labels, where, base, taken, free, subs)
        if end > pos:
            return end, -1
    return pos, pivot


@njit(cache=True)
def bases(rows, pairs, size):
    base = np.zeros((len(rows) + len(pairs), max(16, (size + 63) // 64)), np.uint64)
    for idx in range(len(rows)):
        for off in range(1, rows[idx, 0] + 1):
            col = rows[idx, off]
            base[idx, col >> 6] |= bit(col)
    for idx in range(len(pairs)):
        for word in range(base.shape[1]):
            base[len(rows) + idx, word] = base[pairs[idx, 0], word] ^ base[pairs[idx, 1], word]
    return base


@njit(cache=True, _nrt=False)
def exchange(row, col, tables, work, simple):
    rows, cols, labels, base = tables
    odd, where, taken, free, chosen, lost, subs, cost, banned = work
    for test in range(1, cols[col, 0] + 1):
        neighbor = cols[col, test]
        if where[neighbor] >= 0:
            continue
        trial = labels[row, neighbor]
        if trial < 0:
            continue
        probe = np.uint64(folded(taken, base, trial, SMALL))
        if not probe or probe & (probe - np.uint64(1)):
            continue
        for word in range(16):
            if taken[word] & base[trial, word]:
                break
        for index in range(simple):
            old = chosen[index]
            if base[old, word] & probe:
                break
        else:
            continue
        for slot in range(1, rows[old, 0] + 1):
            point = rows[old, slot]
            if point >> 6 == word and bit(point) == probe:
                break
        else:
            continue
        taken[word] ^= probe
        if not folded(taken, base, trial, SMALL):
            for slot in range(1, cols[point, 0] + 1):
                other = cols[point, slot]
                if where[other] >= 0:
                    continue
                alt = labels[old, other]
                if alt < 0 or folded(taken, base, other, SMALL):
                    continue
                bad = np.uint64(0)
                for offset in range(16):
                    bad |= base[alt, offset] & free[offset] & base[trial, offset]
                if not bad:
                    insert(taken, base, alt, SMALL, free)
                    chosen[index] = chosen[simple - 1]
                    chosen[simple - 1] = alt
                    return int(trial), simple - 1
        taken[word] ^= probe
    return -1, simple


@njit(cache=True, _nrt=False)
def border(out, pos, budget, num, tables, work):
    rows, cols, labels, base = tables
    odd, where, taken, free, chosen, lost, subs, cost, banned = work
    for word in range(16):
        taken[word] = 0
    count = 0
    reject = 0
    chosen[budget] = -1
    for idx in range(num):
        row = odd[num - 1 - idx]
        if folded(taken, base, row, SMALL):
            lost[reject] = row
            reject += 1
        else:
            chosen[count] = row
            count += 1
            if count > budget:
                break
            insert(taken, base, row, SMALL, free)
    simple = count
    pivot = -1
    anchor = -1
    best = -1
    if count <= budget:
        for idx in range(reject):
            row = lost[idx]
            col = first_touch(row, rows, taken)
            label = row if col < 0 else -1
            if col >= 0:
                for slot in range(1, cols[col, 0] + 1):
                    other = cols[col, slot]
                    if where[other] < 0:
                        trial = labels[row, other]
                        if trial >= 0 and not folded(taken, base, trial, SMALL):
                            label = trial
                            break
            if label < 0 and 0 < budget - count <= 2:
                label, simple = exchange(row, col, tables, work, simple)
            if label < 0:
                if count + reject - idx <= budget:
                    return pos, -1
                value = 4 if banned[col] else 0
                for slot in range(1, cols[col, 0] + 1):
                    value += int(where[cols[col, slot]] >= 0)
                value = value * 4 + cols[col, 0] * 3
                taken[col >> 6] ^= bit(col)
                if not folded(taken, base, row, SMALL):
                    value += 10
                taken[col >> 6] ^= bit(col)
                if value > best:
                    best = value
                    pivot = col
                    anchor = row
                continue
            chosen[count] = label
            count += 1
            if count > budget:
                break
            insert(taken, base, label, SMALL, free)
    if count > budget:
        out[pos] = 0x20
        pos = put(out, pos + 1, count)
        for idx in range(count):
            pos = put(out, pos, chosen[idx])
        return pos, -1
    if count == budget:
        end = tight(out, pos, count, simple, chosen, rows, cols, labels, where, base, taken, free, subs)
        if end > pos:
            return end, -1
        if pivot >= 0:
            taken[pivot >> 6] ^= bit(pivot)
            if not folded(taken, base, anchor, SMALL):
                chosen[budget] = anchor
            taken[pivot >> 6] ^= bit(pivot)
        return pos, pivot
    return pos, -1


@njit(cache=True, _nrt=False)
def remember(pivot, budget, tables, work, saved, depth):
    rows, cols, labels, base = tables
    odd, where, taken, free, chosen, lost, subs, cost, banned = work
    if chosen[budget] < 0:
        return
    saved[depth, 0] = 1
    for slot in range(budget + 1):
        saved[depth, 3 + slot] = chosen[slot]
    if banned[pivot]:
        return
    word = pivot >> 6
    mask = bit(pivot)
    for slot in range(budget):
        owner = chosen[slot]
        if base[owner, word] & mask:
            break
    else:
        return
    for idx in range(16):
        taken[idx] &= ~base[owner, idx]
    for index in range(1, cols[pivot, 0] + 1):
        other = cols[pivot, index]
        if where[other] < 0 and not folded(taken, base, other, SMALL):
            saved[depth, 0] = 2
            saved[depth, 1] = slot
            saved[depth, 2] = other
            break
