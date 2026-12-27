"""Packing closure of orbit_tree for components of at most 1024 qubits (16 mask words). border() chooses odd checks
with pairwise disjoint free qubits and replaces a check that meets them by its sum with an even check (a pair extra
check), possibly after exchanging one chosen check the same way; it writes CLOSE_PACK when the packing exceeds the
budget, tries orbit_pack.tight when it reaches the budget, and otherwise returns a qubit to branch on. remember()
saves such a packing so that the children of the following SPLIT_QUBIT can be closed by CLOSE_PACK directly."""

import numpy as np
from numba import njit
from .vec_lanes import folded, insert
from .orbit_pack import bit, put, SMALL, tight, first_touch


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
