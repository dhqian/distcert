"""Rotating variant of the half-integral packing of the triple-shell search. rotate() makes several attempts that add
the odd halo checks of the packed rows in a cyclic order, each attempt starting at a different member, and moves
weight from a packed row to a pair term where a halo check meets a full qubit. It writes CLOSE_LP when enough terms
are gained, and otherwise may leave a closure of the child that excludes one qubit for a SPLIT_QUBIT."""

import numpy as np
from numba import njit
from ..vec_lanes import folded
from .halo import WORDS, SPAN, key_bit, emit, topoff


@njit(inline="always")
def unique(load, masks, term):
    bits = np.uint64(folded(load, masks, term, SPAN))
    if not bits:
        return -1
    if bits & (bits - np.uint64(1)):
        return -2
    site = -1
    for word in range(WORDS):
        if load[word] & masks[term, word]:
            if site >= 0:
                return -2
            site = word * 64 + key_bit(bits)
    return site


@njit(cache=True, _nrt=False)
def candidates(rows, chosen, size, odd, halo, pool):
    refs, masks, free, full, once, parity, cols_hit, weights, injected, incidence, allowed = halo
    table, initial, starts = pool
    for word in range(WORDS):
        initial[word] = 0
    # Weight that leaves a packed input row is replaced by another term at its contact qubit,
    # so qubits that are full at the start stay full in every attempt.
    for index in range(size):
        row = chosen[index]
        if row < len(rows):
            bits = 0
            for slot in range(size):
                bits ^= incidence[row, odd[slot]]
            parity[index] = bits
        else:
            parity[index] = 0
        for word in range(WORDS):
            initial[word] |= masks[row, word]
    for word in range(WORDS):
        initial[word] &= free[word]
    # Group the terms by member so that each attempt can start at a different member and wrap around.
    # The folded intersection can hide a second contact qubit; unique() checks the actual load.
    for member in range(12):
        starts[member] = member * size
    for index in range(size):
        bits = np.uint64(parity[index])
        while bits:
            member = key_bit(bits)
            bits &= bits - np.uint64(1)
            term = len(masks) - len(refs) + 12 * chosen[index] + member
            hits = np.uint64(folded(initial, masks, term, SPAN))
            table[starts[member], 0] = term
            starts[member] += int(not (hits & (hits - np.uint64(1))))
    count = 0
    for member in range(12):
        stop = starts[member]
        starts[member] = count
        for slot in range(member * size, stop):
            table[count, 0] = table[slot, 0]
            count += 1
    starts[12] = count
    return count


@njit(cache=True, _nrt=False)
def rotate(rows, cols, where, labels, chosen, size, halo, data, offset, marker, odd, pool, options):
    refs, masks, free, full, once, parity, cols_hit, weights, injected, incidence, allowed = halo
    table, initial, starts = pool
    base = len(masks) - len(refs)
    total = candidates(rows, chosen, size, odd, halo, pool)
    end = offset
    marker[0] = -1
    last = options[15]
    grade = 0
    for attempt in range(last + 1):
        if attempt > last:
            break
        for word in range(WORDS):
            full[word] = initial[word]
            once[word] = 0
        for slot in range(size):
            weights[slot] = 2
        count = 0
        gain = 0
        marker[1] = -1
        saved, point, quality = -1, -1, 0
        start = starts[(5 * attempt) % 12]
        for index in range(start, start + total):
            pos = index if index < total else index - total
            term = table[pos, 0]
            site = unique(full, masks, term)
            if site == -2:
                continue
            if site >= 0:
                if end == offset and gain >= 2 and quality < 4:
                    score = 4
                    for entry in range(3):
                        score -= where[cols[site, entry]] >= 0
                    if score > quality and score >= 3:
                        if gain >= 3:
                            saved, point, quality = term, site, score
                        if score > grade or gain >= 3 and score >= grade:
                            marker[3] = site
                            grade = score
                donor = -1
                flag = np.uint64(1) << np.uint64(site & 63)
                for slot in range(size):
                    if chosen[slot] < len(rows) and masks[chosen[slot], site >> 6] & flag:
                        donor = slot
                        break
                if donor < 0 or not weights[donor]:
                    continue
                origin = chosen[donor]
                turn = -1
                for entry in range(3):
                    other = cols[site, entry]
                    if where[other] >= 0:
                        continue
                    bad = np.uint64(0)
                    for word in range(WORDS):
                        extra = masks[other, word] & ~masks[origin, word]
                        bad |= extra & (full[word] | (once[word] & masks[term, word]))
                    if not bad:
                        turn = other
                        break
                if turn < 0:
                    continue
                weights[donor] -= 1
                injected[count] = labels[origin, turn]
                count += 1
                for word in range(WORDS):
                    extra = masks[turn, word] & ~masks[origin, word]
                    shell = masks[term, word]
                    both = (extra | shell) & free[word]
                    full[word] |= both & (once[word] | (extra & shell))
                    once[word] |= both
            else:
                for word in range(WORDS):
                    load = masks[term, word] & free[word]
                    full[word] |= once[word] & load
                    once[word] |= load
            injected[count] = term
            count += 1
            gain += 1
            saved, quality = -1, 0
            if gain == 5:
                marker[0] = -1
                return emit(chosen, weights, size, injected, count, base, data, offset)
        if gain == 4:
            updated = topoff(
                rows, cols, where, labels, chosen, size, halo, data, offset, count, saved < 0 and end == offset, marker
            )
            if updated > offset:
                marker[0] = -1
                return updated
        # Keep the first closure found for the child that excludes a qubit; later attempts
        # return only if they close the node itself.
        if end > offset:
            continue
        marker[2] = gain
        if marker[1] >= 0 or saved >= 0:
            if saved >= 0:
                injected[count] = saved
                count += 1
                if gain == 4:
                    end = emit(chosen, weights, size, injected, count, base, data, offset)
                else:
                    for word in range(WORDS):
                        full[word] |= once[word] & masks[saved, word]
            else:
                point = marker[1]
            if end == offset:
                flag = np.uint64(1) << np.uint64(point & 63)
                free[point >> 6] ^= flag
                full[point >> 6] ^= flag
                end = topoff(rows, cols, where, labels, chosen, size, halo, data, offset, count, False, marker)
                free[point >> 6] ^= flag
            if end > offset:
                marker[0] = point
        if attempt:
            continue
        if gain < 2 or total < 4:
            break
        if gain == 2 and options[9] == 0:
            last = 1
    return end
