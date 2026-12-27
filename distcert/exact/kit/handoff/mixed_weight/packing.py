"""Packing closures and record writers for mixed_weight.search.

attempt() collects odd terms with pairwise disjoint free supports (odd checks, sums of an odd and an even check that
share a qubit, and shells) and returns a CLOSE_PACK or CLOSE_LP record when they exceed the remaining budget.
Supports are packed bit masks; the 12- and 20-word cases use the intrinsics of common.mixed_weight_vectors.
"""

import numpy as np
from numba import njit
from .....common.mixed_weight_vectors import disjoint, disjoint_pair, occupy, occupy_pair, trailing, intersection
from .....common.mixed_weight_vectors import (
    wide_disjoint,
    wide_disjoint_pair,
    wide_occupy,
    wide_occupy_pair,
    wide_intersection,
)


PACK = -1
EMPTY_CHECK = -2
NO_RECORD = 0


@njit(inline="always")
def short_id(output, cursor, value):
    output[cursor] = value | ((value >= 128) << 7)
    output[cursor + 1] = value >> 7
    return cursor + 1 + (value >= 128)


@njit(inline="always")
def put(output, cursor, value):
    while value >= 16384:
        output[cursor] = 128 | (value & 127)
        cursor += 1
        value >>= 7
    return short_id(output, cursor, value)


@njit(inline="always")
def fits(load, masks, check, width):
    if width == 12:
        return disjoint(load, load, masks, check, check)
    if width == 20:
        return wide_disjoint(load, load, masks, check, check)
    overlap = np.uint64(0)
    for word in range(width):
        overlap |= load[word] & masks[check, word]
    return overlap == 0


@njit(inline="always")
def fits_xor(load, masks, check, other, width):
    if width == 12:
        return disjoint_pair(load, load, masks, check, other)
    if width == 20:
        return wide_disjoint_pair(load, load, masks, check, other)
    overlap = np.uint64(0)
    for word in range(width):
        overlap |= load[word] & (masks[check, word] ^ masks[other, word])
    return overlap == 0


@njit(inline="always")
def mark_xor(load, free, masks, check, other, width):
    if width == 12:
        occupy_pair(load, free, masks, check, other)
        return
    if width == 20:
        wide_occupy_pair(load, free, masks, check, other)
        return
    for word in range(width):
        load[word] ^= free[word] & (masks[check, word] ^ masks[other, word])


@njit(inline="always")
def mark(load, free, masks, check, width):
    if width == 12:
        occupy(load, free, masks, check, check)
        return
    if width == 20:
        wide_occupy(load, free, masks, check, check)
        return
    for word in range(width):
        load[word] ^= free[word] & masks[check, word]


@njit(inline="always")
def has(words, bit):
    return (words[bit >> 6] >> (bit & 63)) & np.uint64(1) != 0


@njit(inline="always")
def pack_record(output, cursor, chosen, filled, shell):
    output[cursor] = 32
    if shell[2] + len(shell[0]) <= 16384 and filled < 128:
        output[cursor + 1] = filled
        cursor += 2
        for pos in range(filled):
            cursor = short_id(output, cursor, chosen[pos])
    else:
        cursor = put(output, cursor + 1, filled)
        for pos in range(filled):
            cursor = put(output, cursor, chosen[pos])
    return cursor


@njit(inline="always")
def lift_record(output, cursor, chosen, filled, center, labels, degree, shell):
    output[cursor] = 33
    if shell[2] + len(shell[0]) <= 16384 and degree + filled < 128:
        output[cursor + 1] = degree
        output[cursor + 2] = degree + filled
        cursor += 3
        for pos in range(filled):
            cursor = short_id(output, cursor, chosen[pos])
            output[cursor] = 1 if pos == center else degree
            cursor += 1
        for pos in range(degree):
            cursor = short_id(output, cursor, labels[pos])
            output[cursor] = 1
            cursor += 1
        return cursor
    cursor = put(output, cursor + 1, degree)
    cursor = put(output, cursor, degree + filled)
    for pos in range(filled):
        cursor = put(output, cursor, chosen[pos])
        cursor = put(output, cursor, 1 if pos == center else degree)
    for pos in range(degree):
        cursor = put(output, cursor, labels[pos])
        output[cursor] = 1
        cursor += 1
    return cursor


@njit(inline="always")
def alternate(bit, check, columns, parity, pairs, load, masks, width):
    result = -1
    for which in range(1, columns[bit, 0] + 1):
        other = columns[bit, which]
        if parity[other] < 0 and pairs[check, other] and fits_xor(load, masks, check, other, width):
            result = other
            break
    return result


@njit(inline="always")
def exchange(bit, check, data, active, work, originals, filled, width):
    rows, columns, masks, pairs = data
    odd, parity, free, fixed = active
    load, chosen, lost, variants = work
    result = False
    for pos in range(originals):
        owner = chosen[pos]
        if not has(masks[owner], bit):
            continue
        mark(load, free, masks, owner, width)
        for which in range(1, columns[bit, 0] + 1):
            other = columns[bit, which]
            if parity[other] >= 0 or not pairs[owner, other] or not fits_xor(load, masks, owner, other, width):
                continue
            mark_xor(load, free, masks, owner, other, width)
            label = check
            for index in range(1, rows[check, 0] + 1):
                hit = rows[check, index]
                if has(load, hit):
                    neighbor = alternate(hit, check, columns, parity, pairs, load, masks, width)
                    if neighbor < 0:
                        label = -1
                    else:
                        label = pairs[check, neighbor]
                        mark_xor(load, free, masks, check, neighbor, width)
                    break
            if label >= 0:
                if label == check:
                    mark(load, free, masks, check, width)
                chosen[pos] = chosen[originals - 1]
                chosen[originals - 1] = pairs[owner, other]
                chosen[filled] = label
                result = True
                break
            mark_xor(load, free, masks, owner, other, width)
        if not result:
            mark(load, free, masks, owner, width)
        break
    return result


@njit(cache=True, _nrt=False)
def attempt(data, active, work, number, budget, compact, config, shell):
    """Try to close the current node with odd terms whose free supports are pairwise disjoint.

    Returns (record, argument, filled, reason). record is PACK (CLOSE_PACK on the first `filled` terms of work[1]),
    EMPTY_CHECK (argument is an odd check without free qubits, which SPLIT_CHECK closes), a positive D (CLOSE_LP
    with denominator D: the term at position `argument` of work[1] gets weight 1, the other packed terms weight D,
    and the D terms in work[3] weight 1), or NO_RECORD, in which case argument is a qubit proposed for SPLIT_QUBIT,
    or -1. reason indexes the statistics counters; for reason 22 the qubit is the only free qubit shared by the
    packing and the shell term work[1][filled], so excluding it gives a CLOSE_PACK with filled + 1 terms.
    """
    rows, columns, masks, pairs = data
    odd, parity, free, fixed = active
    load, chosen, lost, variants = work
    width = len(compact) if compact is not None else len(free)
    for word in range(width):
        load[word] = 0
    failed = 0
    filled = 0
    for pos in range(number):
        check = odd[pos]
        if fits(load, masks, check, width):
            chosen[filled] = check
            filled += 1
            if filled > budget:
                return PACK, -1, filled, 1
            mark(load, free, masks, check, width)
        else:
            lost[failed] = check
            failed += 1

    originals = filled
    best_bit, best_score = -1, 0
    for pos in range(failed):
        check = lost[pos]
        if config[11] and fits(load, masks, check, width):
            chosen[filled] = check
            filled += 1
            if filled > budget:
                return PACK, -1, filled, 2
            mark(load, free, masks, check, width)
            continue
        for index in range(1, rows[check, 0] + 1):
            bit = rows[check, index]
            if not has(load, bit):
                continue
            other = alternate(bit, check, columns, parity, pairs, load, masks, width)
            if other >= 0:
                chosen[filled] = pairs[check, other]
                filled += 1
                if filled > budget:
                    return PACK, -1, filled, 2
                mark_xor(load, free, masks, check, other, width)
            elif (
                config[11]
                and filled < budget + config[11] - 1
                and exchange(bit, check, data, active, work, originals, filled, width)
            ):
                originals -= 1
                filled += 1
                if filled > budget:
                    return PACK, -1, filled, 2
            else:
                score = 0
                for which in range(1, columns[bit, 0] + 1):
                    score += parity[columns[bit, which]] >= 0
                if score > best_score:
                    best_bit, best_score = bit, score
            break

    shell_masks, sources, offset = shell
    if offset and filled >= budget - config[9] and (filled < budget or budget <= config[10]):
        quota = sources.shape[1]
        for pos in range(originals):
            check = chosen[pos]
            for candidate in range(quota):
                slot = quota * check + candidate
                if not fits(load, shell_masks, slot, width):
                    continue
                sign = True
                for stage in range(2, sources[check, candidate, 0] + 1):
                    sign ^= parity[sources[check, candidate, stage]] >= 0
                if sign:
                    chosen[filled] = offset + slot
                    filled += 1
                    if filled > budget:
                        return PACK, -1, filled, 21
                    mark(load, free, shell_masks, slot, width)
    if filled == budget and config[1]:
        for center in range(originals):
            check = chosen[center]
            mark(load, free, masks, check, width)
            degree = 0
            for index in range(1, rows[check, 0] + 1):
                bit = rows[check, index]
                if fixed[bit]:
                    continue
                other = alternate(bit, check, columns, parity, pairs, load, masks, width)
                if other < 0:
                    degree = -1
                    break
                label = pairs[check, other]
                seen = False
                for prior in range(degree):
                    if variants[prior] == label:
                        seen = True
                        break
                if not seen:
                    variants[degree] = label
                    degree += 1
            if degree > 0:
                return degree, center, filled, 3
            if degree == 0:
                return EMPTY_CHECK, check, filled, 4
            mark(load, free, masks, check, width)

    if offset and filled == budget and config[14] and (best_bit < 0 or config[14] > 1):
        quota = sources.shape[1]
        for pos in range(originals):
            check = chosen[pos]
            for candidate in range(quota):
                slot = quota * check + candidate
                at = -1
                value = np.uint64(0)
                if width == 12:
                    mask = intersection(load, load, shell_masks, slot, slot)
                    if mask == 0 or mask & (mask - np.uint64(1)):
                        continue
                if width == 20:
                    mask = wide_intersection(load, load, shell_masks, slot, slot)
                    if mask == 0 or mask & (mask - np.uint64(1)):
                        continue
                for word in range(width):
                    shared = shell_masks[slot, word] & load[word]
                    if shared:
                        if at >= 0 or shared & (shared - np.uint64(1)):
                            at = -1
                            break
                        at = 64 * word
                        value = shared
                if at < 0:
                    continue
                sign = True
                for stage in range(2, sources[check, candidate, 0] + 1):
                    sign ^= parity[sources[check, candidate, stage]] >= 0
                if sign:
                    label = offset + slot
                    duplicate = False
                    for prior in range(originals, filled):
                        if chosen[prior] == label:
                            duplicate = True
                    if not duplicate:
                        chosen[filled] = label
                        pivot = at + trailing(value)
                        if config[14] >= 3:
                            for owner in range(originals):
                                direct = chosen[owner]
                                if not has(masks[direct], pivot):
                                    continue
                                mark(load, free, masks, direct, width)
                                other = alternate(pivot, direct, columns, parity, pairs, load, masks, width)
                                if other >= 0:
                                    variants[0] = label
                                    variants[1] = pairs[direct, other]
                                    return 2, owner, filled, 23
                                break
                        return NO_RECORD, pivot, filled, 22
    return NO_RECORD, best_bit, filled, 0
