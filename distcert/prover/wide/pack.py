"""Packing closures of the wide search. pack() packs odd checks greedily, replacing a check that collides at one qubit
by its sum with an even row through that qubit, and writes CLOSE_PACK when more terms than the budget fit. Otherwise
it adds star checks, with half weights (stars_bound, D = 2) when at most two terms are missing and with third weights
(wide.thirds, D = 3) when more are missing; with no term missing, lift() can also spread one packed check over pair
sums. If no closure is found it may return a qubit to branch on."""

import numpy as np
from numba import njit
from .terms import put
from .thirds import thirds, scale_up
from .blocks import collect


@njit(cache=True, inline="always")
def bitmask(bit):
    return np.uint64(1) << np.uint64(bit & 63)


@njit(cache=True, inline="always")
def pair(height, cols, bit, row, other):
    return (
        height
        + 3 * bit
        + int(cols[bit, 0] != row and cols[bit, 0] != other) * 2
        + int(cols[bit, 1] != row and cols[bit, 1] != other)
    )


@njit(cache=True, _nrt=False)
def greedy(rows, sizes, cols, degrees, flags, odd, qty, budget, state, marked, packed, rejected, repair):
    used = 0
    lost = 0
    for pos in range(qty):
        row = odd[pos]
        shared = -1
        for slot in range(sizes[row]):
            bit = rows[row, slot]
            if marked[bit]:
                shared = bit
                break
        if shared >= 0:
            rejected[lost, 0] = row
            rejected[lost, 1] = shared
            lost += 1
            continue
        packed[used, 0] = row
        packed[used, 1] = -1
        packed[used, 2] = row
        used += 1
        if used > budget:
            return used, lost
        for slot in range(sizes[row]):
            bit = rows[row, slot]
            marked[bit] = state[bit] == 0
    if repair:
        for pos in range(lost):
            row = rejected[pos, 0]
            shared = rejected[pos, 1]
            valid = True
            for bit in rows[row]:
                if marked[bit] and bit != shared:
                    valid = False
                    break
            if not valid:
                continue
            for other in cols[shared]:
                if flags[other] >= 0:
                    continue
                valid = True
                for bit in rows[other]:
                    if marked[bit] and bit != shared:
                        valid = False
                        break
                if not valid:
                    continue
                packed[used, 0] = row
                packed[used, 1] = other
                packed[used, 2] = pair(len(rows), cols, shared, row, other)
                used += 1
                if used > budget:
                    return used, lost
                for bit in rows[row]:
                    marked[bit] = state[bit] == 0
                for bit in rows[other]:
                    marked[bit] = state[bit] == 0
                rejected[pos, 1] = -1
                break
    return used, lost


@njit(cache=True, _nrt=False)
def lift(rows, cols, flags, used, packed, state, marked, buf, cursor, temp, wire):
    for pos in range(used):
        if packed[pos, 1] >= 0:
            continue
        center = packed[pos, 0]
        total = 0
        valid = True
        for bit in rows[center]:
            if state[bit]:
                continue
            found = False
            for other in cols[bit]:
                if flags[other] >= 0:
                    continue
                found = True
                for target in rows[other]:
                    if marked[target] and target != bit:
                        found = False
                        break
                if found:
                    temp[total] = pair(len(rows), cols, bit, center, other)
                    total += 1
                    break
            if not found:
                valid = False
                break
        if valid:
            if not total:
                buf[cursor] = 16
                return put(buf, cursor + 1, center)
            buf[cursor] = 33
            buf[cursor + 1] = total
            cursor = put(buf, cursor + 2, total + used)
            for index in range(used):
                cursor = put(buf, cursor, wire[packed[index, 2]])
                buf[cursor] = 1 if index == pos else total
                cursor += 1
            for index in range(total):
                cursor = put(buf, cursor, wire[temp[index]])
                buf[cursor] = 1
                cursor += 1
            return cursor
    return cursor


@njit(cache=True, _nrt=False)
def write_half(buf, cursor, packed, weights, used, extras, count, wire):
    buf[cursor] = 33
    buf[cursor + 1] = 2
    unique = count
    for pos in range(count):
        if extras[pos] > 0:
            for other in range(pos):
                if abs(extras[other]) == extras[pos]:
                    extras[other] = -extras[other]
                    extras[pos] = 0
                    unique -= 1
                    break
    size = unique
    for pos in range(used):
        size += int(weights[pos] > 0)
    cursor = put(buf, cursor + 2, size)
    for pos in range(used):
        if weights[pos]:
            cursor = put(buf, cursor, wire[packed[pos, 2]])
            buf[cursor] = weights[pos]
            cursor += 1
    for pos in range(count):
        if extras[pos]:
            cursor = put(buf, cursor, wire[abs(extras[pos])])
            buf[cursor] = 1 if extras[pos] > 0 else 2
            cursor += 1
    return cursor


@njit(cache=True, _nrt=False)
def lend(rows, cols, flags, packed, weights, used, extras, count, once, twice, state, shell, scratch, conflicts, limit):
    num = collect(twice, shell, conflicts, limit)
    if num > limit:
        return -1
    if num == 0:
        return count
    success = True
    done = 0
    for slot in range(num):
        bit = conflicts[slot]
        donor = -1
        for row in cols[bit]:
            if flags[row] >= 0:
                for pos in range(used):
                    if packed[pos, 0] == row and packed[pos, 1] < 0 and weights[pos]:
                        donor = pos
                        break
                if donor >= 0:
                    break
        if donor < 0:
            success = False
            break
        success = False
        for option in range(3):
            other = cols[bit, option]
            if flags[other] >= 0:
                continue
            success = True
            for target in rows[other]:
                if target == bit or state[target]:
                    continue
                index = target >> 6
                if bitmask(target) & (twice[index] | (once[index] & shell[index])):
                    success = False
                    break
            if success:
                for target in rows[other]:
                    if target != bit and not state[target]:
                        index = target >> 6
                        mask = bitmask(target)
                        twice[index] |= once[index] & mask
                        once[index] |= mask
                weights[donor] -= 1
                scratch[done, 0] = donor
                scratch[done, 1] = other
                extras[count + done] = pair(len(rows), cols, bit, packed[donor, 0], other)
                done += 1
                break
        if not success:
            break
    if success:
        return count + done
    for slot in range(done - 1, -1, -1):
        weights[scratch[slot, 0]] += 1
        other = scratch[slot, 1]
        bit = conflicts[slot]
        for target in rows[other]:
            if target != bit and not state[target]:
                index = target >> 6
                mask = bitmask(target)
                once[index] ^= mask & ~twice[index]
                twice[index] &= ~mask
    return -1


@njit(cache=True, _nrt=False)
def stars_bound(rows, cols, flags, packed, used, gap, state, free, layout, space, buf, cursor, stats, options):
    masks, source, use, wire, assigned = layout
    once, twice, valid, weights, extras, scratch, conflicts, full, priority = space
    height = len(rows)
    forms = len(masks) // height - 1
    base = height + 3 * len(cols)
    for word in range(len(twice)):
        twice[word] = np.uint64(0)
    for pos in range(used):
        center = packed[pos, 0]
        other = packed[pos, 1]
        weights[pos] = 2
        for word in range(len(twice)):
            twice[word] |= masks[center, word]
        if other >= 0:
            for word in range(len(twice)):
                twice[word] |= masks[other, word]
        choices = (1 << forms) - 1
        for slot in range(source.shape[1]):
            if flags[source[center, slot]] >= 0:
                choices ^= use[center, slot]
        preferred = 0
        if options[0] >= 4:
            for slot in range(rows.shape[1]):
                if state[rows[center, slot]]:
                    preferred |= choices & ~(use[center, slot * 2] | use[center, slot * 2 + 1])
        valid[pos] = (choices & ~preferred) << 16 | preferred
    for word in range(len(twice)):
        twice[word] &= free[word]
        once[word] = twice[word]
    needed = 2 * gap + 1
    added = 0
    count = 0
    for iteration in range(0 if options[0] >= 4 else forms, 2 * forms):
        form = iteration if iteration < forms else iteration - forms
        choice = 1 << (form if iteration < forms else form + 16)
        for pos in range(used):
            if not valid[pos] & choice:
                continue
            index = packed[pos, 0] * forms + form
            label = height + index
            hit = np.uint64(0)
            for word in range(len(twice)):
                hit |= masks[label, word] & twice[word]
            if not gap and not hit:
                buf[cursor] = 32
                cursor = put(buf, cursor + 1, used + 1)
                for point in range(used):
                    cursor = put(buf, cursor, wire[packed[point, 2]])
                return put(buf, cursor, wire[base + index])
            if hit:
                if not gap:
                    continue
                limit = options[1]
                for test in range(limit):
                    hit &= hit - np.uint64(1)
                if hit:
                    continue
                new_count = lend(
                    rows,
                    cols,
                    flags,
                    packed,
                    weights,
                    used,
                    extras,
                    count,
                    once,
                    twice,
                    state,
                    masks[label],
                    scratch,
                    conflicts,
                    limit,
                )
                if new_count < 0:
                    continue
                count = new_count
            extras[count] = base + index
            added += 1
            count += 1
            if added == needed:
                stats[gap, 8 + added] += 1
                return write_half(buf, cursor, packed, weights, used, extras, count, wire)
            for word in range(len(twice)):
                active = masks[label, word] & free[word]
                twice[word] |= once[word] & active
                once[word] |= active
    stats[gap, 8 + added] += 1
    if gap and added == needed - 1:
        return scale_up(
            rows, cols, state, flags, packed, weights, used, twice, extras, count, scratch, buf, cursor, 2, masks, wire
        )
    return cursor


@njit(cache=True, _nrt=False)
def pack(
    rows,
    sizes,
    cols,
    degrees,
    flags,
    odd,
    qty,
    budget,
    state,
    free,
    layout,
    space,
    work,
    buf,
    cursor,
    stats,
    options,
    queue,
    saved,
):
    marked, packed, rejected, temp = work
    repair = len(layout[0]) > 0
    used, lost = greedy(rows, sizes, cols, degrees, flags, odd, qty, budget, state, marked, packed, rejected, repair)
    gap = max(0, budget - used)
    stats[gap, 0] += 1
    result = cursor
    if used > budget:
        buf[cursor] = 32
        result = put(buf, cursor + 1, used)
        for pos in range(used):
            label = packed[pos, 2]
            result = put(buf, result, layout[3][label] if repair else label)
        stats[0, 1] += 1
    elif repair and gap <= options[0]:
        if gap >= 3:
            result = thirds(
                rows,
                cols,
                flags,
                packed,
                used,
                gap,
                state,
                free,
                layout,
                space,
                buf,
                cursor,
                stats,
                options,
                queue,
                saved,
            )
            if result > cursor:
                stats[gap, 2] += 1
        elif options[2]:
            result = stars_bound(
                rows, cols, flags, packed, used, gap, state, free, layout, space, buf, cursor, stats, options
            )
            if result > cursor:
                stats[gap, 2] += 1
        if not gap and result == cursor:
            result = lift(rows, cols, flags, used, packed, state, marked, buf, cursor, temp, layout[3])
            if result > cursor:
                stats[gap, 3] += 1
    for pos in range(used):
        for slot in range(2):
            row = packed[pos, slot]
            if row >= 0:
                for loc in range(sizes[row]):
                    marked[rows[row, loc]] = False
    if result > cursor:
        return result, -1
    if repair:
        for pos in range(lost):
            if rejected[pos, 1] >= 0:
                stats[gap, 4] += 1
                return cursor, rejected[pos, 1]
    if result < 0:
        stats[gap, 4] += 1
        return cursor, -1 - result
    stats[gap, 5] += 1
    return cursor, -1
