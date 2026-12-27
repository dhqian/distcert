"""Packings with third weights for the wide search. thirds() gives the packed checks weight 3 and adds star checks of
weight 1, moving weight to pair sums where a star meets fully covered qubits (try_shift), and writes CLOSE_LP with
D = 3 once enough stars are added (scale_up() tries to complete the last one). When a few blocking qubits stop it, it
can save the closure of the node in which they are excluded and return the first of them to branch on."""

import numpy as np
from numba import njit
from .blocks import collect, install, lowest, hit_flags, LANES
from .terms import put


@njit(cache=True, inline="always")
def mask(bit):
    return np.uint64(1) << np.uint64(bit & 63)


@njit(cache=True, inline="always")
def code(height, cols, bit, center, other):
    for pos in range(3):
        if cols[bit, pos] != center and cols[bit, pos] != other:
            return height + 3 * bit + 2 - pos
    return -1


@njit(cache=True, _nrt=False)
def emit(buf, cursor, packed, weights, used, extras, count, scratch, lifted, scale, denominator, wire):
    start = cursor
    buf[cursor] = 33
    buf[cursor + 1] = denominator * scale
    cursor += 3
    size = 0
    for pos in range(used):
        weight = scale * weights[pos] - (scale - 1 if lifted == pos else 0)
        if weight:
            cursor = put(buf, cursor, wire[packed[pos, 2]])
            buf[cursor] = weight
            cursor += 1
            size += 1
    for pos in range(count):
        if extras[pos] == -1:
            continue
        weight = scale
        for slot in range(pos + 1, count):
            if extras[pos] == extras[slot]:
                weight += scale
                extras[slot] = -1
        if lifted >= 0:
            for slot in range(scale):
                if extras[pos] == scratch[slot, 0]:
                    weight += 1
                    scratch[slot, 0] = -1
        cursor = put(buf, cursor, wire[extras[pos]])
        buf[cursor] = weight
        cursor += 1
        size += 1
    if lifted >= 0:
        for slot in range(scale):
            if scratch[slot, 0] >= 0:
                cursor = put(buf, cursor, wire[scratch[slot, 0]])
                buf[cursor] = 1
                cursor += 1
                size += 1
    if size >= 128:
        for pos in range(cursor, start + 3, -1):
            buf[pos] = buf[pos - 1]
        put(buf, start + 2, size)
        return cursor + 1
    buf[start + 2] = size
    return cursor


@njit(cache=True, _nrt=False)
def scale_up(
    rows, cols, state, flags, packed, weights, used, full, extras, count, scratch, buf, cursor, denominator, masks, wire
):
    base = len(rows) + 3 * len(cols)
    for pos in range(count):
        if extras[pos] < base:
            continue
        label = extras[pos] - 3 * len(cols)
        conflict = -1
        for start in range(0, len(full), LANES):
            hits = hit_flags(full, masks[label], start)
            if hits:
                if conflict != -1 or hits & (hits - np.uint64(1)):
                    conflict = -2
                    break
                word = start + lowest(hits)
                hit = full[word] & masks[label, word]
                if hit & (hit - np.uint64(1)):
                    conflict = -2
                    break
                conflict = 64 * word + lowest(hit)
        if conflict == -1:
            extras[count] = extras[pos]
            return emit(buf, cursor, packed, weights, used, extras, count + 1, scratch, -1, 1, denominator, wire)
        if conflict >= 0:
            for donor in range(used):
                if not weights[donor] or packed[donor, 1] >= 0:
                    continue
                center = packed[donor, 0]
                if center != cols[conflict, 0] and center != cols[conflict, 1] and center != cols[conflict, 2]:
                    continue
                for other in cols[conflict]:
                    if flags[other] >= 0:
                        continue
                    allowed = True
                    for bit in rows[other]:
                        if bit != conflict and full[bit >> 6] & mask(bit):
                            allowed = False
                            break
                    if allowed:
                        scratch[0, 0] = code(len(rows), cols, conflict, center, other)
                        scratch[1, 0] = extras[pos]
                        return emit(
                            buf, cursor, packed, weights, used, extras, count, scratch, donor, 2, denominator, wire
                        )
    for pos in range(used):
        if not weights[pos] or packed[pos, 1] >= 0:
            continue
        center = packed[pos, 0]
        scale = 0
        valid = True
        for bit in rows[center]:
            if state[bit]:
                continue
            valid = False
            for other in cols[bit]:
                if flags[other] >= 0:
                    continue
                valid = True
                for target in rows[other]:
                    if target != bit and full[target >> 6] & mask(target):
                        valid = False
                        break
                if valid:
                    scratch[scale, 0] = code(len(rows), cols, bit, center, other)
                    scale += 1
                    break
            if not valid:
                break
        if valid and scale:
            return emit(buf, cursor, packed, weights, used, extras, count, scratch, pos, scale, denominator, wire)
    return cursor


@njit(cache=True, _nrt=False)
def try_shift(
    rows, cols, flags, state, once, twice, full, used, packed, weights, extras, count, conflicts, num, scratch, star
):
    done = 0
    for slot in range(num):
        bit = conflicts[slot]
        donor = -1
        for pos in range(used):
            if not weights[pos] or packed[pos, 1] >= 0:
                continue
            row = packed[pos, 0]
            if row == cols[bit, 0] or row == cols[bit, 1] or row == cols[bit, 2]:
                donor = pos
                break
        if donor < 0:
            break
        found = False
        for pick in range(3):
            other = cols[bit, pick]
            if flags[other] >= 0:
                continue
            found = True
            for target in rows[other]:
                if target == bit or state[target]:
                    continue
                word = target >> 6
                if mask(target) & (full[word] | (twice[word] & star[word])):
                    found = False
                    break
            if found:
                if pick < 2:
                    alternate = cols[bit, 2]
                    if alternate == packed[donor, 0]:
                        alternate = cols[bit, 1]
                    if flags[alternate] < 0 and alternate != other:
                        for target in rows[other]:
                            if target == bit:
                                continue
                            if star[target >> 6] & mask(target):
                                allowed = True
                                for dest in rows[alternate]:
                                    if (
                                        dest != bit
                                        and mask(dest) & (full[dest >> 6] | star[dest >> 6])
                                        and not state[dest]
                                    ):
                                        allowed = False
                                        break
                                if allowed:
                                    other = alternate
                            break
                for target in rows[other]:
                    if target != bit and not state[target]:
                        word = target >> 6
                        mark = mask(target)
                        full[word] |= twice[word] & mark
                        twice[word] |= once[word] & mark
                        once[word] |= mark
                weights[donor] -= 1
                scratch[done, 0] = donor
                scratch[done, 1] = other
                extras[count + done] = code(len(rows), cols, bit, packed[donor, 0], other)
                done += 1
                break
        if not found:
            break
    if done == num:
        return True
    for slot in range(done - 1, -1, -1):
        weights[scratch[slot, 0]] += 1
        other = scratch[slot, 1]
        bit = conflicts[slot]
        for target in rows[other]:
            if target != bit and not state[target]:
                word = target >> 6
                mark = mask(target)
                once[word] &= ~mark | twice[word]
                twice[word] &= ~mark | full[word]
                full[word] &= ~mark
    return False


@njit(cache=True, _nrt=False)
def thirds(rows, cols, flags, packed, used, gap, state, free, layout, space, buf, cursor, stats, options, queue, saved):
    masks, source, use, wire, assigned = layout
    once, twice, valid, weights, extras, scratch, conflicts, full, priority = space
    height = len(rows)
    forms = len(masks) // height - 1
    base = height + 3 * len(cols)
    for word in range(len(full)):
        full[word] = np.uint64(0)
    early = 0
    middle = used * forms
    for pos in range(used):
        center = packed[pos, 0]
        other = packed[pos, 1]
        weights[pos] = 3
        for word in range(len(full)):
            full[word] |= masks[center, word]
        if other >= 0:
            for word in range(len(full)):
                full[word] |= masks[other, word]
        choices = (1 << forms) - 1
        for slot in range(source.shape[1]):
            if flags[source[center, slot]] >= 0:
                choices ^= use[center, slot]
        for slot in range(rows.shape[1]):
            bit = rows[center, slot]
            if state[bit] == 0:
                continue
            best = choices & ~(use[center, 2 * slot] | use[center, 2 * slot + 1])
            if best:
                for form in range(forms):
                    if best & (1 << form):
                        if state[bit] == 1:
                            priority[early] = center * forms + form
                            early += 1
                        else:
                            priority[middle] = center * forms + form
                            middle += 1
                choices ^= best
        valid[pos] = choices
    for word in range(len(full)):
        full[word] &= free[word]
        once[word] = full[word]
        twice[word] = full[word]
    for form in range(forms):
        for pos in range(used):
            if valid[pos] & (1 << form):
                priority[middle] = packed[pos, 0] * forms + form
                middle += 1
    added = 0
    count = 0
    target = 3 * gap
    blockade = -1
    price = 100
    pending = 0
    skipped = middle
    for order in range(middle):
        if early <= order < used * forms:
            continue
        index = priority[order]
        label = height + index
        num = collect(full, masks[label], conflicts, options[1])
        if num > options[1]:
            continue
        if num and not try_shift(
            rows,
            cols,
            flags,
            state,
            once,
            twice,
            full,
            used,
            packed,
            weights,
            extras,
            count,
            conflicts,
            num,
            scratch,
            masks[label],
        ):
            priority[skipped + pending] = index
            pending += 1
            for slot in range(num):
                bit = conflicts[slot]
                cost = 3 * num - added
                for row in cols[bit]:
                    if flags[row] >= 0:
                        cost += options[5]
                if cost < price:
                    price = cost
                    blockade = bit
            continue
        count += num
        extras[count] = base + index
        added += 1
        count += 1
        if added > target:
            stats[gap, 8 + added] += 1
            return emit(buf, cursor, packed, weights, used, extras, count, scratch, -1, 1, 3, wire)
        install(once, twice, full, masks[label], free)
        if added == target:
            result = scale_up(
                rows,
                cols,
                state,
                flags,
                packed,
                weights,
                used,
                full,
                extras,
                count,
                scratch,
                buf,
                cursor,
                3,
                masks,
                wire,
            )
            if result > cursor:
                stats[gap, 8 + added] += 1
                return result
    stats[gap, 8 + added] += 1
    if blockade >= 0 and added >= target - options[4]:
        if options[7] and added < target:
            # The closure written to saved is valid only at the node where every queued qubit is excluded.
            length = 0
            for limit in range(1, 3):
                for pos in range(skipped, skipped + pending):
                    index = priority[pos]
                    if index < 0:
                        continue
                    label = height + index
                    num = length
                    hits = collect(full, masks[label], conflicts, length + limit + 1)
                    if hits > length + limit + 1:
                        continue
                    for slot in range(hits):
                        bit = conflicts[slot]
                        present = False
                        for prev in range(length):
                            if queue[prev + 2] == bit:
                                present = True
                                break
                        if not present:
                            queue[2 + num] = bit
                            num += 1
                            if num > length + limit + 1:
                                break
                    if num == length + limit + 1 and length + limit <= options[7]:
                        for blocked in range(length, num):
                            bit = queue[blocked + 2]
                            if flags[cols[bit, 0]] < 0 and flags[cols[bit, 1]] < 0 and flags[cols[bit, 2]] < 0:
                                continue
                            conflicts[0] = bit
                            if try_shift(
                                rows,
                                cols,
                                flags,
                                state,
                                once,
                                twice,
                                full,
                                used,
                                packed,
                                weights,
                                extras,
                                count,
                                conflicts,
                                1,
                                scratch,
                                masks[label],
                            ):
                                count += 1
                                num -= 1
                                queue[blocked + 2] = queue[num + 2]
                                break
                    if num > length + limit or num > options[7]:
                        continue
                    length = num
                    priority[pos] = -1
                    extras[count] = base + index
                    count += 1
                    added += 1
                    if added > target:
                        result = emit(saved, 0, packed, weights, used, extras, count, scratch, -1, 1, 3, wire)
                    else:
                        install(once, twice, full, masks[label], free)
                        if added < target:
                            continue
                        result = scale_up(
                            rows,
                            cols,
                            state,
                            flags,
                            packed,
                            weights,
                            used,
                            full,
                            extras,
                            count,
                            scratch,
                            saved,
                            0,
                            3,
                            masks,
                            wire,
                        )
                    if result > 0 and length > 0:
                        queue[0] = length
                        queue[1] = result
                        stats[gap, 22 + length] += 1
                        return -1 - queue[2]
        return -1 - blockade
    return cursor
