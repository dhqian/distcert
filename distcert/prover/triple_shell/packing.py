"""Packing closures of the triple-shell search. fast_pack() packs odd checks greedily, replaces a check that collides
with a packed one by a pair term that avoids the packing, and writes CLOSE_PACK when more terms than the budget fit.
When exactly the budget fits, it tries to add a halo check (tighter), to spread one packed check over pair terms in a
CLOSE_LP (direct, augment), or finds a packed check without free qubits (SPLIT_CHECK); otherwise it may return a
qubit to branch on."""

import numpy as np
from numba import njit


@njit(inline="always")
def put(data, offset, value):
    while value >= 128:
        data[offset] = value | 128
        value >>= 7
        offset += 1
    data[offset] = value
    return offset + 1


@njit(inline="always")
def test(mask, row):
    return (mask[row >> 6] >> np.uint64(row & 63)) & np.uint64(1)


@njit(inline="always")
def mark(mask, row):
    mask[row >> 6] |= np.uint64(1) << np.uint64(row & 63)


@njit(cache=True, _nrt=False)
def packed(data, offset, chosen, size):
    data[offset] = 0x20
    offset = put(data, offset + 1, size)
    for index in range(size):
        offset = put(data, offset, chosen[index])
    return offset


@njit(cache=True, _nrt=False)
def direct(
    rows, cols, chosen, size, singles, where, labels, state, blocked, avoid, extras, data, offset, compact, remain
):
    lead = 0
    if compact and singles:
        for slot in range(1, singles):
            if chosen[slot] < len(rows) and (chosen[lead] >= len(rows) or remain[chosen[slot]] < remain[chosen[lead]]):
                lead = slot
    for index in range(singles):
        pos = lead if index == 0 else 0 if index == lead else index
        row = chosen[pos]
        if row >= len(rows):
            continue
        count = 0
        for col in rows[row]:
            if col < 0:
                break
            if state[col]:
                continue
            other = detour(cols, col, where, blocked, avoid)
            if other < 0:
                count = -1
                break
            extras[count] = labels[row, other]
            count += 1
        if count < 0:
            continue
        if count == 0:
            data[offset] = 0x10
            return put(data, offset + 1, row)
        data[offset] = 0x21
        omit = int(compact and count > 3)
        offset = put(data, offset + 1, count - omit)
        offset = put(data, offset, size + count - omit)
        for slot in range(size):
            if omit and pos == slot:
                continue
            offset = put(data, offset, chosen[slot])
            offset = put(data, offset, 1 if pos == slot else count - omit)
        for slot in range(count):
            offset = put(data, offset, extras[slot])
            data[offset] = 1
            offset += 1
        return offset
    return offset


@njit(cache=True, _nrt=False)
def elevated(data, offset, chosen, size, sources, extras, count, extra):
    denom = count + 1
    unique = count
    for index in range(1, count):
        for earlier in range(index):
            if extras[index] == extras[earlier]:
                unique -= 1
                break
    data[offset] = 0x21
    offset = put(data, offset + 1, denom)
    offset = put(data, offset, size + unique + (extra >= 0))
    for index in range(size):
        row = chosen[index]
        amount = denom + (extra == -1 and sources[0] == row)
        for other in range(count):
            amount -= sources[other] == row
        offset = put(data, offset, row)
        offset = put(data, offset, amount)
    if extra >= 0:
        offset = put(data, offset, extra)
        data[offset] = 1
        offset += 1
    for index in range(count):
        if extras[index] < 0:
            continue
        amount = 1
        if unique < count:
            for later in range(index + 1, count):
                if extras[later] == extras[index]:
                    extras[later] = -1
                    amount += 1
        offset = put(data, offset, extras[index])
        offset = put(data, offset, amount)
    return offset


@njit(inline="always")
def contact(cross, row, chosen, size, state):
    for index in range(size):
        guard = chosen[index]
        if guard < len(cross):
            col = cross[row, guard]
            if col >= 0 and state[col] == 0:
                return col, index
    return -1, -1


@njit(inline="always")
def detour(cols, col, where, blocked, avoid):
    for entry in range(3):
        other = cols[col, entry]
        if where[other] < 0 and not test(blocked, other) and not test(avoid, other):
            return other
    return -1


@njit(inline="always")
def meets(cross, state, first, second):
    col = cross[first, second]
    return col >= 0 and not state[col]


@njit(cache=True, _nrt=False)
def reroute(cols, row, col, where, blocked, avoid, two, chosen, size, cross, state, labels, sources, extras, count):
    for other in cols[col]:
        if other < 0:
            break
        if where[other] >= 0 or test(two, other) or test(avoid, other):
            continue
        if test(blocked, other):
            found = False
            for index in range(size):
                owner = chosen[index]
                if owner >= len(cross) or owner == row:
                    continue
                next_col = cross[owner, other]
                if next_col < 0 or state[next_col]:
                    continue
                end = detour(cols, next_col, where, blocked, avoid)
                if end < 0:
                    break
                sources[count + 1] = owner
                extras[count + 1] = labels[owner, end]
                found = True
                break
            if not found:
                continue
        sources[count] = row
        extras[count] = labels[row, other]
        return count + 1 + int(test(blocked, other))
    return -1


@njit(cache=True, _nrt=False)
def augment(
    rows,
    cols,
    chosen,
    size,
    singles,
    rejects,
    left,
    where,
    cross,
    labels,
    state,
    masks,
    sources,
    extras,
    data,
    offset,
    depth,
):
    used, blocked, two, avoid = masks
    for pos in range(left):
        row = rejects[pos]
        if test(avoid, row):
            continue
        count = 0
        for index in range(singles):
            owner = chosen[index]
            if owner >= len(rows):
                continue
            col = cross[row, owner]
            if col < 0 or state[col]:
                continue
            other = detour(cols, col, where, blocked, avoid)
            if other >= 0:
                sources[count] = owner
                extras[count] = labels[owner, other]
                count += 1
            elif depth > 1:
                count = reroute(
                    cols,
                    owner,
                    col,
                    where,
                    blocked,
                    avoid,
                    two,
                    chosen,
                    singles,
                    cross,
                    state,
                    labels,
                    sources,
                    extras,
                    count,
                )
                if count < 0:
                    break
            else:
                count = -1
                break
        if count > 0:
            return elevated(data, offset, chosen, size, sources, extras, count, row), 3
    for index in range(singles):
        row = chosen[index]
        if row >= len(rows):
            continue
        count = 0
        for col in rows[row]:
            if col < 0:
                break
            if state[col]:
                continue
            other = detour(cols, col, where, blocked, avoid)
            if other >= 0:
                sources[count] = row
                extras[count] = labels[row, other]
                count += 1
            elif depth > 1:
                after = reroute(
                    cols,
                    row,
                    col,
                    where,
                    blocked,
                    avoid,
                    two,
                    chosen,
                    singles,
                    cross,
                    state,
                    labels,
                    sources,
                    extras,
                    count,
                )
                count = after
                if count < 0:
                    break
            else:
                count = -1
                break
        if count > 0:
            return elevated(data, offset, chosen, size, sources, extras, count, -1), 4
        if count == 0:
            data[offset] = 0x10
            return put(data, offset + 1, row), 5
    return offset, 0


@njit(cache=True, _nrt=False)
def joint(row, cols, where, cross, state, labels, chosen, singles, masks, neighbors):
    used, blocked, two, avoid = masks
    if test(avoid, row) or test(two, row):
        return -1
    first = -1
    second = -1
    for index in range(singles):
        owner = chosen[index]
        if owner >= len(cross) or not meets(cross, state, owner, row):
            continue
        if first < 0:
            first = index
        else:
            second = index
            break
    if first < 0:
        return -1
    for mode in range(2):
        if mode == 1:
            if second < 0:
                break
            first, second = second, first
        col = cross[chosen[first], row]
        for other in cols[col]:
            if other < 0:
                break
            if where[other] >= 0 or test(avoid, other) or test(two, other):
                continue
            if test(blocked, other):
                if second >= 0:
                    continue
                slot = -1
                for index in range(singles):
                    cand = chosen[index]
                    if index != first and cand < len(cross) and meets(cross, state, cand, other):
                        slot = index
                        break
                if slot < 0:
                    continue
                turn = cross[chosen[slot], other]
            else:
                if second < 0:
                    continue
                slot = second
                turn = cross[chosen[slot], row]
            owner = chosen[slot]
            for alt in cols[turn]:
                if alt < 0:
                    break
                if where[alt] >= 0 or test(avoid, alt) or test(blocked, alt) or alt == other:
                    continue
                if test(blocked, other):
                    if meets(cross, state, alt, row):
                        continue
                elif meets(cross, state, alt, other):
                    continue
                chosen[slot] = labels[owner, alt]
                for word in range(8):
                    avoid[word] |= (
                        neighbors[other, word] | neighbors[row, word] | neighbors[owner, word] | neighbors[alt, word]
                    )
                mark(avoid, other)
                mark(avoid, alt)
                return labels[row, other]
    return -1


@njit(cache=True, _nrt=False)
def pivot_score(cols, col, where, masks, options):
    used, blocked, two, avoid = masks
    hits = 0
    score = 0
    for other in cols[col]:
        if other < 0:
            break
        if where[other] >= 0:
            hits += 1
            if options[5]:
                score += options[5] * (int(test(used, other)) + int(test(blocked, other)) + int(test(two, other)))
        elif options[6]:
            score += options[6] * (int(test(blocked, other)) + int(test(two, other)) + int(test(avoid, other)))
    return (hits - 2) * 100 + score if hits >= 2 else -10000


@njit(cache=True, _nrt=False)
def best_conflict(odd, number, where, neighbors, cross, state, cols, scratch, options):
    for word in range(8):
        scratch[word] = 0
    for pos in range(number):
        mark(scratch, odd[pos])
    best = -1
    top = -100000
    for index in range(number):
        row = odd[index]
        for pos in range(index):
            other = odd[pos]
            col = cross[row, other]
            if col < 0 or state[col]:
                continue
            value = 0
            for owner in cols[col]:
                if owner < 0:
                    break
                hits = 0
                for word in range(8):
                    bits = neighbors[owner, word] & scratch[word]
                    while bits:
                        bits &= bits - np.uint64(1)
                        hits += 1
                if where[owner] < 0:
                    value += options[6] * hits
                else:
                    value += options[5] * hits + options[7]
            if value > top:
                top = value
                best = col
    return best


@njit(cache=True, _nrt=False)
def tighter(chosen, size, where, halo):
    refs = halo[0]
    allowed = halo[-1]
    members = len(refs) // len(allowed)
    for index in range(size):
        center = chosen[index]
        candidates = (1 << members) - 1
        for slot in range(size):
            candidates &= allowed[center, chosen[slot]]
        while candidates:
            member = 0
            lower = (candidates & -candidates) - 1
            while lower:
                lower &= lower - 1
                member += 1
            idx = center * members + member
            parity = True
            for component in range(2, refs.shape[1]):
                parity ^= where[refs[idx, component]] >= 0
            if parity:
                return len(halo[1]) - len(refs) + idx
            candidates &= candidates - 1
    return -1


@njit(inline="always")
def fast_pack(problem, state, odd, where, number, budget, work, data, offset, remain):
    rows, cols, _, _, _, _, _, _, cross, labels, neighbors, _, _, options, _ = problem
    masks, chosen, rejects, sources, extras, _, order = work
    used, blocked, two, avoid = masks
    for word in range(8):
        used[word] = blocked[word] = two[word] = avoid[word] = 0
    size = 0
    left = 0
    for pos in range(number):
        row = odd[pos]
        if test(used, row):
            rejects[left] = row
            left += 1
        else:
            chosen[size] = row
            size += 1
            if size > budget:
                return packed(data, offset, chosen, size), 1, size, -1
            for word in range(8):
                hits = neighbors[row, word]
                two[word] |= blocked[word] & hits
                blocked[word] |= used[word] & hits
                used[word] |= hits
    singles = size
    kept = 0
    for pos in range(left):
        row = rejects[pos]
        other = -1
        if not test(blocked, row) and not test(avoid, row):
            col, slot = contact(cross, row, chosen, singles, state)
            if col >= 0:
                other = detour(cols, col, where, blocked, avoid)
        if other < 0:
            rejects[kept] = row
            kept += 1
        else:
            chosen[size] = labels[row, other]
            size += 1
            if size > budget:
                return packed(data, offset, chosen, size), 2, size, -1
            for word in range(8):
                avoid[word] |= neighbors[row, word] | neighbors[other, word]
            mark(avoid, other)
    if size + options[4] >= budget and options[4]:
        left = kept
        kept = 0
        for pos in range(left):
            row = rejects[pos]
            label = joint(row, cols, where, cross, state, labels, chosen, singles, masks, neighbors)
            if label < 0:
                rejects[kept] = row
                kept += 1
            else:
                chosen[size] = label
                size += 1
                if size > budget:
                    return packed(data, offset, chosen, size), 2, size, -1
    if size == budget:
        if singles == number and options[18] == 2:
            extra = tighter(chosen, size, where, problem[-1])
            if extra >= 0:
                chosen[size] = extra
                return packed(data, offset, chosen, size + 1), 1, size, -1
        if number == budget and options[14]:
            end = direct(
                rows,
                cols,
                chosen,
                size,
                singles,
                where,
                labels,
                state,
                blocked,
                avoid,
                extras,
                data,
                offset,
                options[11],
                remain,
            )
            if end != offset:
                return end, 4, size, -1
        end, tag = augment(
            rows,
            cols,
            chosen,
            size,
            singles,
            rejects,
            kept,
            where,
            cross,
            labels,
            state,
            masks,
            sources,
            extras,
            data,
            offset,
            min(2, options[0]),
        )
        if tag:
            return end, tag, size, -1
    best, score = -1, -10000
    if number < budget - options[8] or (options[9] and number >= budget + options[9]):
        return offset, 0, size, -1
    if size + options[1] >= budget:
        if options[7] and number - budget <= options[16]:
            return offset, 0, size, best_conflict(odd, number, where, neighbors, cross, state, cols, used, options)
        for pos in range(kept):
            row = rejects[pos]
            for col in rows[row]:
                if col < 0:
                    break
                if state[col]:
                    continue
                hits = pivot_score(cols, col, where, masks, options)
                if hits > score:
                    score, best = hits, col
    return offset, 0, size, best
