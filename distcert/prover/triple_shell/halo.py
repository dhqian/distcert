"""Halo checks and half-integral packings of the triple-shell search. make_halos() builds several extra checks per
row, each the sum of the row and one other row through each of its qubits, as bit masks of at most 18 words. half()
and topoff() try to complete a packing of all odd checks that is one or two terms short into a CLOSE_LP with half
weights, by adding odd halo checks and moving weight from packed rows to pair terms."""

import numpy as np
from numba import njit
from .packing import put
from ..vec_lanes import folded as intersection


WORDS = 18
SPAN = (0,) * WORDS


@njit(cache=True)
def make_halos(rows, cols, pairs, active, style):
    height = len(rows)
    degree = rows.shape[1] - 1
    base = height + len(pairs)
    count = (128 * height - 2 * len(pairs)) // (height * (degree + 1)) if active else 0
    masks = np.zeros((max(1, (base + height * count) * active), WORDS), np.uint64)
    refs = np.zeros((height * count, degree + 2), np.int32)
    if active:
        for row in range(height):
            for col in rows[row]:
                if col < 0:
                    break
                masks[row, col >> 6] |= np.uint64(1) << np.uint64(col & 63)
        for pos in range(len(pairs)):
            for word in range(WORDS):
                masks[height + pos, word] = masks[pairs[pos, 1], word] ^ masks[pairs[pos, 2], word]
        neigh = np.zeros((degree, 2), np.int32)
        seed = 31
        for row in range(height):
            for index in range(degree):
                slot = 0
                for other in cols[rows[row, index]]:
                    if other >= 0 and other != row:
                        neigh[index, slot] = other
                        slot += 1
            choices = 0
            for member in range(count):
                if member % 2 == 0:
                    seed = (seed * 48271) % 2147483647
                    choices = seed
                idx = row * count + member
                refs[idx, 0] = degree + 1
                refs[idx, 1] = row
                for index in range(degree):
                    side = ((choices >> index) ^ member) & 1
                    if style and count == 12:
                        diff = (member - index) % 11
                        side = int(member < 11 and diff in (0, 2, 6, 7, 8, 10))
                        if style == 3:
                            side ^= ((row * 48271) >> index) & 1
                    refs[idx, index + 2] = neigh[index, side]
                for turn in range(1, degree + 2):
                    for word in range(WORDS):
                        masks[base + idx, word] ^= masks[refs[idx, turn], word]
    allowed = np.zeros((height, height), np.uint16)
    if active and style == 2:
        for center in range(height):
            for other in range(height):
                for member in range(count):
                    term = base + center * count + member
                    hit = np.uint64(0)
                    for word in range(WORDS):
                        hit |= masks[other, word] & masks[term, word]
                    if not hit:
                        allowed[center, other] |= 1 << member
    incidence = np.zeros((height, height), np.uint16)
    for idx in range(len(refs)):
        for pos in range(1, degree + 2):
            incidence[idx // count, refs[idx, pos]] |= 1 << (idx % count)
    return refs, masks, allowed, incidence


@njit(inline="always")
def key_bit(bits):
    num = 0
    bits = (bits & (np.uint64(0) - bits)) - np.uint64(1)
    while bits:
        bits &= bits - np.uint64(1)
        num += 1
    return num


@njit(cache=True, _nrt=False)
def topoff(rows, cols, where, labels, chosen, size, halo, data, offset, count, allow, marker):
    refs, masks, free, full, once, parity, cols_hit, weights, injected, incidence, allowed = halo
    for pos in range(size):
        origin = chosen[pos]
        if origin >= len(rows) or weights[pos] != 2:
            continue
        needed = 0
        missing = -1
        for col in rows[origin]:
            if col < 0:
                break
            if not (free[col >> 6] & (np.uint64(1) << np.uint64(col & 63))):
                continue
            turn = -1
            for other in cols[col]:
                if other < 0:
                    break
                if where[other] >= 0:
                    continue
                bad = np.uint64(0)
                for word in range(WORDS):
                    bad |= full[word] & masks[other, word] & ~masks[origin, word]
                if not bad:
                    turn = other
                    break
            if turn < 0:
                if allow and missing < 0:
                    missing = col
                    continue
                needed = 0
                break
            injected[count + needed] = labels[origin, turn]
            needed += 1
        if not needed:
            continue
        if missing >= 0:
            marker[1] = missing
            allow = False
            continue
        live = count + needed
        for slot in range(count):
            if not injected[slot] or injected[slot] >= len(masks) - len(refs):
                continue
            for later in range(slot + 1, count):
                if injected[later] == injected[slot]:
                    injected[slot] = -injected[slot]
                    injected[later] = 0
                    live -= 1
                    break
        for slot in range(size):
            live += weights[slot] > 0
        data[offset] = 0x21
        data[offset + 1] = 2 * needed
        offset = put(data, offset + 2, live)
        for slot in range(size):
            if weights[slot]:
                offset = put(data, offset, chosen[slot])
                data[offset] = needed + 1 if slot == pos else needed * weights[slot]
                offset += 1
        for slot in range(count + needed):
            if injected[slot]:
                offset = put(data, offset, abs(injected[slot]))
                data[offset] = 1 if slot >= count else (2 if injected[slot] < 0 else 1) * needed
                offset += 1
        return offset
    return offset


@njit(cache=True, _nrt=False)
def half(rows, cols, where, labels, chosen, size, budget, halo, data, offset, turns, policy, marker, odd, rotation):
    refs, masks, free, full, once, parity, cols_hit, weights, injected, incidence, allowed = halo
    members = len(refs) // len(rows)
    base = len(masks) - len(refs)
    for word in range(WORDS):
        full[word] = once[word] = 0
    for index in range(size):
        row = chosen[index]
        weights[index] = 2
        if row < len(rows):
            bits = 0
            for slot in range(size):
                bits ^= incidence[row, odd[slot]]
            parity[index] = bits
        for word in range(WORDS):
            full[word] |= masks[row, word]
    for word in range(WORDS):
        full[word] &= free[word]
    count = 0
    gain = 0
    marker[0] = -1
    marker[1] = -1
    saved = -1
    point = -1
    quality = 0
    for iteration in range(members + 1):
        member = iteration + rotation
        if member >= members:
            member -= members
        for index in range(size):
            if iteration == members:
                marker[2] = gain
                if not index and gain == 4:
                    updated = topoff(
                        rows,
                        cols,
                        where,
                        labels,
                        chosen,
                        size,
                        halo,
                        data,
                        offset,
                        count,
                        saved < 0 and policy >= 3,
                        marker,
                    )
                    if updated > offset:
                        return updated
                    if marker[1] >= 0:
                        site = marker[1]
                        flag = np.uint64(1) << np.uint64(site & 63)
                        free[site >> 6] ^= flag
                        full[site >> 6] ^= flag
                        updated = topoff(
                            rows, cols, where, labels, chosen, size, halo, data, offset, count, False, marker
                        )
                        free[site >> 6] ^= flag
                        if updated > offset:
                            marker[0] = site
                        return updated
                if index or saved < 0:
                    return offset
                injected[count] = saved
                count += 1
                gain += 1
                marker[0] = point
                if gain == 4:
                    for word in range(WORDS):
                        full[word] |= once[word] & masks[saved, word]
                    flag = np.uint64(1) << np.uint64(point & 63)
                    free[point >> 6] ^= flag
                    full[point >> 6] ^= flag
                    updated = topoff(rows, cols, where, labels, chosen, size, halo, data, offset, count, False, marker)
                    free[point >> 6] ^= flag
                    return updated
                return emit(chosen, weights, size, injected, count, base, data, offset)
            center = chosen[index]
            if center >= len(rows) or not (parity[index] & (1 << member)):
                continue
            idx = members * center + member
            term = base + idx
            hits = 0
            if turns == 1:
                folded = np.uint64(intersection(full, masks, term, SPAN))
                if folded & (folded - np.uint64(1)):
                    continue
                if folded:
                    for word in range(WORDS):
                        if full[word] & masks[term, word]:
                            cols_hit[0] = word * 64 + key_bit(folded)
                            hits += 1
            else:
                for word in range(WORDS):
                    overlap = full[word] & masks[term, word]
                    while overlap:
                        cols_hit[hits] = word * 64 + key_bit(overlap)
                        hits += 1
                        if hits > turns:
                            break
                        overlap &= overlap - np.uint64(1)
                    if hits > turns:
                        break
            if hits > turns:
                continue
            if hits and policy and gain >= (2 if policy >= 6 else 3):
                site = cols_hit[0]
                score = 4
                for other in cols[site]:
                    if other >= 0 and where[other] >= 0:
                        score -= 1
                if score > quality and (score == 4 or (score == 3 and policy >= 2)):
                    if gain >= 3:
                        saved, point, quality = term, site, score
                    if policy >= 4 and (score == 4 or policy in (5, 7)):
                        marker[3] = site
            if hits:
                col = cols_hit[0]
                slot = -1
                flag = np.uint64(1) << np.uint64(col & 63)
                for cand in range(size):
                    if chosen[cand] < len(rows) and masks[chosen[cand], col >> 6] & flag and weights[cand] > 0:
                        slot = cand
                        break
                if slot < 0:
                    continue
                donor = chosen[slot]
                turn = -1
                for entry in range(3):
                    other = cols[col, entry]
                    if where[other] >= 0:
                        continue
                    bad = np.uint64(0)
                    for word in range(WORDS):
                        extra = masks[other, word] & ~masks[donor, word]
                        bad |= extra & (full[word] | (once[word] & masks[term, word]))
                    if not bad:
                        turn = other
                        break
                if turn < 0:
                    continue
                weights[slot] -= 1
                injected[count] = labels[donor, turn]
                count += 1
                for word in range(WORDS):
                    extra = masks[turn, word] & ~masks[donor, word]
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
            if gain + 2 * size > 2 * budget:
                return emit(chosen, weights, size, injected, count, base, data, offset)
    return offset


@njit(cache=True, _nrt=False)
def emit(chosen, weights, size, injected, count, base, data, offset):
    positive = count
    for slot in range(count):
        if not injected[slot] or injected[slot] >= base:
            continue
        for later in range(slot + 1, count):
            if injected[slot] == injected[later]:
                injected[slot] = -injected[slot]
                injected[later] = 0
                positive -= 1
                break
    for slot in range(size):
        positive += weights[slot] > 0
    data[offset] = 0x21
    data[offset + 1] = 2
    offset = put(data, offset + 2, positive)
    for slot in range(size):
        if weights[slot]:
            offset = put(data, offset, chosen[slot])
            data[offset] = weights[slot]
            offset += 1
    for slot in range(count):
        if injected[slot]:
            offset = put(data, offset, abs(injected[slot]))
            data[offset] = 2 if injected[slot] < 0 else 1
            offset += 1
    return offset
