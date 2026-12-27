"""Packing closures of the orbit-graph engine for codes of at most 1024 qubits, on bit sets in SIMD registers.

pack chooses odd checks with pairwise disjoint free supports; a check that meets the packing is replaced by its sum
with a neighbouring check (an extra check of the header), possibly after one chosen check is replaced the same way.
It writes CLOSE_PACK when the packing exceeds the budget and tries CLOSE_LP (reach) when it is tight, and otherwise
returns the qubit to branch on; diffuse orders the qubit orbits, which fixes ORDER and the children of the root split.
"""

import numpy as np
from numba import njit
from ....common.registers import fetch, hit, join, commit
from .learned_checks import extend, observe
from .support import low
from .vec512 import folded, insert
from .orbit_pack import bit, put, SMALL, first_touch


@njit(_nrt=False, inline="always")
def put_label(out, pos, value):
    code = np.uint32(value)
    if code >= 16384:
        return put(out, pos, value)
    out[pos] = code | 128 * int(code >= 128)
    out[pos + 1] = code >> 7
    return pos + 1 + int(code >= 128)


@njit(cache=True)
def rays(rows, cols, base):
    masks = np.zeros((cols.size, 16), np.uint64)
    for point in range(len(cols)):
        masks[point * cols.shape[1], point >> 6] = bit(point)
        for slot in range(1, cols[point, 0] + 1):
            index = point * cols.shape[1] + slot
            masks[index] = base[cols[point, slot]]
            masks[index, point >> 6] ^= bit(point)
    order = rows.copy()
    for row in range(len(rows)):
        for slot in range(2, rows[row, 0] + 1):
            point = rows[row, slot]
            dest = slot
            while dest > 1 and cols[order[row, dest - 1], 0] > cols[point, 0]:
                order[row, dest] = order[row, dest - 1]
                dest -= 1
            order[row, dest] = point
    return masks, order


@njit(_nrt=False, inline="always")
def owner(chosen, simple, base, col):
    word = col >> 6
    mask = bit(col)
    for idx in range(simple):
        if base[np.uint32(chosen[idx]), word] & mask:
            return idx
    return -1


@njit(_nrt=False, inline="always")
def expand(chosen, simple, rows, cols, labels, base, taken, free, where, row, col, rays):
    word = col >> 6
    marker = bit(col)
    origin = col * cols.shape[1]
    live = fetch(taken, 0, SMALL)
    which = hit(live, fetch(base, row, SMALL))
    which &= ~(1 << word)
    here = (taken[word] & base[row, word]) ^ marker
    if which and (here or which & (which - 1)):
        return -1, simple, False
    rem = here
    key = word
    if which:
        key = low(which)
        rem = taken[key] & base[row, key]
    single = rem == 0
    found = -1
    if not rem & (rem - np.uint64(1)):
        if single:
            for slot in range(1, cols[col, 0] + 1):
                via = np.uint32(cols[col, slot])
                if where[via] < 0 and not hit(live, fetch(rays, origin + slot, SMALL)):
                    return int(labels[row, via]), simple, True
        pivot = key * 64 + low(rem)
        for slot in range(1, cols[col, 0] + 1):
            via = np.uint32(cols[col, slot])
            if where[via] >= 0:
                continue
            mask = hit(live, fetch(rays, origin + slot, SMALL))
            if single:
                if not mask or mask & (mask - 1):
                    continue
                pos = low(mask)
                seen = rays[origin + slot, pos] & taken[pos]
                if seen & (seen - np.uint64(1)):
                    continue
                pivot = pos * 64 + low(seen)
            elif mask:
                continue
            idx = owner(chosen, simple, base, pivot)
            if idx < 0:
                continue
            donor = np.uint32(chosen[idx])
            trial = np.uint32(labels[row, via])
            target = pivot * cols.shape[1]
            for link in range(1, cols[pivot, 0] + 1):
                other = np.uint32(cols[pivot, link])
                if where[other] >= 0 or hit(live, fetch(rays, target + link, SMALL)):
                    continue
                alt = np.uint32(labels[donor, other])
                bad = np.uint64(0)
                for offset in range(16):
                    bad |= base[alt, offset] & free[offset] & base[trial, offset]
                if not bad and not base[alt, word] & marker:
                    insert(taken, base, alt, SMALL, free)
                    chosen[idx] = chosen[simple - 1]
                    chosen[simple - 1] = alt
                    return int(trial), simple - 1, single
    return int(found), simple, single


@njit(_nrt=False, inline="always")
def rescue(used, point, idx, chosen, cols, labels, taken, base, where, log, rays):
    live = fetch(taken, 0, SMALL)
    for slot in range(1, cols[point, 0] + 1):
        via = np.uint32(cols[point, slot])
        if where[via] < 0 and not hit(live, fetch(rays, point * cols.shape[1] + slot, SMALL)):
            log[used] = idx
            log[used + 1] = labels[np.uint32(chosen[idx]), via]
            return used + 2
    return -1


@njit(_nrt=False)
def deeper(used, point, idx, simple, tables, work, log, rays):
    rows, cols, labels, base = tables
    odd, where, taken, free, chosen, lost, subs, cost, banned = work
    live = fetch(taken, 0, SMALL)
    for slot in range(1, cols[point, 0] + 1):
        via = np.uint32(cols[point, slot])
        if where[via] >= 0:
            continue
        address = point * cols.shape[1] + slot
        which = hit(live, fetch(rays, address, SMALL))
        if not which or which & (which - 1):
            continue
        word = low(which)
        mask = rays[address, word] & taken[word]
        if mask & (mask - np.uint64(1)):
            continue
        neighbor = word * 64 + low(mask)
        owner_index = owner(chosen, simple, base, neighbor)
        if (
            owner_index >= 0
            and rescue(used + 2, neighbor, owner_index, chosen, cols, labels, taken, base, where, log, rays) >= 0
        ):
            log[used] = idx
            log[used + 1] = labels[chosen[idx], via]
            return used + 4
    return -1


@njit(_nrt=False)
def pay(out, pos, log, start, used, count, chosen, idx, row):
    denom = (used - start) // 2 + 1
    for slot in range(count):
        log[slot] = denom + int(slot == idx)
    end = count
    for cursor in range(start, used, 2):
        log[log[cursor]] -= 1
        label = log[cursor + 1]
        for dest in range(count, end):
            if chosen[dest] == label:
                log[dest] += 1
                break
        else:
            chosen[end] = label
            log[end] = 1
            end += 1
    if idx < 0:
        chosen[end] = row
        log[end] = 1
        end += 1
    out[pos] = 33
    pos = put(out, pos + 1, denom)
    pos = put(out, pos, end)
    for dest in range(end):
        pos = put_label(out, pos, chosen[dest])
        out[pos] = log[dest]
        pos += 1
    return pos


@njit(_nrt=False)
def reach(out, pos, count, simple, tables, work, reject, failed, prepared):
    rays, rows = prepared
    _, cols, labels, base = tables
    odd, where, taken, free, chosen, lost, log, cost, banned = work
    start = count + 2 * rows.shape[1]
    for turn in range(simple + failed):
        idx = turn if turn < simple else turn - simple - failed
        row = np.uint32(chosen[idx] if idx >= 0 else lost[reject + idx])
        used = start
        direct = idx >= 0
        for off in range(1, rows[row, 0] + 1):
            point = np.uint32(rows[row, off])
            if not taken[point >> 6] & bit(point):
                continue
            donor = idx if idx >= 0 else owner(chosen, simple, base, point)
            if donor < 0:
                break
            end = rescue(used, point, donor, chosen, cols, labels, taken, base, where, log, rays)
            if end < 0:
                direct = False
                end = deeper(used, point, donor, simple, tables, work, log, rays)
                if end < 0:
                    break
            used = end
        else:
            if direct and used > start:
                denom = (used - start) // 2
                out[pos] = 33
                pos = put(out, pos + 1, denom)
                pos = put(out, pos, count + denom)
                for slot in range(count):
                    pos = put_label(out, pos, chosen[slot])
                    out[pos] = 1 if slot == idx else denom
                    pos += 1
                for slot in range(start + 1, used, 2):
                    pos = put_label(out, pos, log[slot])
                    out[pos] = 1
                    pos += 1
                return pos
            return pay(out, pos, log, start, used, count, chosen, idx, row)
    return pos


@njit(cache=True, _nrt=False)
def pack(out, pos, budget, num, tables, work, training):
    rows, cols, labels, base = tables
    odd, where, taken, free, chosen, lost, subs, cost, banned = work
    for word in range(16):
        taken[word] = 0
    count = 0
    reject = 0
    chosen[budget] = -1
    used = fetch(taken, 0, SMALL)
    live = fetch(free, 0, SMALL)
    for idx in range(num):
        row = np.uint32(odd[idx])
        candidate = fetch(base, row, SMALL)
        if hit(used, candidate):
            lost[reject] = row
            reject += 1
        else:
            chosen[count] = row
            count += 1
            if count > budget:
                break
            used = join(used, candidate, live)
    commit(used, taken)
    simple = count
    pivot = -1
    anchor = -1
    best = -100000
    failed = 0
    if count <= budget:
        for idx in range(reject - 1, -1, -1):
            row = np.uint32(lost[idx])
            col = first_touch(row, rows, taken)
            label = row
            if col >= 0:
                label, simple, single = expand(
                    chosen, simple, rows, cols, labels, base, taken, free, where, row, col, training[2][0]
                )
            if label < 0:
                failed += 1
                lost[reject - failed] = row
                value = 0
                for slot in range(1, cols[col, 0] + 1):
                    value += int(where[cols[col, slot]] >= 0)
                value = value * 4 + cols[col, 0] * 3 + int(banned[col] > 0) * 16 + single * 6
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
    if 0 <= budget - count <= 1:
        samples, defs = training[:2]
        if len(samples[0]):
            observe(simple, chosen, num, odd, taken, samples)
        if len(defs):
            count = extend(budget, count, simple, chosen, where, taken, free, base, defs)
    if count > budget:
        out[pos] = 0x20
        pos = put(out, pos + 1, count)
        for idx in range(count):
            pos = put_label(out, pos, chosen[idx])
        return pos, -1
    if count == budget:
        end = reach(out, pos, count, simple, tables, work, reject, failed, training[2])
        if end > pos:
            return end, -1
        if pivot >= 0:
            taken[pivot >> 6] ^= bit(pivot)
            if not folded(taken, base, anchor, SMALL):
                chosen[budget] = anchor
            taken[pivot >> 6] ^= bit(pivot)
    return pos, pivot


@njit(cache=True)
def diffuse(starts, points, rows, cols):
    roots = np.empty(len(starts) - 1, np.int32)
    alive = np.ones(len(cols), np.bool_)
    base = 0.42 ** (cols[:, 0] - 4.0)
    prices = np.empty(len(cols))
    totals = np.empty(len(rows))
    for step in range(len(roots)):
        prices[:] = base
        for turn in range(2):
            totals.fill(0.0)
            for point in range(len(cols)):
                if alive[point]:
                    for slot in range(1, cols[point, 0] + 1):
                        totals[cols[point, slot]] += prices[point]
            if turn:
                break
            for point in range(len(cols)):
                if not alive[point]:
                    continue
                total = 0.0
                count = cols[point, 0]
                for slot in range(1, count + 1):
                    total += totals[cols[point, slot]] - prices[point]
                score = total / count / 6.0
                prices[point] = base[point] * max(0.1, min(2.0, 1.0 + 0.9 * (score - 1.0)))
        best = 1e9
        winner = -1
        for idx in range(len(roots)):
            point = points[starts[idx]]
            if not alive[point]:
                continue
            count = cols[point, 0]
            total = 0.0
            smallest = 1e6
            for slot in range(1, count + 1):
                mass = totals[cols[point, slot]] - prices[point]
                smallest = min(smallest, mass)
                total += mass
            cost = 0.5 * total / count + 0.5 * smallest - count - 2 * (starts[idx + 1] - starts[idx])
            if cost < best:
                best = cost
                winner = idx
        roots[step] = winner
        for offset in range(starts[winner], starts[winner + 1]):
            alive[points[offset]] = False
    return roots
