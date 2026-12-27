"""Packing closures and branching choices of asymmetric.

greedy and pack look for disjoint odd checks; when a few shared qubits stand in the way, collect returns them to split
on, and cascade looks for a fractional packing in which the odd checks with conflicts get weight 1/2. choose and
lane_choice pick the odd check to branch on, lane_choice by comparing estimates of the sizes of the subtrees that each
choice would create.
"""

import numpy as np
from numba.extending import register_jitable
from numba.cpython.unsafe.numbers import trailing_zeros
from numba import njit
from ..witness_algebra import popcount as population


@njit(cache=True, inline="always")
def pop(bits):
    return population(np.uint64(bits))


@njit(cache=True, inline="always")
def bit_index(bits):
    return np.int64(trailing_zeros(np.uint64(bits)))


@njit(cache=True, no_cfunc_wrapper=True)
def positions6(rows, width, order):
    groups = np.empty((len(order), 2), np.int64)
    for idx in range(len(order)):
        col = order[idx]
        groups[col, 0] = (len(order) - idx - 1) // 64
        groups[col, 1] = 1 << ((len(order) - idx - 1) % 64)
    state = np.zeros((len(rows), 6), np.int64)
    if len(order) <= 384:
        for row in range(len(rows)):
            for jj in range(width[row]):
                col = rows[row, jj]
                state[row, groups[col, 0]] |= groups[col, 1]
    return groups, state


@njit(cache=True, inline="always")
def greedy(odd, count, need, state, free6, half_mode):
    packed = 0
    full0, full1, full2, full3, full4, full5 = 0, 0, 0, 0, 0, 0
    for ii in range(count):
        row = odd[ii]
        shared = (
            (full0 & state[row, 0])
            | (full1 & state[row, 1])
            | (full2 & state[row, 2])
            | (full3 & state[row, 3])
            | (full4 & state[row, 4])
            | (full5 & state[row, 5])
        )
        if not shared:
            packed |= 1 << ii
            if pop(packed) == need:
                return packed, 0
            full0 |= state[row, 0] & free6[0]
            full1 |= state[row, 1] & free6[1]
            full2 |= state[row, 2] & free6[2]
            full3 |= state[row, 3] & free6[3]
            full4 |= state[row, 4] & free6[4]
            full5 |= state[row, 5] & free6[5]
    if half_mode and count >= need * 2 - 1:
        twice0, twice1, twice2, twice3, twice4, twice5 = 0, 0, 0, 0, 0, 0
        for ii in range(count):
            if packed & (1 << ii):
                continue
            row = odd[ii]
            shared = (
                (twice0 & state[row, 0])
                | (twice1 & state[row, 1])
                | (twice2 & state[row, 2])
                | (twice3 & state[row, 3])
                | (twice4 & state[row, 4])
                | (twice5 & state[row, 5])
            )
            if not shared:
                packed |= 1 << ii
                if pop(packed) == 2 * need - 1:
                    return 0, packed
                twice0 |= state[row, 0] & full0
                twice1 |= state[row, 1] & full1
                twice2 |= state[row, 2] & full2
                twice3 |= state[row, 3] & full3
                twice4 |= state[row, 4] & full4
                twice5 |= state[row, 5] & full5
                full0 |= state[row, 0] & free6[0]
                full1 |= state[row, 1] & free6[1]
                full2 |= state[row, 2] & free6[2]
                full3 |= state[row, 3] & free6[3]
                full4 |= state[row, 4] & free6[4]
                full5 |= state[row, 5] & free6[5]
    return 0, 0


@njit(cache=True, inline="always")
def encode(out, index, num):
    out[index] = (num & 127) | ((num >= 128) << 7)
    out[index + 1] = num >> 7
    return index + 1 + (num >= 128)


@njit(cache=True, inline="always")
def emit(out, offset, active, whole, half):
    if half:
        out[offset] = 33
        out[offset + 1] = 2
        out[offset + 2] = pop(whole | half)
        offset += 3
    else:
        out[offset] = 32
        out[offset + 1] = pop(whole)
        offset += 2
    while whole:
        offset = encode(out, offset, active[bit_index(whole)])
        if half:
            out[offset] = 2
            offset += 1
        whole &= whole - 1
    while half:
        offset = encode(out, offset, active[bit_index(half)])
        out[offset] = 1
        offset += 1
        half &= half - 1
    return offset


@njit(cache=True, inline="always")
def conflicts(odd, count, free, joint, edges, higher, common):
    for ii in range(count):
        row = odd[ii]
        unused = free[row]
        linked, once, twice = 0, 0, 0
        for jj in range(ii):
            cross = unused & joint[row, odd[jj]]
            edges[jj] |= (cross != 0) << ii
            linked |= (cross != 0) << jj
            twice |= once & cross
            once |= cross
        edges[ii] = linked
        higher[ii] = twice
        common[ii] = once
    return


@njit(cache=True, inline="always")
def peel(edges, mask, need):
    while pop(mask) > need:
        stage = mask
        biggest = 0
        drop = 0
        while stage:
            idx = bit_index(stage)
            value = pop(edges[idx] & mask)
            if value > biggest:
                biggest, drop = value, idx
            stage &= stage - 1
        if biggest == 0:
            while pop(mask) > need:
                mask &= mask - 1
            break
        mask ^= 1 << drop
    return mask


@njit(cache=True, inline="always")
def collect(odd, selected, edges, rows, free, joint, chain, limit, half):
    length = 0
    while selected:
        idx = bit_index(selected)
        row = odd[idx]
        selected &= selected - 1
        links = selected & edges[idx]
        once, twice = 0, 0
        while links:
            overlap = joint[row, odd[bit_index(links)]]
            twice |= once & overlap
            once |= overlap
            links &= links - 1
        bits = (twice if half else once) & free[row]
        while bits:
            col = rows[row, bit_index(bits)]
            found = False
            for jj in range(length):
                if chain[jj] == col:
                    found = True
                    break
            if not found:
                if length == limit:
                    return limit + 1
                chain[length] = col
                length += 1
            bits &= bits - 1
    return length


@njit(cache=True, inline="always")
def cascade(odd, count, need, free, rows, joint, chain, aux, cfg, whole, length):
    edges, higher, temp, pos, hits, price, common = aux
    rest, fixed, half = (1 << count) - 1, 0, 0
    while rest:
        scan = rest
        maxdeg, best, delete = -1, -1, -1
        triples = 0
        while scan:
            idx = bit_index(scan)
            scan &= scan - 1
            neighbors = edges[idx] & rest
            score = pop(neighbors)
            if score < 2:
                fixed |= 1 << idx
                rest ^= neighbors | (1 << idx)
                if pop(fixed) == need:
                    return fixed, 0, 0
                best = -1
                break
            if score > maxdeg:
                maxdeg, best = score, idx
            if higher[idx]:
                triples |= 1 << idx
        if best < 0:
            continue
        required = 2 * (need - pop(fixed)) - 1
        slack = pop(rest) - required
        if slack < 0:
            break
        if not triples:
            while pop(rest) > required:
                rest &= rest - 1
            return fixed, rest, 0
        for jj in range(count):
            temp[jj] = 0
        maxdeg, cost = 0, 0
        while triples:
            idx = bit_index(triples)
            triples &= triples - 1
            row = odd[idx]
            overlap = higher[idx]
            while overlap:
                bit = overlap & -overlap
                overlap ^= bit
                links = edges[idx] & rest & ((1 << idx) - 1)
                mask = 1 << idx
                while links:
                    jj = bit_index(links)
                    if joint[row, odd[jj]] & bit:
                        mask |= 1 << jj
                    links &= links - 1
                if pop(mask) < 3:
                    continue
                if cost < length:
                    col = rows[row, bit_index(bit)]
                    fresh = True
                    for jj in range(cost):
                        if hits[jj] == col:
                            fresh = False
                            break
                    if fresh:
                        hits[cost] = col
                        cost += 1
                if slack > 0:
                    while mask:
                        ii = bit_index(mask)
                        temp[ii] += 16
                        key = temp[ii] + pop(edges[ii] & rest)
                        if key > maxdeg:
                            maxdeg, delete = key, ii
                        mask &= mask - 1
        if cost == 0:
            while pop(rest) > required:
                rest &= rest - 1
            return fixed, rest, 0
        if not slack:
            if cost < length:
                for jj in range(cost):
                    chain[jj] = hits[jj]
                return fixed, rest, cost
            break
        rest ^= 1 << delete
    return whole, half, length


@njit(cache=True, inline="always")
def pack(odd, count, need, free, rows, joint, chain, aux, cfg):
    edges, higher, temp, pos, hits, price, common = aux
    if count < need:
        return 0, 0, 1000
    conflicts(odd, count, free, joint, edges, higher, common)
    mask = peel(edges, (1 << count) - 1, need)
    length = collect(odd, mask, edges, rows, free, joint, chain, 62, False)
    if length:
        return cascade(odd, count, need, free, rows, joint, chain, aux, cfg, mask, length)
    return mask, 0, length


@register_jitable(cache=True, no_cfunc_wrapper=True)
def choose(odd, count, free, layout, joint, aux, cfg, depth, chain, length):
    rows, cols, degree, width = layout
    edges, higher, temp, pos, hits, price, common = aux
    best, chosen = 1e40, -1
    for ii in range(count):
        pos[odd[ii]] = 1
    for ii in range(-1 if length <= cfg[6] else 0, count):
        row = odd[max(0, ii)]
        cost = 0.0
        places = free[row] if ii >= 0 else (1 << length) - 1
        while places:
            bit = bit_index(places)
            col = rows[row, bit] if ii >= 0 else chain[bit]
            places &= places - 1
            hit, change = 0, 0
            for jj in range(degree[col]):
                neighbor = cols[col, jj]
                hit += pos[neighbor]
                if depth <= cfg[2]:
                    total = 0
                    for kk in range(count):
                        if neighbor != odd[kk]:
                            total += pop(joint[neighbor, odd[kk]] & free[neighbor])
                    change += total * (1 - 2 * pos[neighbor])
            if depth <= cfg[2]:
                change -= hit * (degree[col] + 1 - 2 * hit)
            cost += 2.0 ** (cfg[3] * (hit - 1) + cfg[4] * change - cfg[5] * (degree[col] - 4))
            if cost >= best:
                break
        if ii < 0:
            best = cost * cfg[8]
        elif cost < best:
            best, chosen = cost, row
    for ii in range(count):
        pos[odd[ii]] = 0
    return chosen


@njit(cache=True, no_cfunc_wrapper=True)
def prepare(layout, order):
    rows, cols, degree, width = layout
    count = len(cols)
    lanes = np.zeros((count, len(rows)), np.int64)
    for col in range(count):
        for jj in range(degree[col]):
            via = cols[col, jj]
            for kk in range(width[via]):
                other = rows[via, kk]
                if col == other:
                    continue
                for tt in range(degree[other]):
                    target = cols[other, tt]
                    if target != via:
                        slot = 0
                        while rows[target, slot] != other:
                            slot += 1
                        lanes[col, target] |= (1 << slot) | ((lanes[col, target] & (1 << slot)) << 16)
        for jj in range(degree[col]):
            lanes[col, cols[col, jj]] = 0
    return lanes


@njit(cache=True, no_cfunc_wrapper=True)
def rates(cfg, degree):
    guide = np.empty((int(degree.max()) + 1, 32, 128), np.float64)
    for weight in range(guide.shape[0]):
        for hit in range(32):
            for gain in range(128):
                power = cfg[21] * (hit - 1) - cfg[22] * (weight - 5) + cfg[23] * (gain - 32)
                guide[weight, hit, gain] = 2.0 ** min(40, max(-30, power))
    discount = np.empty(32)
    for hit in range(32):
        discount[hit] = 2.0 ** (-cfg[25] * max(0, hit - 1) - cfg[26])
    return guide, discount


@njit(cache=True, inline="always")
def cost_sum(line, total, costs, discount, order, sort):
    value = 0.0
    for pos in range(total - 1, -1, -1):
        col = line[pos]
        value = costs[col] + discount[col] * value
    return value


@njit(cache=True, inline="always")
def insert(line, end, col, priority):
    while end and priority[col] < priority[line[end - 1]]:
        line[end] = line[end - 1]
        end -= 1
    line[end] = col


@register_jitable(cache=True, _nrt=False, no_cfunc_wrapper=True)
def lane_choice(odd, size, free, layout, joint, aux, cfg, chain, length, depth, need, model, scratch):
    rows, cols, degree, width = layout
    edges, higher, temp, pos, hits, index, common = aux
    lanes, guide, factors = model
    costs, discount, priority, danger, delta, removal, counts, batch = scratch
    best = 1.0e30
    chosen = -2
    winner = length
    use_rows = length > cfg[6] or length >= cfg[19]
    weighted = size > need and depth <= cfg[27] and length <= 62
    for ii in range(size):
        row = odd[ii]
        counts[ii] = pop(edges[ii]) if size >= need else 0
        batch[ii] = free[row] * 65537
        if size < need:
            for kk in range(size):
                if ii != kk:
                    counts[ii] += int((joint[row, odd[kk]] & free[row]) != 0)
        pos[row] = 1 << ii
        danger[ii] = 0.0
    for ii in range(size):
        row = odd[ii]
        places = free[row] if use_rows else common[ii]
        count = 0
        partial = 0.0
        factor = 1.0
        while places:
            slot = bit_index(places)
            col = rows[row, slot]
            places &= places - 1
            if not index[col]:
                mask = 0
                for jj in range(degree[col]):
                    mask |= pos[cols[col, jj]]
                hit = pop(mask)
                change = 0
                for kk in range(size):
                    change += pop(lanes[col, odd[kk]] & batch[kk])
                other = mask
                loss = 0
                while other:
                    loss += counts[bit_index(other)] - hit + 1
                    other &= other - 1
                change -= int(cfg[24] * loss)
                index[col] = mask
                cost = guide[degree[col], hit, min(127, max(0, change + 32))]
                costs[col] = cost
                discount[col] = factors[hit]
                priority[col] = cost / max(1.0e-6, 1.0 - factors[hit])
                if weighted and hit >= 2:
                    risk = cost / (1.0 + cfg[28] * (hit - 2))
                    delta[col] = risk
                    while mask:
                        danger[bit_index(mask)] += risk
                        mask &= mask - 1
            if use_rows:
                partial += factor * costs[col]
                factor *= discount[col]
                if cfg[30]:
                    insert(removal, count, col, priority)
                else:
                    removal[count] = col
                count += 1
                if partial >= best and not cfg[30] and not weighted and length > cfg[6]:
                    break
        if use_rows:
            cost = cost_sum(removal, count, costs, discount, priority, True) if cfg[30] else partial
            if cost < best:
                best, chosen, winner = cost, ii, count
                for jj in range(count):
                    temp[jj] = removal[jj]
    if length <= cfg[6]:
        for jj in range(length):
            insert(removal, jj, chain[jj], priority)
        cost = cfg[29] * cost_sum(removal, length, costs, discount, priority, True)
        if cost < best:
            best, chosen, winner = cost, -2, length
            for jj in range(length):
                temp[jj] = removal[jj]
    live = (1 << size) - 1
    if weighted:
        while pop(live) > need:
            scan, worst, drop = live, -1.0, 0
            while scan:
                idx = bit_index(scan)
                scan &= scan - 1
                if danger[idx] > worst:
                    worst = danger[idx]
                    drop = idx
            live ^= 1 << drop
            row = odd[drop]
            places = free[row]
            while places:
                col = rows[row, bit_index(places)]
                places &= places - 1
                mask = index[col] & live
                if mask and not mask & (mask - 1):
                    danger[bit_index(mask)] -= delta[col]
        count, scan = 0, live
        while scan and count <= cfg[6]:
            idx = bit_index(scan)
            scan &= scan - 1
            row = odd[idx]
            places = common[idx]
            while places and count <= cfg[6]:
                col = rows[row, bit_index(places)]
                places &= places - 1
                if index[col] & scan or pop(index[col] & live) < 2:
                    continue
                insert(removal, count, col, priority)
                count += 1
        if count <= cfg[6]:
            cost = cfg[29] * cost_sum(removal, count, costs, discount, priority, True)
            if cost < best:
                chosen, winner = -1, count
                for jj in range(count):
                    temp[jj] = removal[jj]
    for jj in range(winner):
        chain[jj] = temp[jj]
    for ii in range(size):
        row = odd[ii]
        pos[row] = 0
        places = free[row] if use_rows else common[ii]
        while places:
            col = rows[row, bit_index(places)]
            places &= places - 1
            index[col] = 0
    return chosen, winner, live
