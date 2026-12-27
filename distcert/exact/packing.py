"""Packing closures and branching choices of the depth-first proof searches, with checks and overlaps as bit masks.

pack chooses enough odd checks with few overlaps on the free qubits and returns the qubits where they overlap, which
are branched on before the packing closes the node; halves and cascade look for cheaper alternatives that give some
checks weight one half (a fractional packing), and reprice compares the alternatives by estimated cost. choose and
forecast decide whether to branch on an odd check instead, and emit writes the CLOSE_PACK or CLOSE_LP record.
"""

import numpy as np
from numba.extending import register_jitable
from numba import njit
from .structure import bit_index, pop


@njit(cache=True, inline="always")
def encode(out, index, num):
    if num >= 128:
        out[index] = (num & 127) | 128
        num >>= 7
        index += 1
        if num >= 128:
            out[index] = (num & 127) | 128
            num >>= 7
            index += 1
    out[index] = num
    return index + 1


@register_jitable(cache=True, no_cfunc_wrapper=True)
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


@register_jitable(cache=True, no_cfunc_wrapper=True)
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


@register_jitable(cache=True, no_cfunc_wrapper=True)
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


@njit(cache=True, no_cfunc_wrapper=True)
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


@register_jitable(cache=True, no_cfunc_wrapper=True)
def halves(odd, count, edges, higher, rows, free, joint, chain, temp, need, limit, pos):
    full = (1 << count) - 1
    scan, rest, fixed = full, full, 0
    while scan:
        idx = bit_index(scan)
        scan &= scan - 1
        neigh = edges[idx] & rest
        if not neigh & (neigh - 1):
            fixed |= 1 << idx
            rest ^= neigh | (1 << idx)
            scan = rest
    required = 2 * (need - pop(fixed)) - 1
    if required < 1:
        return peel(edges, fixed, need), 0, 0
    if pop(rest) < required:
        return 0, 0, limit + 1
    places = 0
    scan = rest
    while scan:
        idx = bit_index(scan)
        scan &= scan - 1
        if higher[idx]:
            places |= 1 << idx
    while pop(rest) > required and places:
        busy = np.int64(0)
        for ii in range(count):
            temp[ii] = 0
        scan = places & rest
        while scan:
            idx = bit_index(scan)
            scan &= scan - 1
            row = odd[idx]
            bits = higher[idx]
            while bits:
                bit = bits & -bits
                bits ^= bit
                domain = edges[idx] & rest & ((1 << idx) - 1)
                mask = 1 << idx
                while domain:
                    jj = bit_index(domain)
                    if joint[row, odd[jj]] & bit:
                        mask |= 1 << jj
                    domain &= domain - 1
                if pop(mask) >= 3:
                    busy |= mask
                    while mask:
                        temp[bit_index(mask)] += 1
                        mask &= mask - 1
        if not busy:
            places = 0
            break
        drop, score = 0, 0
        while busy:
            ii = bit_index(busy)
            if temp[ii] > score:
                drop, score = ii, temp[ii]
            busy &= busy - 1
        rest ^= 1 << drop
    while pop(rest) > required:
        rest &= rest - 1
    length = 0
    if places:
        length = collect(odd, rest, edges, rows, free, joint, temp, limit, True)
        if length <= limit:
            for jj in range(length):
                chain[jj] = temp[jj]
    return fixed, rest, length


@register_jitable(cache=True, no_cfunc_wrapper=True)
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


@register_jitable(cache=True, no_cfunc_wrapper=True)
def rank_only(odd, count, free, layout, joint, chain, aux, cfg, length, costs, paths):
    rows, cols, degree, width = layout
    edges, higher, temp, pos, hits, price, common = aux
    for ii in range(count):
        pos[odd[ii]] = 1 << ii
    for at in range(length):
        col = chain[at]
        if cfg[16] >= 3:
            hitmask, change, isolated, added = predict(col, cols, odd, count, edges, pos, free, paths)
            cost = cfg[11] * (pop(hitmask) - 2) + cfg[12] * change - cfg[17] * isolated
            slot = at
            while slot and costs[slot - 1] > cost:
                costs[slot] = costs[slot - 1]
                chain[slot] = chain[slot - 1]
                slot -= 1
            costs[slot], chain[slot] = cost, col
            continue
        hitmask, change, gains = 0, 0, 0
        for jj in range(degree[col]):
            row = cols[col, jj]
            if pos[row]:
                hitmask |= pos[row]
            else:
                new = 0
                for kk in range(count):
                    new |= ((joint[row, odd[kk]] & free[row]) != 0) << kk
                gains |= new
                change += pop(new)
        touched = pop(hitmask)
        change -= touched * (degree[col] - touched)
        scan, loses = hitmask, 0
        while scan:
            idx = bit_index(scan)
            scan &= scan - 1
            loses |= edges[idx]
            change -= pop(edges[idx] & ~hitmask)
        scan = (gains ^ loses) & ~hitmask
        isolated = 0
        while scan:
            idx = bit_index(scan)
            isolated += (1 - 2 * ((loses >> idx) & 1)) * (not (edges[idx] & ~hitmask))
            scan &= scan - 1
        cost = cfg[11] * (touched - 2) + cfg[12] * change + cfg[17] * isolated
        slot = at
        while slot and costs[slot - 1] > cost:
            costs[slot] = costs[slot - 1]
            chain[slot] = chain[slot - 1]
            slot -= 1
        costs[slot], chain[slot] = cost, col
    for ii in range(count):
        pos[odd[ii]] = 0


@register_jitable(cache=True, no_cfunc_wrapper=True)
def reprice(odd, count, need, free, layout, joint, chain, aux, cfg, whole, half, length, work, costs, paths):
    if count == need:
        if length > 1:
            rank_only(odd, count, free, layout, joint, chain, aux, cfg, length, costs, paths)
        return whole, half, length
    rows, cols, degree, width = layout
    edges, higher, temp, pos, hits, price, common = aux
    total = 0
    for ii in range(count):
        row = odd[ii]
        pos[row] = 1 << ii
        intersection = common[ii]
        while intersection:
            col = rows[row, bit_index(intersection)]
            intersection &= intersection - 1
            if not price[col] and total < 64:
                price[col] = total + 1
                temp[total] = col
                total += 1
    for ii in range(count):
        hits[ii] = 0
        costs[ii] = 0.0
    for slot in range(total):
        col = temp[slot]
        hitmask = 0
        if cfg[16] < 3:
            for jj in range(degree[col]):
                hitmask |= pos[cols[col, jj]]
        hit = pop(hitmask)
        change = 0
        boost = 0.0
        if cfg[16] >= 3:
            hitmask, change, isolated, added = predict(col, cols, odd, count, edges, pos, free, paths)
            hit = pop(hitmask)
            boost = -cfg[17] * isolated - cfg[27] * added
        elif cfg[16] >= 2:
            keep = ((1 << count) - 1) ^ hitmask
            loses = 0
            live = hitmask
            while live:
                idx = bit_index(live)
                live &= live - 1
                loses |= edges[idx]
                change -= pop(edges[idx] & keep)
            gains = 0
            for jj in range(degree[col]):
                row = cols[col, jj]
                if not pos[row]:
                    new = 0
                    places = free[row]
                    for kk in range(count):
                        overlap = joint[row, odd[kk]] & places
                        new |= (overlap != 0) << kk
                    change += pop(new & keep)
                    gains |= new
            live = (gains ^ loses) & keep
            isolated = 0
            while live:
                idx = bit_index(live)
                isolated += (1 - 2 * ((loses >> idx) & 1)) * (not (edges[idx] & keep))
                live &= live - 1
            boost = cfg[17] * isolated
        elif cfg[16]:
            for kk in range(count):
                change += paths[col, odd[kk]]
            live = hitmask
            while live:
                idx = bit_index(live)
                live &= live - 1
                change -= 2 * pop(edges[idx] & ~hitmask)
        else:
            for jj in range(degree[col]):
                row = cols[col, jj]
                if pos[row]:
                    change -= pop(edges[bit_index(pos[row])] & ~hitmask)
                else:
                    for kk in range(count):
                        if not (hitmask & (1 << kk)):
                            change += pop(joint[row, odd[kk]] & free[row])
        cost = 2.0 ** (cfg[11] * (hit - 2) + cfg[12] * change - cfg[5] * (degree[col] - 4) + boost)
        work[slot, 0] = cost
        work[slot, 1] = cost if hit <= 2 else cost * cfg[13]
        while hitmask:
            idx = bit_index(hitmask)
            hitmask &= hitmask - 1
            hits[idx] |= np.int64(np.uint64(1) << np.uint64(slot))
            costs[idx] += work[slot, 1]
    best = 0.0
    original = 0
    for jj in range(length):
        wherever = price[chain[jj]]
        if wherever == 0:
            best = -1.0
            break
        best += work[wherever - 1, 0]
        original |= 1 << (wherever - 1)
    for ii in range(count):
        pos[odd[ii]] = 0
    for jj in range(total):
        price[temp[jj]] = 0
    if best <= 0 or total == 64:
        return whole, half, length
    mask = (1 << count) - 1
    extra = (1 << total) - 1
    for step in range(count - need):
        score, drop = -1.0, 0
        scan = mask
        while scan:
            ii = bit_index(scan)
            scan &= scan - 1
            if costs[ii] > score:
                score, drop = costs[ii], ii
        mask ^= 1 << drop
        load, new = 0, 0
        scan = mask
        while scan:
            ii = bit_index(scan)
            scan &= scan - 1
            new |= load & hits[ii]
            load |= hits[ii]
        if not new:
            while pop(mask) > need:
                mask &= mask - 1
            return mask, 0, 0
        removed = extra ^ new
        extra = new
        if removed:
            scan = mask & edges[drop]
            while scan:
                ii = bit_index(scan)
                scan &= scan - 1
                diff = hits[ii] & removed
                while diff:
                    costs[ii] -= work[bit_index(diff), 1]
                    diff &= diff - 1
    cost, bits = 0.0, extra
    while bits:
        cost += work[bit_index(bits), 0]
        bits &= bits - 1
    if cost >= best or pop(extra) > cfg[6]:
        if length <= 1 or not cfg[20]:
            return whole, half, length
        extra = original
        mask = whole
    else:
        half = 0
    length = 0
    while extra:
        slot = bit_index(extra)
        extra &= extra - 1
        at = length
        while at > 0 and costs[at - 1] > work[slot, 0]:
            costs[at] = costs[at - 1]
            chain[at] = chain[at - 1]
            at -= 1
        costs[at] = work[slot, 0]
        chain[at] = temp[slot]
        length += 1
    return mask, half, length


@register_jitable(cache=True, no_cfunc_wrapper=True)
def pack(odd, count, need, free, rows, joint, chain, aux, cfg):
    edges, higher, temp, pos, hits, price, common = aux
    if count < need:
        return 0, 0, 1000
    conflicts(odd, count, free, joint, edges, higher, common)
    mask = peel(edges, (1 << count) - 1, need)
    length = collect(odd, mask, edges, rows, free, joint, chain, 62, False)
    if count == need:
        return mask, 0, length
    if length and cfg[0] == 2:
        return cascade(odd, count, need, free, rows, joint, chain, aux, cfg, mask, length)
    if length and cfg[0]:
        fixed, half, other = halves(
            odd, count, edges, higher, rows, free, joint, chain, temp, need, min(length - 1, 62), pos
        )
        if other < length:
            return fixed, half, other
    return mask, 0, length


@njit(cache=True, inline="always")
def predict(col, cols, odd, count, edges, pos, free, table):
    hitmask = pos[cols[col, 0]] | pos[cols[col, 1]] | pos[cols[col, 2]] | pos[cols[col, 3]]
    change, isolated, gained = 0, 0, 0
    for kk in range(count):
        row = odd[kk]
        paths = pop(table[col, row] & free[row])
        lost = pop(edges[kk] & hitmask)
        stay = ((hitmask >> kk) & 1) - 1
        change += (paths - 2 * lost) & stay
        gained += (paths - lost) & stay
        isolated += int((paths == lost) and not (edges[kk] & ~hitmask)) & stay
        isolated -= not edges[kk]
    return hitmask, change, isolated, max(0, 4 - pop(hitmask) - gained)


@register_jitable(cache=True, no_cfunc_wrapper=True)
def forecast(odd, count, free, layout, joint, aux, cfg, chain, length, table):
    rows, cols, degree, width = layout
    edges, higher, temp, pos, hits, price, common = aux
    conflicts(odd, count, free, joint, edges, higher, common)
    best, chosen = 1e40, -1
    for ii in range(count):
        pos[odd[ii]] = 1 << ii
    for ii in range(-1 if length <= cfg[6] else 0, count):
        row = odd[max(0, ii)]
        cost = 0.0
        places = free[row] if ii >= 0 else (1 << length) - 1
        while places:
            bit = bit_index(places)
            places &= places - 1
            col = rows[row, bit] if ii >= 0 else chain[bit]
            if cfg[26]:
                hitmask, change, isolated, added = predict(col, cols, odd, count, edges, pos, free, table)
                cost += 2.0 ** (cfg[3] * (pop(hitmask) - 1) + cfg[4] * change - cfg[21] * (isolated + added))
                if cost >= best:
                    break
                continue
            hitmask = 0
            for jj in range(degree[col]):
                hitmask |= pos[cols[col, jj]]
            keep = ((1 << count) - 1) ^ hitmask
            loses, change, isolated = 0, 0, 0
            live = hitmask
            while live:
                idx = bit_index(live)
                live &= live - 1
                loses |= edges[idx]
                change -= pop(edges[idx] & keep)
                isolated -= not edges[idx]
            gains = 0
            for jj in range(degree[col]):
                other = cols[col, jj]
                if not pos[other]:
                    new = 0
                    for kk in range(count):
                        overlap = joint[other, odd[kk]] & free[other]
                        new |= (overlap != 0) << kk
                    change += pop(new & keep)
                    gains |= new
                    isolated += not (new & keep)
            live = (gains ^ loses) & keep
            while live:
                idx = bit_index(live)
                isolated += (2 * ((loses >> idx) & 1) - 1) * (not (edges[idx] & keep))
                live &= live - 1
            cost += 2.0 ** (cfg[3] * (pop(hitmask) - 1) + cfg[4] * change - cfg[21] * isolated)
            if cost >= best:
                break
        if ii < 0:
            best = cost * cfg[8]
        elif cost < best:
            best, chosen = cost, row
    for ii in range(count):
        pos[odd[ii]] = 0
    return chosen


@register_jitable(cache=True, no_cfunc_wrapper=True)
def choose(odd, count, free, layout, joint, aux, cfg, depth, chain, length, table):
    if depth <= cfg[2] and cfg[23]:
        return forecast(odd, count, free, layout, joint, aux, cfg, chain, length, table)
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
