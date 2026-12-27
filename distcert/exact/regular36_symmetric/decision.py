"""The choice of record at an open node of the regular36_symmetric search.

decide either closes the node by a packing of disjoint odd checks, possibly completed with extra checks from the bank
(single, replace, find_triple), or chooses a qubit or an odd check to branch on by a weighted score. prepare builds the
incidence tables that decide uses.
"""

import numpy as np
from numba.extending import register_jitable
from numba import njit
from .periphery import pop


@njit(cache=True, inline="always")
def low(mask):
    return pop(np.uint64((mask & -mask) - 1))


@njit(cache=True, no_cfunc_wrapper=True)
def prepare(rows, cols, grows, gcols):
    height = len(rows)
    positions = np.empty_like(cols, dtype=np.uint8)
    weights = np.empty_like(cols, dtype=np.uint8)
    shared = np.zeros((height, height), np.uint8)
    paths = np.zeros((height, height), np.uint8)
    routes = np.zeros((height, height), np.uint32)
    relation = np.zeros((len(cols), height), np.uint8)
    for vertex in range(len(cols)):
        for index in range(3):
            gidx = gcols[vertex, index]
            weights[vertex, index] = 1 if grows[gidx, 0] == vertex else 2
            row = cols[vertex, index]
            relation[vertex, row] = 1 << index
            for pos in range(6):
                if rows[row, pos] == vertex:
                    positions[vertex, index] = 1 << pos
                    for other in cols[vertex]:
                        if other == row:
                            continue
                        shared[row, other] |= 1 << pos
                        for end in rows[other]:
                            if end == vertex:
                                continue
                            for target in cols[end]:
                                if target != other:
                                    paths[row, target] |= 1 << pos
                                    routes[row, target] += 1 << (5 * pos)
    distance = np.full(height, 100, np.int32)
    distance[cols[0]] = 0
    for radius in range(8):
        for row in range(height):
            if distance[row] == radius:
                for vertex in rows[row]:
                    for target in cols[vertex]:
                        distance[target] = min(distance[target], radius + 1)
    packed = shared.astype(np.uint16) | (shared.T.astype(np.uint16) << 8)
    return positions, weights, packed, paths, relation, routes, distance


@njit(cache=True, inline="always")
def free_at(vertex, cols, positions, free):
    return free[cols[vertex, 0]] & positions[vertex, 0]


@register_jitable(cache=True, no_cfunc_wrapper=True)
def find_triple(bank, active, count, free, rows, cols, positions, repeated, trial, marks, attachments):
    parity, percol, meet, multiple, common = bank
    for block in range((len(common) + 63) // 64):
        odd = np.uint64(0)
        once = np.uint64(0)
        twice = np.uint64(0)
        for idx in range(count):
            row = active[idx]
            odd ^= parity[row, block]
            mask = free[row]
            here = meet[row, mask, block]
            twice |= (here & once) | multiple[row, mask, block]
            once |= here
        trial[block] = odd & ~once
        trial[block + 4] = odd & once & ~twice
    found = 0
    saved = -2
    for block in range(8 if repeated < 0 else 4):
        if block == 4 and saved >= 0:
            break
        if (block % 4) * 64 >= len(common):
            continue
        live = trial[block]
        while live:
            extra = (block % 4) * 64 + pop((live & (np.uint64(0) - live)) - np.uint64(1))
            live &= live - np.uint64(1)
            cross = repeated
            if block >= 4:
                for idx in range(count):
                    row = active[idx]
                    if meet[row, free[row], block - 4] & (np.uint64(1) << np.uint64(extra % 64)):
                        mask = free[row]
                        while mask:
                            vertex = rows[row, low(mask)]
                            mask &= mask - 1
                            if percol[vertex, block - 4] & (np.uint64(1) << np.uint64(extra % 64)):
                                cross = vertex
                                break
                        break
            for prev in range(found):
                left = marks[prev, 0]
                collision = marks[prev, 1]
                if cross >= 0 and collision >= 0 and collision != cross:
                    continue
                collision = max(collision, cross)
                overlap = common[extra, left]
                if overlap == -2:
                    continue
                if overlap >= 0 and free_at(overlap, cols, positions, free):
                    if collision >= 0 and overlap != collision:
                        continue
                    collision = overlap
                for before in range(prev):
                    right = marks[before, 0]
                    other = marks[before, 1]
                    if other >= 0 and collision >= 0 and collision != other:
                        continue
                    clash = max(collision, other)
                    for endpoint in (np.int64(left), np.int64(extra)):
                        overlap = common[endpoint, right]
                        if overlap == -2:
                            clash = -2
                            break
                        if overlap >= 0 and free_at(overlap, cols, positions, free):
                            if clash >= 0 and overlap != clash:
                                clash = -2
                                break
                            clash = overlap
                    if clash != -2:
                        attachments[0] = len(rows) + left
                        attachments[1] = len(rows) + right
                        attachments[2] = len(rows) + extra
                        if clash < 0 or repeated >= 0 or block >= 4:
                            return clash
                        saved = clash
            if found < len(marks):
                marks[found, 0] = extra
                marks[found, 1] = cross
                found += 1
    return saved


@register_jitable(cache=True, no_cfunc_wrapper=True)
def single(bank, active, count, free, rows, cols, positions, conflicts, chain, length, output, limit):
    parity, percol, meet, multiple, common = bank
    best = limit + 1
    winner = -1
    for block in range((len(common) + 63) // 64):
        odd = np.uint64(0)
        once = np.uint64(0)
        twice = np.uint64(0)
        for idx in range(count):
            row = active[idx]
            odd ^= parity[row, block]
            mask = free[row] & ~conflicts[idx]
            here = meet[row, mask, block]
            twice |= (here & once) | multiple[row, mask, block]
            once |= here
        valid = odd & ~once
        if valid:
            winner = block * 64 + pop((valid & (np.uint64(0) - valid)) - np.uint64(1))
            best = length
            break
        if length + 1 < best:
            valid = odd & ~twice
            if valid:
                winner = block * 64 + pop((valid & (np.uint64(0) - valid)) - np.uint64(1))
                best = length + 1
        if best > 2 and length == 0:
            triple = np.uint64(0)
            double = np.uint64(0)
            more = np.uint64(0)
            for idx in range(count):
                row = active[idx]
                mask = free[row]
                while mask:
                    vertex = rows[row, low(mask)]
                    mask &= mask - 1
                    term = percol[vertex, block]
                    triple |= double & term
                    double |= more & term
                    more |= term
            valid = odd & ~triple
            if valid:
                winner = block * 64 + pop((valid & (np.uint64(0) - valid)) - np.uint64(1))
                best = 2
    if winner < 0:
        return -1
    block = winner // 64
    bit = np.uint64(1) << np.uint64(winner % 64)
    if best > length:
        for idx in range(count):
            row = active[idx]
            mask = free[row] & ~conflicts[idx]
            if meet[row, mask, block] & bit:
                while mask:
                    vertex = rows[row, low(mask)]
                    mask &= mask - 1
                    if percol[vertex, block] & bit:
                        chain[length] = vertex
                        length += 1
    output[count] = len(rows) + winner
    return length


@register_jitable(cache=True, no_cfunc_wrapper=True)
def replace(bank, active, count, free, rows, cols, positions, conflicts, output, marks, candidates):
    parity, percol, meet, multiple, common = bank
    first = -1
    last = -1
    for idx in range(count):
        if conflicts[idx]:
            if first == -1:
                first = idx
            elif last == -1:
                last = idx
            else:
                return False
    if last == -1:
        return False
    for block in range(4):
        odd = np.uint64(0)
        busy = np.uint64(0)
        for idx in range(count):
            row = active[idx]
            odd ^= parity[row, block]
            if not conflicts[idx]:
                busy |= meet[row, free[row], block]
        left = active[first]
        right = active[last]
        for side in range(2):
            row = left if side else right
            valid = odd & ~busy & ~meet[row, free[row], block]
            candidates[4 * side + block] = valid
    for side in range(2):
        omit = last if side else first
        found = 0
        for block in range(4):
            valid = candidates[4 * side + block]
            while valid:
                item = 64 * block + pop((valid & (np.uint64(0) - valid)) - np.uint64(1))
                valid &= valid - np.uint64(1)
                for prev in range(found):
                    other = marks[prev, 0]
                    collision = common[item, other]
                    if collision == -1 or (collision >= 0 and not free_at(collision, cols, positions, free)):
                        for index in range(count):
                            output[index] = active[index]
                        output[omit] = len(rows) + item
                        output[count] = len(rows) + other
                        return True
                if found < len(marks):
                    marks[found, 0] = item
                    found += 1
    return False


@njit(cache=True, inline="always")
def decide(
    budget,
    active,
    count,
    free,
    blocked,
    tables,
    board,
    bank,
    chain,
    output,
    scratch,
    trial,
    marks,
    options,
    neighbors,
    loads,
):
    rows, cols, grows, gcols = board
    positions, weights, shared, paths, relation, routes, distance = tables
    conflicts, taken = scratch
    gap = budget - count
    length = 0
    for idx in range(count):
        conflicts[idx] = 0
    for idx in range(count):
        row = active[idx]
        mask = 0
        for nxt in range(idx + 1, count):
            peer = active[nxt]
            joint = shared[row, peer]
            conflicts[nxt] |= joint >> 8
            mask |= joint
        prior = conflicts[idx]
        conflicts[idx] = free[row] & (prior | mask)
        mask &= free[row] & ~prior
        while mask:
            chain[length] = rows[row, low(mask)]
            mask &= mask - 1
            length += 1
    if gap < 0:
        if length <= 1:
            off = 0
            hit = False
            for idx in range(count):
                if conflicts[idx] and hit:
                    continue
                hit |= conflicts[idx] != 0
                output[off] = active[idx]
                off += 1
            if off > budget:
                return 0
        for idx in range(count):
            taken[idx] = 0
        for step in range(-gap - 1):
            least = -1
            high = 0
            for idx in range(count):
                score = pop(np.uint64(conflicts[idx]))
                if score > high:
                    high = score
                    least = idx
            if least < 0:
                break
            taken[least] = 1
            conflicts[least] = 0
            for idx in range(count):
                if conflicts[idx] and shared[active[idx], active[least]]:
                    mask = 0
                    for peer in range(count):
                        if not taken[peer]:
                            mask |= shared[active[idx], active[peer]]
                    conflicts[idx] &= mask
        length = 0
        chosen = 0
        for idx in range(count):
            if not taken[idx]:
                row = active[idx]
                mask = conflicts[idx]
                for prev in range(chosen):
                    mask &= ~shared[row, output[prev]]
                while mask:
                    chain[length] = rows[row, low(mask)]
                    mask &= mask - 1
                    length += 1
                output[chosen] = row
                chosen += 1
                if chosen == budget + 1:
                    break
        if length <= 4:
            return length
    elif len(bank[4]) and (gap == 0 or gap == 2):
        result = -1
        if gap == 0 and length == 1 and options[16]:
            if replace(bank, active, count, free, rows, cols, positions, conflicts, output, marks, trial):
                return 0
        if gap == 0 and length <= options[0]:
            result = single(
                bank, active, count, free, rows, cols, positions, conflicts, chain, length, output, options[0]
            )
        if gap == 2 and length <= 1 and options[1]:
            clash = find_triple(
                bank,
                active,
                count,
                free,
                rows,
                cols,
                positions,
                chain[0] if length else -1,
                trial,
                marks,
                output[count:],
            )
            if clash != -2:
                result = 0 if clash < 0 else 1
                chain[0] = clash
        if result >= 0:
            for idx in range(count):
                output[idx] = active[idx]
            return result
    if length and gap >= options[7] and options[6]:
        trial_col = -1
        highest = -1
        for idx in range(length):
            vertex = chain[idx]
            score = 0
            for pos in range(3):
                row = cols[vertex, pos]
                if blocked[row] & positions[vertex, pos]:
                    score += 10
                score += pop(np.uint64(free[row] & ~blocked[row]))
            if score >= options[6] and score > highest:
                trial_col = vertex
                highest = score
        if trial_col >= 0:
            chain[0] = trial_col
            return 100
    best = 1000000
    pick = -1
    preserve = options[29] and gap >= options[30]
    if preserve:
        loads.fill(0)
        for idx in range(count):
            row = active[idx]
            for pos in range(6):
                step = (free[row] >> pos) & 1
                loads[neighbors[row, pos, 0]] += step
                loads[neighbors[row, pos, 1]] += step
    for idx in range(count):
        row = active[idx]
        live = free[row] & ~blocked[row]
        near = 0
        many = 0
        for other in range(count):
            dest = active[other]
            near |= paths[row, dest]
            many += routes[row, dest]
        price = (
            options[2] * pop(np.uint64(live))
            - options[3] * pop(np.uint64(conflicts[idx] & live))
            + options[4] * pop(np.uint64(near & live))
            + options[5] * pop(np.uint64(free[row]))
        )
        price += options[12] * idx + options[13] * distance[row]
        if preserve:
            missing = 0
            for pos in range(6):
                missing |= (int(loads[neighbors[row, pos, 0]] > 1) & int(loads[neighbors[row, pos, 1]] > 1)) << pos
            price += options[29] * int((missing & free[row]) == 0)
        if options[9] or options[11]:
            while live:
                pos = low(live)
                live &= live - 1
                num = (many >> (5 * pos)) & 31
                price += options[9] * num
                price += options[11] * int(num >= 2)
        if price < best:
            best = price
            pick = row
    return -1 - pick
