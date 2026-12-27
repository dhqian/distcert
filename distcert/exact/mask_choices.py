"""Packing and branching choices at a node of the proof search, with checks stored as bit masks.

attempt, sweep, rotate and buckets look for more odd checks than the remaining budget that are disjoint on the free
qubits, which closes the node by packing, or else for such a set whose overlaps are few qubits; these qubits are
returned for branching before the packing closes the last child. quick_pack, remove and thin also accept sets in which
every free qubit lies in at most two of the checks, which close the node by a fractional packing with weights one half.
preview chooses the odd check to branch on by an estimate of the cost of its children.
"""

import numpy as np
from numba.extending import register_jitable
from numba import njit
from .witness_algebra import bit, popcount, ctz


@njit(cache=True, no_cfunc_wrapper=True)
def masks(rows, size, enabled):
    words = 4 * ((size + 255) // 256) if enabled else 0
    matrix = np.zeros((len(rows), words), np.uint64)
    if words:
        for row in range(len(rows)):
            for pos in range(1, rows[row, 0] + 1):
                col = rows[row, pos]
                matrix[row, col >> 6] |= bit(col)
    return matrix, np.zeros((4, words), np.uint64), np.zeros(64, np.int32)


@njit(inline="always", cache=True)
def attempt(active, count, budget, stored, depth, branch, limit, rotation, matrix, work, temp, words):
    for block in range(words):
        work[1, block] = work[2, block] = np.uint64(0)
    pending = bit(count) - np.uint64(1)
    used = total = 0
    while used <= budget:
        scan = pending
        pick = -1
        best = limit - total
        while scan:
            idx = np.int64(ctz(scan))
            scan &= scan - np.uint64(1)
            pos = rotation - idx
            row = active[pos if pos >= 0 else pos + count]
            cost = 0
            for block in range(words):
                cost += popcount(work[1, block] & matrix[row, block])
            if cost == 0:
                temp[used] = row
                used += 1
                if used > budget:
                    break
                pending ^= bit(idx)
                for block in range(words):
                    work[1, block] |= matrix[row, block] & work[0, block] & ~work[2, block]
            elif cost < best:
                best = cost
                pick = idx
        if used > budget:
            break
        if pick < 0:
            return limit
        pending ^= bit(pick)
        pos = rotation - pick
        row = active[pos if pos >= 0 else pos + count]
        temp[used] = row
        used += 1
        for block in range(words):
            over = matrix[row, block] & work[1, block]
            total += popcount(over)
            work[2, block] |= over
            work[1, block] = (work[1, block] | (matrix[row, block] & work[0, block])) & ~work[2, block]
        if total >= limit:
            return limit
    for pos in range(used):
        stored[depth, pos] = temp[pos]
    if total:
        pos = 0
        for block in range(words):
            field = work[2, block]
            while field:
                branch[depth, pos] = block * 64 + ctz(field)
                pos += 1
                field &= field - np.uint64(1)
    return total


@register_jitable(cache=True, no_cfunc_wrapper=True)
def rotate(active, count, budget, stored, depth, branch, limit, avail, tools, rounds):
    matrix, work, temp = tools
    for idx in range(count):
        row = active[idx]
        limit = min(limit, popcount(np.uint64(avail[row])) - 1)
    best = max(1, limit)
    width = best
    for phase in range(rounds):
        start = count - 1 if not phase else count * phase // rounds
        if matrix.shape[1] == 4:
            best = attempt(active, count, budget, stored, depth, branch, best, start, matrix, work, temp, 4)
        elif matrix.shape[1] == 12:
            best = attempt(active, count, budget, stored, depth, branch, best, start, matrix, work, temp, 12)
        else:
            best = attempt(
                active, count, budget, stored, depth, branch, best, start, matrix, work, temp, matrix.shape[1]
            )
        if not best or (limit <= 1):
            break
    return best if best < width else -1


@njit(inline="always", cache=True)
def projected(col, active, count, location, cols, matrix, work, temp):
    nrows = 0
    offset = col >> 6
    flag = bit(col)
    for idx in range(count):
        row = active[idx]
        temp[nrows] = row
        nrows += (matrix[row, offset] & flag) == 0
    for idx in range(1, cols[col, 0] + 1):
        row = cols[col, idx]
        temp[nrows] = row
        nrows += location[row] < 0
    contact = 2
    for block in range(matrix.shape[1]):
        free = work[0, block]
        if block == offset:
            free &= ~flag
        once = np.uint64(0)
        twice = np.uint64(0)
        triple = np.uint64(0)
        for idx in range(nrows):
            mask = matrix[temp[idx], block]
            triple |= twice & mask
            twice |= once & mask
            once |= mask
        contact += popcount(twice & free) + popcount(triple & free)
    return 0.68**nrows * contact**2


@register_jitable(cache=True, no_cfunc_wrapper=True)
def preview(active, count, location, cols, rows, taken, tools, temp):
    matrix, work, unused = tools
    winner = -1
    best = 1e30
    for idx in range(count):
        row = active[idx]
        free = np.uint64(taken[row])
        cost = 0.0
        while free:
            col = rows[row, ctz(free) + 1]
            cost += projected(col, active, count, location, cols, matrix, work, temp)
            if cost >= best:
                break
            free &= free - np.uint64(1)
        if cost < best:
            best = cost
            winner = row
    return winner


@njit(inline="always", cache=True)
def remove(active, cols, location, count, stored, depth, branch, work, temp, graph, denom, budget, width):
    needed = budget * denom + 1
    used = 0
    for block in range(8):
        field = work[denom + 1, block] & work[0, block]
        if used + popcount(field) > 63:
            return width
        while field:
            temp[used] = block * 64 + ctz(field)
            field &= field - np.uint64(1)
            used += 1
    remaining = bit(count) - np.uint64(1)
    bad = bit(used) - np.uint64(1)
    if count > needed and used > 0:
        for idx in range(count):
            graph[64 + idx] = np.uint64(0)
        for pos in range(used):
            col = temp[pos]
            nodes = np.uint64(0)
            for slot in range(1, cols[col, 0] + 1):
                idx = location[cols[col, slot]]
                if idx >= 0:
                    graph[64 + idx] |= bit(pos)
                    nodes |= bit(idx)
            graph[pos] = nodes
        for step in range(count - needed):
            if not bad:
                break
            worst = 0
            drop = 0
            field = remaining
            while field:
                idx = np.int64(ctz(field))
                cost = popcount(graph[64 + idx] & bad)
                if cost > worst:
                    drop = idx
                    worst = cost
                field &= field - np.uint64(1)
            remaining ^= bit(drop)
            changed = graph[64 + drop] & bad
            while changed:
                idx = ctz(changed)
                if popcount(graph[idx] & remaining) <= denom:
                    bad ^= bit(idx)
                changed &= changed - np.uint64(1)
    if popcount(bad) >= width:
        return width
    for idx in range(needed):
        stored[depth, idx] = active[ctz(remaining)]
        remaining &= remaining - np.uint64(1)
    width = popcount(bad)
    for idx in range(width):
        branch[depth, idx] = temp[ctz(bad)]
        bad &= bad - np.uint64(1)
    return width


@njit(inline="always", cache=True)
def quick_pack(matrix, work, active, count, stored, depth, budget):
    for block in range(8):
        work[1, block] = np.uint64(0)
        work[2, block] = np.uint64(0)
    used = 0
    pending = bit(count) - np.uint64(1)
    for denom in range(1, 3):
        field = pending
        while field:
            idx = ctz(field)
            field &= field - np.uint64(1)
            row = active[idx]
            overlap = np.uint64(0)
            for block in range(8):
                overlap |= work[denom, block] & matrix[row, block]
            if overlap:
                continue
            pending ^= bit(idx)
            stored[depth, used] = row
            used += 1
            if used > denom * budget:
                return denom
            for block in range(8):
                mask = matrix[row, block]
                work[2, block] |= work[1, block] & mask
                work[1, block] |= work[0, block] & mask
    return 0


@register_jitable(cache=True, no_cfunc_wrapper=True)
def thin(active, cols, location, count, stored, depth, branch, tools, graph, budget, limit):
    matrix, work, temp = tools
    if count > 2 * budget:
        method = quick_pack(matrix, work, active, count, stored, depth, budget)
        if method:
            return 0, method == 2
    for block in range(8):
        for index in range(1, 4):
            work[index, block] = np.uint64(0)
    for index in range(count):
        row = active[index]
        for block in range(8):
            mask = matrix[row, block]
            work[3, block] |= work[2, block] & mask
            work[2, block] |= work[1, block] & mask
            work[1, block] |= mask
    width = remove(active, cols, location, count, stored, depth, branch, work, temp, graph, 1, budget, limit)
    half = False
    if count > 2 * budget and width:
        previous = width
        width = remove(active, cols, location, count, stored, depth, branch, work, temp, graph, 2, budget, width)
        half = width < previous
    return (-1 if width == limit else width), half


@register_jitable(cache=True, no_cfunc_wrapper=True)
def sweep(active, count, budget, stored, depth, branch, limit, matrix, work, temp):
    used = 0
    todo = np.uint64(0)
    for block in range(4):
        work[1, block] = work[2, block] = np.uint64(0)
    for idx in range(count):
        row = active[count - 1 - idx]
        shared = np.uint64(0)
        for block in range(4):
            shared |= work[1, block] & matrix[row, block]
        if shared:
            todo |= bit(idx)
            continue
        temp[used] = row
        used += 1
        if used > budget:
            break
        for block in range(4):
            work[1, block] |= matrix[row, block] & work[0, block]
    total = 0
    while used <= budget:
        best = limit - total
        pick = -1
        field = todo
        while field:
            idx = np.int64(ctz(field))
            row = active[count - 1 - idx]
            cost = 0
            for block in range(4):
                cost += popcount(work[1, block] & matrix[row, block])
            if cost < best:
                pick = idx
                best = cost
                if best == 0 or best == 1 and total == 0:
                    break
            field &= field - np.uint64(1)
        if pick < 0:
            return limit
        todo ^= bit(pick)
        row = active[count - 1 - pick]
        temp[used] = row
        used += 1
        total += best
        for block in range(4):
            taken = work[1, block]
            work[2, block] |= taken & matrix[row, block]
            work[1, block] = (taken | (matrix[row, block] & work[0, block])) & ~work[2, block]
    for idx in range(used):
        stored[depth, idx] = temp[idx]
    if total:
        idx = 0
        for block in range(4):
            field = work[2, block]
            while field:
                branch[depth, idx] = block * 64 + ctz(field)
                idx += 1
                field &= field - np.uint64(1)
    return total


@register_jitable(cache=True, no_cfunc_wrapper=True)
def buckets(active, count, budget, stored, depth, branch, taken, tools, scratch, ordered):
    matrix, work, temp = tools
    limit = 13
    for idx in range(count):
        limit = min(limit, popcount(np.uint64(taken[active[idx]])) - 1)
    limit = max(1, limit)
    width = sweep(active, count, budget, stored, depth, branch, limit, matrix, work, temp)
    if width == 0:
        return 0
    for block in range(4):
        work[1, block] = work[2, block] = work[3, block] = np.uint64(0)
    for idx in range(count):
        row = active[idx]
        for block in range(4):
            field = matrix[row, block]
            work[3, block] |= work[2, block] & field
            work[2, block] |= work[1, block] & field
            work[1, block] |= field
    for block in range(4):
        work[1, block] = work[2, block] & work[0, block]
        work[2, block] = work[3, block] & work[0, block]
    for pos in range(19):
        scratch[pos] = 0
    for idx in range(count):
        row = active[idx]
        degree = 0
        for block in range(4):
            degree += popcount(matrix[row, block] & work[1, block])
            degree += popcount(matrix[row, block] & work[2, block])
        scratch[degree] |= bit(idx)
    pos = count
    for slot in range(19):
        field = scratch[slot]
        while field:
            pos -= 1
            ordered[pos] = active[ctz(field)]
            field &= field - np.uint64(1)
    width = sweep(ordered, count, budget, stored, depth, branch, width, matrix, work, temp)
    return width if width < limit else -1
