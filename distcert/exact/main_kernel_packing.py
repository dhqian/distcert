"""Packing choices for rapid that involve extra checks and qubits shared by packed checks.

compile_rows precomputes, for every check and every subset of its qubits, the extra checks that meet that subset, and
for every check the extra checks of which it is a summand. trade replaces one of two packed checks that share a qubit by
an odd extra check that avoids the free qubits of the other packed checks. all_rows and prune choose packed checks and
return the qubits where they overlap, for branching before the packing; price chooses an odd check to branch on.
"""

import numpy as np
from numba.extending import register_jitable
from numba import njit
from .witness_algebra import bit, ctz, popcount


@njit(cache=True, no_cfunc_wrapper=True)
def compile_rows(rows, cols, edge, shells, words):
    offers, sources, overlap = shells
    masks = np.zeros((len(rows), 1 << (rows.shape[1] - 1), words), np.uint64)
    parity = np.zeros((len(rows), words), np.uint64)
    for extra in range(min(len(sources), words * 64)):
        flag = bit(extra)
        index = extra >> 6
        for pos in range(1, sources[extra, 0] + 1):
            parity[sources[extra, pos], index] |= flag
        for row in range(len(rows)):
            shared = np.uint64(overlap[extra, row])
            while shared:
                masks[row, bit(ctz(shared)), index] |= flag
                shared &= shared - np.uint64(1)
    for row in range(len(rows)):
        for pos in range(rows[row, 0]):
            base = 1 << pos
            for mask in range(1, base):
                for word in range(words):
                    masks[row, base + mask, word] = masks[row, base, word] | masks[row, mask, word]
    return masks, parity


@register_jitable(cache=True, no_cfunc_wrapper=True)
def all_rows(active, count, taken, stored, depth, branch, rows, joint):
    width = 0
    for pos in range(count):
        row = active[pos]
        stored[depth, pos] = row
        shared = np.uint32(0)
        for idx in range(pos):
            shared |= joint[row, active[idx]]
        field = np.uint64(shared & taken[row])
        while field:
            col = rows[row, ctz(field) + 1]
            for idx in range(width):
                if branch[depth, idx] == col:
                    break
            else:
                if width >= 12:
                    return -1
                branch[depth, width] = col
                width += 1
            field &= field - np.uint64(1)
    return width


@register_jitable(cache=True, no_cfunc_wrapper=True)
def trade(active, count, taken, stored, depth, need, col, touch, masks, parity):
    left = -1
    right = -1
    for pos in range(need):
        if touch[col, stored[depth, pos]]:
            if left < 0:
                left = pos
            elif right < 0:
                right = pos
            else:
                return False
    if right < 0:
        return False
    first = stored[depth, left]
    second = stored[depth, right]
    for word in range(0, parity.shape[1], 2):
        odd = np.uint64(0)
        upper = np.uint64(0)
        for idx in range(count):
            odd ^= parity[active[idx], word]
            upper ^= parity[active[idx], word + 1]
        if not (odd | upper):
            continue
        for pos in range(need):
            row = stored[depth, pos]
            if pos != left and pos != right:
                odd &= ~masks[row, taken[row], word]
                upper &= ~masks[row, taken[row], word + 1]
        available = odd & ~masks[first, taken[first], word]
        if available:
            stored[depth, right] = len(taken) + word * 64 + ctz(available)
            return True
        available = odd & ~masks[second, taken[second], word]
        if available:
            stored[depth, left] = len(taken) + word * 64 + ctz(available)
            return True
        available = upper & ~masks[first, taken[first], word + 1]
        if available:
            stored[depth, right] = len(taken) + word * 64 + 64 + ctz(available)
            return True
        available = upper & ~masks[second, taken[second], word + 1]
        if available:
            stored[depth, left] = len(taken) + word * 64 + 64 + ctz(available)
            return True
    return False


@njit(inline="always", cache=True)
def price(active, count, taken, joint, costs, pairs, settings):
    best = 2147483647
    winner = -1
    direct = (settings // 100 % 100 - 50) * 2
    second = (settings % 100 - 50) * 2
    for idx in range(count):
        row = active[idx]
        free = taken[row]
        contact = np.uint32(0)
        single = np.uint32(0)
        multiple = np.uint32(0)
        for pos in range(count):
            other = active[pos]
            contact |= joint[row, other]
            reach = np.uint32(pairs[row, other])
            multiple |= single & reach
            single |= reach
        score = (
            costs[row, free]
            + direct * popcount(contact & free)
            + second * popcount(single & free)
            + 6 * popcount(multiple & free)
        )
        if score < best:
            best = score
            winner = row
    return winner


@register_jitable(cache=True, _nrt=False, no_cfunc_wrapper=True)
def prune(active, count, budget, stored, depth, branch, graph, rows, free, priority, work, joint):
    connected = np.uint64(0)
    for idx in range(count):
        row = active[idx]
        avail = free[row]
        neighbors = np.uint64(0)
        for prev in range(idx):
            neighbors |= np.uint64((joint[row, active[prev]] & avail) != 0) << np.uint64(prev)
        graph[idx] = neighbors
        score = 0
        if neighbors:
            connected |= neighbors | bit(idx)
            while neighbors:
                prev = ctz(neighbors)
                graph[prev] |= bit(idx)
                weight = priority[row, active[prev]] >> 3
                work[0, prev] += weight
                score += weight
                neighbors &= neighbors - np.uint64(1)
        work[0, idx] = score
    keep = bit(count) - np.uint64(1)
    for turn in range(count - budget - 1):
        best = 0
        drop = 0
        scan = connected
        while scan:
            idx = np.int64(ctz(scan))
            if work[0, idx] >= best:
                best = work[0, idx]
                drop = idx
            scan &= scan - np.uint64(1)
        if not best:
            break
        keep ^= bit(drop)
        connected ^= bit(drop)
        field = graph[drop] & keep
        while field:
            idx = ctz(field)
            work[0, idx] -= priority[active[drop], active[idx]] >> 3
            field &= field - np.uint64(1)
    length = 0
    for pos in range(budget + 1):
        idx = ctz(keep)
        keep &= keep - np.uint64(1)
        row = active[idx]
        stored[depth, pos] = row
        neighbors = graph[idx] & keep
        while neighbors:
            other = active[ctz(neighbors)]
            col = rows[row, 1 + (priority[row, other] & 7)]
            for step in range(length):
                if branch[depth, step] == col:
                    break
            else:
                if length == 16:
                    return -1
                branch[depth, length] = col
                length += 1
            neighbors &= neighbors - np.uint64(1)
    return length
