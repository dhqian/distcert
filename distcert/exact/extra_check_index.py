"""Bit-set index of the extra checks near each root qubit, for the odd_extra_kernel.

For every root, index numbers up to 64 extra checks whose central check lies within distance four of the root (through
qubits of the same or later orbits), and stores per check the extra checks of which it is a summand, the extra checks
that meet each subset of its qubits, and further masks used by pick. scan derives from these the extra checks that are
odd at a node and those met once or twice by the free qubits of the odd checks; triple finds three extra checks that
pairwise share no qubit still free under the root, and pick chooses the odd check to branch on.
"""

import numpy as np
from numba.extending import register_jitable
from numba import njit
from .witness_algebra import bit, ctz, popcount


@njit(cache=True, no_cfunc_wrapper=True)
def index(rows, cols, roots, orbit, sources, overlap, remote, hazard):
    labels = np.zeros((len(roots), 64), np.int32)
    links = np.zeros((len(roots), 64), np.uint64)
    width = len(rows)
    table = np.zeros((len(roots) * width, 52), np.uint64)
    dist = np.empty(width, np.int32)
    queue = np.empty(width, np.int32)
    for root in range(len(roots)):
        qubit = roots[root]
        dist[:] = width + 1
        length = cols[qubit, 0]
        for pos in range(length):
            row = cols[qubit, pos + 1]
            dist[row] = 0
            queue[pos] = row
        for pos in range(width):
            if pos >= length:
                break
            row = queue[pos]
            for step in range(1, rows[row, 0] + 1):
                col = rows[row, step]
                if orbit[col] < root:
                    continue
                for idx in range(1, cols[col, 0] + 1):
                    dest = cols[col, idx]
                    if dist[dest] > width:
                        dist[dest] = dist[row] + 1
                        queue[length] = dest
                        length += 1
        offset = root * width
        used = 0
        for level in range(5):
            for extra in range(len(sources)):
                center = sources[extra, 1]
                if dist[center] != level:
                    continue
                flag = bit(used)
                labels[root, used] = width + extra
                for prev in range(used):
                    if remote[extra, labels[root, prev] - width] <= root:
                        links[root, used] |= bit(prev)
                        links[root, prev] |= flag
                for pos in range(1, sources[extra, 0] + 1):
                    table[offset + sources[extra, pos], 32] |= flag
                table[offset + center, 33] |= flag
                for step in range(length):
                    row = queue[step]
                    conflict = np.uint64(overlap[extra, row])
                    while conflict:
                        slot = ctz(conflict)
                        table[offset + row, 16 * (slot >> 2) + (1 << (slot & 3))] |= flag
                        conflict &= conflict - np.uint64(1)
                    unsafe = np.uint64(hazard[extra, row])
                    while unsafe:
                        table[offset + row, 34 + ctz(unsafe)] |= flag
                        unsafe &= unsafe - np.uint64(1)
                used += 1
                if used == 64:
                    break
            if used == 64:
                break
        for step in range(length):
            row = queue[step] + offset
            for base in (0, 16):
                for upper in (2, 4, 8):
                    for rest in range(1, upper):
                        table[row, base + upper + rest] = table[row, base + upper] | table[row, base + rest]
        for step in range(length):
            row = queue[step]
            for slot in range(rows[row, 0]):
                col = rows[row, slot + 1]
                for idx in range(1, cols[col, 0] + 1):
                    table[offset + row, 44 + slot] ^= table[offset + cols[col, idx], 32]
    return labels, links, table


@njit(inline="always", cache=True)
def touched(table, idx, mask):
    return table[idx, mask & 15] | table[idx, 16 + (mask >> 4)]


@njit(inline="always", cache=True)
def scan(active, count, taken, root, table):
    odd = np.uint64(0)
    once = np.uint64(0)
    twice = np.uint64(0)
    offset = root * len(taken)
    for pos in range(count):
        row = active[pos]
        idx = offset + row
        odd ^= table[idx, 32]
        hits = touched(table, idx, taken[row])
        twice |= once & hits
        once |= hits
    return odd, once, twice


@njit(inline="always", cache=True)
def triple(field, links, root):
    while field:
        first = ctz(field)
        field &= field - np.uint64(1)
        pair = field & links[root, first]
        while pair:
            second = ctz(pair)
            pair &= pair - np.uint64(1)
            last = pair & links[root, second]
            if last:
                return bit(first) | bit(second) | (last & (np.uint64(0) - last))
    return np.uint64(0)


@register_jitable(cache=True, no_cfunc_wrapper=True)
def pick(active, count, taken, joint, pairs, paths, params, root, odd, once, twice, table):
    offset = root * len(taken)
    best = 1 << 30
    winner = active[0]
    for idx in range(count):
        row = active[idx]
        free = np.uint64(taken[row])
        light = np.uint64(pairs[-1, row])
        direct = np.uint64(0)
        near = np.uint64(0)
        total = np.uint64(0)
        for pos in range(count):
            other = active[pos]
            direct |= np.uint64(joint[row, other])
            near |= np.uint64(pairs[row, other])
            total += paths[row, other]
        points = free & light
        cost = np.int64(16 * popcount(points) + params[0] * popcount(free & ~light))
        cost += np.int64(params[1] * popcount(points & direct) + params[2] * popcount(points & near))
        cost += np.int64(params[3] * popcount(free & ~light & near))
        if cost >= best:
            continue
        valid = ~twice & (~once | touched(table, offset + row, free))
        points &= ~direct
        while points:
            slot = ctz(points)
            points &= points - np.uint64(1)
            safe = valid & ~table[offset + row, 34 + slot]
            if params[7] & 2048:
                safe &= odd ^ table[offset + row, 44 + slot]
            else:
                safe &= odd & ~table[offset + row, 33]
            cost += params[4] * int(safe == 0) + params[5] * int((safe & (safe - np.uint64(1))) == 0)
            cost += params[6] * np.int64((total >> (6 * slot)) & np.uint64(63))
        if cost < best:
            best = cost
            winner = row
    return winner
