"""The compiled depth-first proof search of regular36_dual.

advance proves one level below the SPLIT_SYM root that the caller writes. It branches on odd checks and on single
qubits, closes nodes by CLOSE_STAB with one stabilizer and by CLOSE_PACK with odd checks and rings (match_bank), and
samples nodes for rings.dictionary. make_layout orders the qubits by heat diffusion from the first orbit
representative.
"""

import numpy as np
from numba.extending import register_jitable
from numba import njit
from . import rings, witness
from .witness import lowbit, bottom, pop


@njit(inline="always")
def emit(buffer, cursor, value):
    buffer[cursor] = value | 128 if value >= 128 else value
    buffer[cursor + 1] = value >> 7
    return cursor + 1 + (value >= 128)


@register_jitable(cache=True, _nrt=False, no_cfunc_wrapper=True)
def trivial(pivots, active, depth, work):
    for part in range(len(work)):
        work[part] = 0
    for idx in range(depth):
        bit = active[idx]
        work[bit >> 6] |= np.uint64(1) << np.uint64(bit & 63)
    for part in range(len(work)):
        while work[part]:
            bit = part * 64 + bottom(work[part])
            if not pivots[bit, part]:
                return False
            for tail in range(part, len(work)):
                work[tail] ^= pivots[bit, tail]
    return True


@njit(inline="always")
def flip(bit, cols, edge, free):
    for pos in range(3):
        free[cols[bit, pos]] ^= edge[bit, pos]


@njit(inline="always")
def add_stab(bit, srows, scols, score):
    close = -1
    for pos in range(3):
        stab = scols[bit, pos]
        score[stab] += 2 - (srows[stab, 0] == bit)
        if score[stab] >= 6:
            close = int(stab)
    return close


@njit(inline="always")
def enter(bit, parent, count, depth, cols, back, odd):
    mask = 7
    out = 0
    for idx in range(count):
        row = odd[parent, idx]
        touched = back[bit, row]
        odd[depth, out] = row
        out += touched == 0
        mask ^= touched
    for pos in range(3):
        odd[depth, out] = cols[bit, pos]
        out += (mask >> pos) & 1
    return out


@njit(inline="always")
def match_bank(odd, depth, count, free, group, extra, likely, need, params):
    source, clash, hits, compatible = group
    candidate = -1
    pending = -1
    allow = params[5] if len(params) > 5 else 0
    for part in range(len(source)):
        single = np.uint64(0)
        double = np.uint64(0)
        triple = np.uint64(0)
        mask = np.uint64(0)
        for idx in range(count):
            row = odd[depth, idx]
            positions = free[row]
            term = clash[part, row, positions, 0]
            triple |= (double & term) | (single & clash[part, row, positions, 1])
            double |= clash[part, row, positions, 1] | (single & term)
            single |= term
            mask ^= source[part, row]
        available = mask & ~single
        if need == 1:
            if available:
                extra[0] = part * 64 + bottom(available)
                return 1
            if candidate < 0 and mask & ~double:
                candidate = part * 64 + bottom(mask & ~double)
            if allow & 1 and pending < 0 and mask & ~triple:
                pending = part * 64 + bottom(mask & ~triple)
        else:
            likely[part] = available
            likely[part + 8] = mask & ~double & single
    if need == 1:
        if candidate >= 0 or pending >= 0:
            extra[0] = candidate if candidate >= 0 else pending
            return -1
        return 0
    for part in range(len(source)):
        options = likely[part]
        while options:
            first = part * 64 + bottom(options)
            options ^= lowbit(options)
            for mid in range(part, len(source)):
                pairs = compatible[first, mid] & (options if mid == part else likely[mid])
                while pairs:
                    second = mid * 64 + bottom(pairs)
                    pairs ^= lowbit(pairs)
                    for last in range(len(source)):
                        allowed = compatible[first, last] & compatible[second, last]
                        triplets = allowed & likely[last]
                        if triplets:
                            extra[0] = first
                            extra[1] = second
                            extra[2] = last * 64 + bottom(triplets)
                            return 3
                        if allow & 2 and pending < 0 and allowed & likely[last + 8]:
                            pending = last * 64 + bottom(allowed & likely[last + 8])
    if pending >= 0:
        extra[0] = pending
        return -1
    return 0


@njit(inline="always")
def prospect(bit, other, srows, scols, score):
    for pos in range(3):
        stab = scols[other, pos]
        strength = score[stab]
        if strength >= 1:
            shared = (scols[bit, 0] == stab) | (scols[bit, 1] == stab) | (scols[bit, 2] == stab)
            lead = srows[stab, 0]
            if strength + shared * (2 - (lead == bit)) >= 4 + (lead == other):
                return 0
    return 1


@njit(inline="always")
def choose(odd, depth, count, free, graph, score, temp, params):
    rows, cols, srows, scols, cross, edge, back, reach, price = graph
    best = 1 << 30
    picked = -1
    for idx in range(count):
        row = odd[depth, idx]
        positions = free[row]
        allowed = positions
        while positions:
            slot = bottom(positions)
            bit = rows[row, slot]
            for pos in range(3):
                stab = scols[bit, pos]
                if score[stab] >= 4 + (srows[stab, 0] == bit):
                    allowed ^= 1 << slot
                    break
            positions &= positions - 1
        close = 0
        for other in range(count):
            close |= reach[row, odd[depth, other]]
        cost = 64 * pop(allowed) + price[row]
        if len(params) >= 4 and depth <= params[2]:
            close &= allowed
            while close:
                bit = rows[row, bottom(close)]
                close &= close - 1
                new = 0
                for pos in range(3):
                    adj = cols[bit, pos]
                    if adj != row:
                        conflicts = 0
                        for other in range(count):
                            conflicts |= cross[adj, odd[depth, other]]
                        conflicts &= free[adj] ^ edge[bit, pos]
                        while conflicts:
                            hit = rows[adj, bottom(conflicts)]
                            new += prospect(bit, hit, srows, scols, score)
                            conflicts &= conflicts - 1
                cost += params[3] * new + params[0] * (new != 0)
        else:
            cost += params[0] * pop(allowed & close)
        if cost < best:
            picked = row
            best = cost
    return picked


@njit(inline="always")
def decide(depth, count, budget, odd, free, graph, group, score, params, temp, train, stats):
    rows, cols, srows, scols, cross, edge, back, reach, price = graph
    extra, likely, packed = temp
    buffer, seed = train
    chosen = 0
    shared = -1
    for idx in range(count):
        row = odd[depth, idx]
        clash = 0
        for prev in range(chosen):
            clash |= cross[row, packed[prev]]
        clash &= free[row]
        if not clash:
            packed[chosen] = row
            chosen += 1
            if chosen > budget:
                return 0, 0
        else:
            shared = int(rows[row, bottom(clash)])
            if count <= budget + 1:
                break
    if shared >= 0:
        return 1, shared
    need = budget - count + 1
    if need == 1 and len(buffer):
        slot = seed[0]
        seed[0] += 1
        if slot >= len(buffer):
            seed[1] = (seed[1] * 1664525 + 1013904223) & 0xFFFFFFFF
            slot = seed[1] % seed[0]
        if slot < len(buffer):
            buffer[slot, 0] = count
            for idx in range(count):
                row = odd[depth, idx]
                buffer[slot, 1 + idx * 2] = row
                buffer[slot, 2 + idx * 2] = free[row]
    if need == 1 or need == 3:
        result = match_bank(odd, depth, count, free, group, extra, likely, need, params)
        if result > 0:
            for idx in range(result):
                packed[count + idx] = len(rows) + extra[idx]
            return 0, result
        if result < 0:
            source, clash, hits, compatible = group
            part = extra[0] >> 6
            mask = np.uint64(1) << np.uint64(extra[0] & 63)
            for idx in range(count):
                row = odd[depth, idx]
                positions = free[row]
                if clash[part, row, positions, 0] & mask:
                    while positions:
                        bit = rows[row, bottom(positions)]
                        if hits[part, bit] & mask:
                            return 1, int(bit)
                        positions &= positions - 1
    return 2, int(choose(odd, depth, count, free, graph, score, temp, params))


@njit(cache=True, _nrt=False, no_cfunc_wrapper=True)
def advance(graph, group, roots, suffix, pivots, params, train, temp, stack, state, stats, buffer, bound):
    rows, cols, srows, scols, cross, edge, back, reach, price = graph
    odd, counts, active, score, free, marked, base, branch, remain, work = stack
    extra, likely, packed = temp
    cursor = 0
    depth, start, top, phase = state[0], state[1], state[2], state[3]
    while cursor + 512 < len(buffer):
        bit = -1
        if depth == 0:
            if start == len(roots):
                buffer[cursor] = 2
                return cursor + 1, -1
            for row in range(len(rows)):
                free[row] = suffix[start, row]
            bit = np.int64(roots[start])
            start += 1
        elif phase == 0:
            count = counts[depth]
            budget = bound - depth
            action, item = decide(depth, count, budget, odd, free, graph, group, score, params, temp, train, stats)
            if action == 0:
                buffer[cursor] = 32
                buffer[cursor + 1] = budget + 1
                cursor += 2
                for idx in range(budget + 1):
                    cursor = emit(buffer, cursor, packed[idx])
                stats[item] += 1
                phase = 2
            elif action == 1:
                buffer[cursor] = 18
                cursor = emit(buffer, cursor + 1, item)
                stats[4] += 1
                bit = np.int64(item)
                branch[depth] = -1
            else:
                buffer[cursor] = 16
                cursor = emit(buffer, cursor + 1, item)
                stats[6 + min(8, (budget - count) // 2)] += 1
                branch[depth] = item
                remain[depth] = free[item]
                phase = 1
        if bit < 0 and phase == 1:
            if branch[depth] < 0:
                phase = 0
                continue
            mask = remain[depth]
            if mask:
                bit = np.int64(rows[branch[depth], bottom(mask)])
                remain[depth] = mask & (mask - 1)
            else:
                phase = 2
        if bit < 0:
            while top > base[depth]:
                top -= 1
                flip(marked[top], cols, edge, free)
            depth -= 1
            dropped = active[depth]
            for pos in range(3):
                stab = scols[dropped, pos]
                score[stab] -= 2 - (srows[stab, 0] == dropped)
            phase = 1
            continue
        stats[15] += 1
        flip(bit, cols, edge, free)
        if depth:
            marked[top] = bit
            top += 1
        active[depth] = bit
        depth += 1
        base[depth] = top
        count = enter(bit, depth - 1, counts[depth - 1], depth, cols, back, odd)
        counts[depth] = count
        close = add_stab(bit, srows, scols, score)
        phase = 0
        if not count:
            if not trivial(pivots, active, depth, work):
                buffer[cursor] = 3
                return cursor + 1, depth
            phase = 2
        elif depth == bound:
            phase = 2
        elif close >= 0:
            stats[5] += 1
            buffer[cursor] = 36
            buffer[cursor + 1] = 1
            cursor = emit(buffer, cursor + 2, close)
            phase = 2
    state[0], state[1], state[2], state[3] = depth, start, top, phase
    return cursor, 0


def memory(rows, size, bound, samples):
    odd = np.empty((bound + 1, 3 * bound + 4), np.uint16)
    stack = (
        odd,
        np.zeros(bound + 1, np.int32),
        np.empty(bound, np.uint16),
        np.zeros(rows, np.int8),
        np.empty(rows, np.uint8),
        np.empty(size, np.uint16),
        *(np.zeros(bound + 1, np.int32) for _ in range(3)),
        np.empty((size + 63) // 64, np.uint64),
    )
    temp = (np.empty(4, np.int32), np.empty(16, np.uint64), np.empty(3 * bound + 4, np.uint16))
    train = (np.empty((samples, 2 * bound + 1), np.uint16), np.zeros(2, np.int64))
    return train, temp, stack, np.zeros(4, np.int64), np.zeros(16, np.int64)


def edges(rows):
    return np.repeat(np.arange(len(rows)), 6), rows[:, 1:7].flatten()


def ordered_rows(rows, rank):
    bits = rows[:, 1:7]
    slots = np.argsort(rank[bits], axis=1)
    return np.ascontiguousarray(np.take_along_axis(bits, slots, axis=1), dtype=np.uint16)


def make_layout(checks, stabs, contacts, labels, params, preference=0):
    size = len(labels)
    reps, ids = np.unique(labels, return_inverse=True)
    if preference:
        reps[[0, preference]] = reps[[preference, 0]]
        ids = np.where(ids == preference, 0, np.where(ids == 0, preference, ids))
    field = witness.heat(*contacts, size, int(reps[0]), 10)
    charge = np.log(1.0 + np.bincount(contacts[0], weights=field[contacts[1]]))
    charge = (charge - charge.mean()) / max(1.0e-6, charge.std())
    mode = int(params[4]) if len(params) >= 5 else 10
    metric = edges(stabs[0]) if abs(mode) > 20 else contacts
    walk = witness.heat(*metric, size, int(reps[0]), abs(mode) % 20)
    rank = np.argsort(np.argsort(walk if mode >= 0 else -walk))
    rank[reps] = np.arange(-len(reps), 0)
    order = np.argsort(rank)
    rows = ordered_rows(checks[0], rank)
    srows = ordered_rows(stabs[0], rank)
    cols = np.ascontiguousarray(checks[1][:, 1:4], dtype=np.uint16)
    scols = np.ascontiguousarray(stabs[1][:, 1:4], dtype=np.uint16)
    data = rings.incident(rows, cols)
    if data is None:
        return None
    suffix = np.empty((len(reps), len(rows)), np.uint8)
    for idx in range(len(reps)):
        suffix[idx] = np.packbits(ids[rows] >= idx, axis=1, bitorder="little").ravel()
    graph = (rows, cols, srows, scols, *data, np.rint(charge * params[1]).astype(np.int32))
    return graph, reps, suffix, order, charge
