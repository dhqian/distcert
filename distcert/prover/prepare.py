"""Preparation for the orbit-by-orbit searches (stepped, orbit_graph). It orders the symmetry orbits greedily, relabels
the row tables in that order, lists the sums of two checks that share a qubit as extra checks, splits the Tanner graph
into connected components with bit masks of their qubits, and writes the layout-5 header."""

import numpy as np
from numba import njit


@njit(cache=True)
def penalties(checks, columns, reps, weighted):
    cost = np.zeros(len(columns), np.int64)
    heads = np.full(len(columns), -1, np.int32)
    light = columns[:, 0].min()
    capacity = 0
    for col in reps:
        if weighted == 1 or (weighted == 2 and columns[col, 0] > light):
            for slot in range(1, columns[col, 0] + 1):
                capacity += checks[columns[col, slot], 0]
    entries = np.empty((capacity, 3), np.int32)
    used = 0
    counts = np.zeros(len(columns), np.int32)
    buffer = np.empty(len(columns), np.int32)
    for col in reps:
        if weighted == 0 or (weighted == 2 and columns[col, 0] == light):
            continue
        fill = 0
        for slot in range(1, columns[col, 0] + 1):
            row = columns[col, slot]
            for pos in range(1, checks[row, 0] + 1):
                other = checks[row, pos]
                if other != col:
                    if counts[other] == 0:
                        buffer[fill] = other
                        fill += 1
                    counts[other] += 1
        for idx in range(fill):
            other = buffer[idx]
            hits = counts[other]
            loss = hits * (hits - 1) // 2 + (hits if weighted == 1 else 0)
            cost[col] += loss
            counts[other] = 0
            if loss:
                entries[used, 0] = col
                entries[used, 1] = loss
                entries[used, 2] = heads[other]
                heads[other] = used
                used += 1
    return cost, heads, entries


@njit(cache=True)
def peel(checks, columns, reps, edges, starts, weighted):
    remaining = checks[:, 0].copy()
    cost, heads, entries = penalties(checks, columns, reps, weighted)
    result = np.empty_like(reps)
    for step in range(len(reps)):
        best = -1.0
        chosen = -1
        for group in range(len(reps)):
            col = reps[group]
            if col < 0:
                continue
            weight = columns[col, 0]
            value = 0.0
            for slot in range(1, weight + 1):
                row = columns[col, slot]
                value += 1.0 / remaining[row]
            value -= 10.0 * cost[col]
            value += 100000.0 * weight
            if value > best:
                best = value
                chosen = group
        result[step] = chosen
        reps[chosen] = -1
        for pos in range(starts[chosen], starts[chosen + 1]):
            col = edges[pos]
            link = heads[col]
            while link >= 0:
                cost[entries[link, 0]] -= entries[link, 1]
                link = entries[link, 2]
            for slot in range(1, columns[col, 0] + 1):
                remaining[columns[col, slot]] -= 1
    return result


def order_orbits(checks, columns, groups, weighted):
    starts = np.cumsum([0] + [len(group) for group in groups], dtype=np.int32)
    members = np.concatenate(groups, dtype=np.int32)
    idx = peel(checks, columns, members[starts[:-1]], members, starts, weighted)
    order = np.concatenate([groups[src] for src in idx], dtype=np.int32)
    roots = np.cumsum([0] + [len(groups[src]) for src in idx], dtype=np.int32)[:-1]
    return order, roots


@njit(cache=True)
def relabel(rows, inverse):
    out = rows.copy()
    for row in range(len(rows)):
        for slot in range(1, rows[row, 0] + 1):
            col = inverse[rows[row, slot]]
            prev = slot - 1
            while prev > 0 and out[row, prev] > col:
                out[row, prev + 1] = out[row, prev]
                prev -= 1
            out[row, prev + 1] = col
    return out


@njit(cache=True)
def pairs(columns, count):
    labels = np.full((count, count), -1, np.int32)
    refs = np.empty((count * 64, 2), np.int32)
    used = 0
    for col in range(len(columns)):
        for first in range(1, columns[col, 0] + 1):
            left = columns[col, first]
            for second in range(1, first):
                right = columns[col, second]
                if labels[left, right] < 0:
                    refs[used, 0] = left
                    refs[used, 1] = right
                    labels[left, right] = labels[right, left] = count + used
                    used += 1
                    if used == len(refs):
                        return labels, refs
    return labels, refs[:used]


@njit(cache=True)
def components(checks, columns, start):
    size = len(columns)
    ids = np.full(size, -1, np.int32)
    row_seen = np.zeros(len(checks), np.uint8)
    fifo = np.empty(size, np.int32)
    number = 0
    for seed in range(start, size):
        if ids[seed] >= 0:
            continue
        fifo[0] = seed
        ids[seed] = number
        head, tail = 0, 1
        while head < tail:
            col = fifo[head]
            head += 1
            for slot in range(1, columns[col, 0] + 1):
                row = columns[col, slot]
                if row_seen[row]:
                    continue
                row_seen[row] = 1
                for pos in range(1, checks[row, 0] + 1):
                    other = checks[row, pos]
                    if other >= start and ids[other] < 0:
                        ids[other] = number
                        fifo[tail] = other
                        tail += 1
        number += 1
    lengths = np.zeros(number, np.int32)
    local = np.zeros(size, np.int32)
    for col in range(start, size):
        local[col] = lengths[ids[col]]
        lengths[ids[col]] += 1
    words = (lengths.max() + 63) // 64
    rev = np.zeros((number, words * 64), np.int32)
    masks = np.zeros((len(checks) + 1, words), np.uint64)
    for col in range(start, size):
        bit = local[col]
        rev[ids[col], bit] = col
        for slot in range(1, columns[col, 0] + 1):
            masks[columns[col, slot], bit >> 6] |= np.uint64(1) << (bit & 63)
    paired = np.zeros((size, max(7, words)), np.uint64)
    once = np.empty(words, np.uint64)
    for col in range(start, size):
        if columns[col, 0] < 2:
            continue
        for part in range(words):
            once[part] = masks[columns[col, 1], part]
        for slot in range(2, columns[col, 0] + 1):
            row = columns[col, slot]
            for part in range(words):
                support = masks[row, part]
                paired[col, part] |= once[part] & support
                once[part] |= support
    return ids, local, rev, masks, paired


@njit(cache=True)
def encode(values):
    data = np.empty(len(values) * 5, np.uint8)
    pos = 0
    for value in values:
        while value >= 128:
            data[pos] = 128 | (value & 127)
            pos += 1
            value >>= 7
        data[pos] = value
        pos += 1
    return data[:pos]


def varints(values):
    return encode(np.asarray(values, np.int32).ravel()).tobytes()


def header(count, order, refs, gens, extras=(), region=()):
    body = bytearray(varints([len(order), count, 1]))
    body.extend(varints(order))
    body.extend(varints([len(refs) + len(extras)]))
    if len(refs):
        pairs_info = np.full((len(refs), 3), 2, np.int32)
        pairs_info[:, 1:] = refs
        body.extend(varints(pairs_info))
    for witness in extras:
        body.extend(varints([len(witness), *witness]))
    body.extend(varints([len(gens)]))
    body.extend(varints(gens))
    if len(region):
        body.extend(varints([0, 1, len(region)]))
        body.extend(varints(region))
        body.extend(bytes(4))
    else:
        body.extend(bytes(6))
    return b"FDLB\x05" + len(body).to_bytes(4, "little") + body
