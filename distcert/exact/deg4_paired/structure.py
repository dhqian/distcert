"""Tables and headers of the deg4_paired search.

layout orders the qubit orbits, relations and penalties build the check and stabilizer incidence tables in that
order, and select chooses as extra checks the sums of two checks sharing a qubit that received the most votes
during training. header writes the layout-5 certificate header.
"""

import numpy as np
from numba import njit


def encode(*numbers):
    result = bytearray()
    for number in numbers:
        value = int(number)
        while value >= 128:
            result.append(128 | (value & 127))
            value >>= 7
        result.append(value)
    return result


def header(order, nrows, generators, extras=()):
    data = encode(len(order), nrows, 1, *order, len(extras))
    for pair in extras:
        data.extend(encode(2, *pair))
    data.extend(encode(len(generators)))
    for perm in generators:
        data.extend(encode(*perm))
    data.extend(bytes(6))
    return b"FDLB\x05" + len(data).to_bytes(4, "little") + data


@njit(cache=True, no_cfunc_wrapper=True)
def rank_orbits(rows, widths, orbit, sizes, priority):
    num = len(sizes)
    weights = np.zeros(num, np.float64)
    used = np.zeros(num, np.bool_)
    choices = np.empty(num, np.int32)
    for step in range(num):
        weights[:] = 0
        for row in range(len(widths)):
            width = 0
            for idx in range(widths[row]):
                if not used[orbit[rows[row, idx]]]:
                    width += 1
            if width:
                for idx in range(widths[row]):
                    weights[orbit[rows[row, idx]]] += 1 / width
        best = -1.0
        winner = 0
        for idx in range(num):
            if not used[idx]:
                cost = weights[idx] + priority[idx]
                if cost > best or best < 0:
                    best = cost
                    winner = idx
        used[winner] = True
        choices[step] = winner
    return choices


def layout(check, orbits, priority):
    orbit = np.empty(check.size, dtype=np.int32)
    for idx, members in enumerate(orbits):
        orbit[members] = idx
    sizes = np.array(list(map(len, orbits)), dtype=np.int32)
    if len(sizes) <= 512:
        indices = rank_orbits(check.rows, check.widths, orbit, sizes, priority)
    else:
        indices = np.argsort(-sizes)
    roots = [orbits[idx] for idx in indices]
    order = np.array([col for members in roots for col in members], np.uint16)
    offsets = np.empty(len(roots) + 1, np.int32)
    offsets[0] = 0
    offsets[1:] = np.cumsum(sizes[indices])
    return order, offsets


@njit(cache=True, no_cfunc_wrapper=True)
def relations(rows, widths, order, degree):
    size = len(order)
    nrows = len(widths)
    cols = np.empty((size, degree), np.uint16)
    counts = np.zeros(size, np.int32)
    flags = np.zeros((size, nrows), np.uint16)
    joint = np.zeros((nrows, nrows), np.uint8)
    edges = np.zeros((size, degree), np.uint32)
    rank = np.empty(size, np.int32)
    free = np.zeros(nrows, np.uint32)
    ordered = rows.copy()
    for idx, col in enumerate(order):
        rank[col] = idx
    for row in range(nrows):
        free[row] = (1 << widths[row]) - 1
        for idx in range(widths[row]):
            col = ordered[row, idx]
            pos = idx
            while pos > 0 and rank[ordered[row, pos - 1]] > rank[col]:
                ordered[row, pos] = ordered[row, pos - 1]
                pos -= 1
            ordered[row, pos] = col
        for idx in range(widths[row]):
            col = ordered[row, idx]
            pos = counts[col]
            counts[col] += 1
            cols[col, pos] = row
            edges[col, pos] = 1 << idx
            flags[col, row] = 1 << pos
    for col in range(size):
        for idx in range(counts[col]):
            row = cols[col, idx]
            for pos in range(counts[col]):
                if pos != idx:
                    joint[row, cols[col, pos]] |= edges[col, idx]
    paths = np.zeros((nrows, nrows), np.uint8)
    for row in range(nrows):
        for idx in range(widths[row]):
            col = rows[row, idx]
            for pos in range(counts[col]):
                other = cols[col, pos]
                if other == row:
                    continue
                for index in range(widths[other]):
                    end = rows[other, index]
                    if end == col:
                        continue
                    for slot in range(counts[end]):
                        target = cols[end, slot]
                        if target != other:
                            paths[row, target] += 1
        paths[row, row] = 0
    return ordered, cols, counts, flags, edges, joint, paths, free


@njit(cache=True, no_cfunc_wrapper=True)
def penalties(rows, widths, order, degree):
    size = len(order)
    rank = np.empty(size, np.int32)
    for idx, col in enumerate(order):
        rank[col] = idx
    counts = np.zeros(size, np.int32)
    cols = np.empty((size, degree), np.uint16)
    scores = np.empty_like(cols, np.int16)
    for row in range(len(widths)):
        if widths[row]:
            lead = rows[row, 0]
            for idx in range(1, widths[row]):
                col = rows[row, idx]
                if rank[col] < rank[lead]:
                    lead = col
            for idx in range(widths[row]):
                col = rows[row, idx]
                cols[col, counts[col]] = row
                scores[col, counts[col]] = 1 if col == lead else 2
                counts[col] += 1
    return cols, scores, counts, widths


def prepare(tables):
    rows, cols, counts, flags, edges, joint, paths, initial = tables
    active = cols.shape[1] == 4 and np.all(counts == 4) and len(rows) <= 1024
    amount = len(cols) if active else 0
    names = np.zeros((amount, 4, 4), np.uint16)
    votes = np.zeros((amount, 16, 16), np.int64)
    cost = np.zeros((len(rows), len(rows)), np.uint8)
    donor_options = np.zeros((amount, 16), np.uint8)
    return names, votes, cost, donor_options


@njit(cache=True, no_cfunc_wrapper=True)
def select(data, tables):
    names, votes, cost, donor_options = data
    cols = tables[1]
    size = len(tables[0])
    remaining = votes.copy()
    pairs = np.full((size, size), -1, np.int32)
    keys = np.empty((len(cols) * 6, 2), np.uint16)
    used = 0
    for group in cols:
        for idx in range(4):
            for prev in range(idx):
                left, right = group[idx], group[prev]
                if pairs[left, right] < 0:
                    pairs[left, right] = pairs[right, left] = used
                    keys[used, 0] = left
                    keys[used, 1] = right
                    used += 1
    events = np.nonzero(remaining)
    result = np.empty((size, 2), np.uint16)
    active = np.zeros(used, np.int32)
    weights = np.empty(used, np.int64)
    event_keys = np.zeros((len(events[0]), 5), np.int32)
    for event in range(len(events[0])):
        col, src, dest = events[0][event], events[1][event], events[2][event]
        for idx in range(4):
            if (src >> idx) & 1:
                for pos in range(4):
                    if (dest >> pos) & 1:
                        event_keys[event, 0] += 1
                        event_keys[event, event_keys[event, 0]] = pairs[cols[col, idx], cols[col, pos]]
    length = 0
    for step in range(size):
        weights[:] = 0
        for event in range(len(events[0])):
            weight = remaining[events[0][event], events[1][event], events[2][event]]
            for idx in range(1, event_keys[event, 0] + 1):
                weights[event_keys[event, idx]] += weight
        key = np.argmax(weights)
        if weights[key] <= 0:
            break
        active[key] = size + length
        result[length] = keys[key]
        length += 1
        for event in range(len(events[0])):
            for idx in range(1, event_keys[event, 0] + 1):
                if event_keys[event, idx] == key:
                    remaining[events[0][event], events[1][event], events[2][event]] = 0
    cost.fill(0)
    donor_options.fill(0)
    for col, group in enumerate(cols):
        for idx in range(4):
            for pos in range(idx):
                value = active[pairs[group[idx], group[pos]]]
                names[col, idx, pos] = names[col, pos, idx] = value
        for idx in range(4):
            for pos in range(idx):
                choices = 0
                for other in range(4):
                    if other != idx and other != pos:
                        if names[col, idx, other] | names[col, pos, other]:
                            choices += 1
                            donor_options[col, (1 << idx) + (1 << pos)] |= 1 << other
                fee = 12 // (1 + choices)
                cost[group[idx], group[pos]] += fee
                cost[group[pos], group[idx]] += fee
    return result[:length]
