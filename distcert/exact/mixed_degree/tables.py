"""Tables and extra checks of the mixed_degree search.

compact_graph restricts the Tanner graph to the qubits of one block, and pair_tables records which checks share
qubits. A fan is the sum of a check and, for its qubits, one further check through each; fans builds fans around a
root, select chooses fans that cover sampled nodes, and cache_bank precomputes the bit tables for packing with them.
aligned derives the qubit order and the blocks of low-degree qubits from the covering structure.
"""

import numpy as np
from numba.extending import register_jitable
from numba import njit
from ..witness_algebra import ctz as trail, popcount as pop
from ..trees import orbit_order
from ..pattern_opening import identify


@njit(cache=True, no_cfunc_wrapper=True)
def compact_graph(graph, active, checks, rank):
    fullrows, sizes, fullcols, degree = graph
    count = len(checks)
    width = len(active)
    to_col = np.full(len(degree), -1, np.int32)
    to_row = np.full(len(sizes), -1, np.int32)
    for idx, col in enumerate(active):
        to_col[col] = idx
    for idx, row in enumerate(checks):
        to_row[row] = idx
    cols = np.zeros((width, fullcols.shape[1]), np.uint16)
    positions = np.zeros_like(cols, np.uint32)
    rows = np.zeros((count, fullrows.shape[1]), np.uint16)
    lens = np.zeros(count, np.int32)
    deg = np.empty(width, np.int32)
    maxlen = 0
    for idx, col in enumerate(active):
        deg[idx] = degree[col]
        for offset in range(deg[idx]):
            row = to_row[fullcols[col, offset]]
            cols[idx, offset] = row
            positions[idx, offset] = 1 << lens[row]
            rows[row, lens[row]] = idx
            lens[row] += 1
            maxlen = max(maxlen, lens[row])
    return rows[:, :maxlen].copy(), lens, cols, deg, positions, rank[active]


@njit(cache=True, no_cfunc_wrapper=True)
def pair_tables(graph, fresh):
    rows, lens, cols, degree, positions, rank = graph
    height = len(rows)
    common = np.zeros((height, height), np.uint32)
    path = common if fresh else np.zeros((height, height), np.uint32)
    channels = common if fresh else np.zeros((height, height), np.uint32)
    low = np.zeros(height, np.uint32)
    minimum = degree.min()
    for row in range(height):
        for pos in range(lens[row]):
            col = rows[row, pos]
            if degree[col] == minimum:
                low[row] |= 1 << pos
            channel = 0
            for offset in range(degree[col]):
                other = cols[col, offset]
                if other != row:
                    common[row, other] |= 1 << pos
                    if fresh:
                        continue
                    for idx in range(lens[other]):
                        adj = rows[other, idx]
                        if adj == col or degree[adj] != minimum:
                            continue
                        for hit in range(degree[adj]):
                            target = cols[adj, hit]
                            if target != row and target != other:
                                path[row, target] |= 1 << pos
                                if minimum == 3 and degree[col] == minimum:
                                    channels[row, target] |= 1 << (pos + channel * 16)
                    channel += 1
    return common, path, low, channels


@register_jitable(cache=True, no_cfunc_wrapper=True)
def neighborhood(graph, root, limit):
    rows, lens, cols, degree, positions, rank = graph
    todo = np.empty(len(cols), np.int32)
    start = 0
    tail = 1
    todo[0] = root
    dist = np.full(len(cols), 999, np.int32)
    dist[root] = 0
    centers = np.empty((len(rows), 2), np.int32)
    count = 0
    seen = np.zeros(len(rows), np.uint8)
    while start < tail:
        col = todo[start]
        start += 1
        if dist[col] >= limit:
            break
        for offset in range(degree[col]):
            row = cols[col, offset]
            if seen[row]:
                continue
            seen[row] = 1
            centers[count, 0] = row
            centers[count, 1] = col
            count += 1
            for pos in range(lens[row]):
                adj = rows[row, pos]
                if dist[adj] == 999 and rank[adj] >= rank[root]:
                    dist[adj] = dist[col] + 1
                    todo[tail] = adj
                    tail += 1
    return centers[:count], dist


@njit(cache=True, no_cfunc_wrapper=True)
def fans(graph, root, size, maxrefs, mode, limit):
    rows, lens, cols, degree, positions, rank = graph
    centers, dist = neighborhood(graph, root, limit)
    source = np.zeros((size, 18), np.int32)
    chosen = 0
    counter = 0
    neighbors = np.zeros(18, np.int32)
    for cycle in range(2):
        for idx in range(len(centers)):
            row, skip = centers[idx]
            repeats = 2 if idx < degree[root] else 1
            if mode == 1:
                repeats = 4 if idx < degree[root] else 1
            for rep in range(repeats):
                if chosen == size:
                    return source[:chosen], counter
                length = 1
                neighbors[0] = row
                for offset in range(lens[row]):
                    col = rows[row, offset]
                    if col == skip or rank[col] < rank[root]:
                        continue
                    best = -100000
                    target = -1
                    for hit in range(degree[col]):
                        other = cols[col, hit]
                        if other == row:
                            continue
                        reward = 0
                        for pos in range(lens[other]):
                            adj = rows[other, pos]
                            if rank[adj] >= rank[root]:
                                reward += dist[adj] - dist[col] - 1
                        reward = 100 * reward + ((col * 231 + other * 83 + rep * 37 + cycle * 47) % 97)
                        if rep == 1 and idx < degree[root]:
                            reward = -reward
                        if reward > best:
                            best = reward
                            target = other
                    if target >= 0:
                        fresh = True
                        for test in range(length):
                            if neighbors[test] == target:
                                fresh = False
                        if fresh:
                            neighbors[length] = target
                            length += 1
                if length <= 1 or counter + length > maxrefs:
                    continue
                source[chosen, 0] = length
                for hit in range(length):
                    source[chosen, hit + 1] = neighbors[hit]
                chosen += 1
                counter += length
            if chosen == size or counter >= maxrefs:
                break
    return source[:chosen], counter


@njit(cache=True, no_cfunc_wrapper=True)
def cache_bank(graph, root, source, preview):
    rows, lens, cols, degree, positions, rank = graph
    height = len(rows)
    odd = np.zeros(height, np.uint64)
    member = np.zeros(len(cols), np.uint64)
    compatible = np.zeros(64, np.uint64)
    for idx in range(len(source)):
        bit = np.uint64(1) << np.uint64(idx)
        for pos in range(source[idx, 0]):
            row = source[idx, pos + 1]
            odd[row] |= bit
            for offset in range(lens[row]):
                col = rows[row, offset]
                member[col] ^= bit
    for col in range(len(cols)):
        if col == root or rank[col] < rank[root]:
            continue
        bits = member[col]
        while bits:
            idx = np.int32(trail(bits))
            compatible[idx] |= member[col]
            bits &= bits - np.uint64(1)
    for idx in range(len(source)):
        compatible[idx] = ~(compatible[idx] | (np.uint64(1) << np.uint64(idx)))
    collisions = np.zeros((height, 2, 32), np.uint64)
    for row in range(height):
        for pos in range(min(10, lens[row])):
            col = rows[row, pos]
            word = member[col]
            if word:
                for index in range(1, 32):
                    if index & (1 << (pos % 5)):
                        collisions[row, pos // 5, index] |= word
    shadow = np.zeros((height, rows.shape[1]), np.uint64)
    if not preview:
        return odd, member, compatible, collisions, shadow
    omitted = np.zeros_like(shadow)
    for row in range(height):
        mask = np.uint64(0)
        for pos in range(lens[row]):
            omitted[row, pos] = mask
            adj = rows[row, pos]
            if rank[adj] >= rank[root]:
                mask |= member[adj]
        mask = np.uint64(0)
        for pos in range(lens[row] - 1, -1, -1):
            omitted[row, pos] |= mask
            adj = rows[row, pos]
            if rank[adj] >= rank[root]:
                mask |= member[adj]
    for row in range(height):
        for pos in range(lens[row]):
            col = rows[row, pos]
            mask = np.uint64(0)
            for hit in range(degree[col]):
                target = cols[col, hit]
                if target != row:
                    mask |= omitted[target, np.int32(trail(positions[col, hit]))]
            shadow[row, pos] = mask
    return odd, member, compatible, collisions, shadow


def aligned(bundle, graph, syms, variant=0):
    cover, colors, high, low = bundle
    rows, _, cols, degree = graph
    width = len(degree)
    parts, pairs = divmod(colors[:width], low + high)
    maps = identify(cover, colors, width, len(rows), high, low)
    if not len(maps):
        return None
    base = np.flatnonzero(maps[0, :width] >= 0)
    rowids = np.flatnonzero(maps[0, width:] >= 0)
    lowcols = maps[:, base]
    lowrows = np.ascontiguousarray(maps[:, width + rowids] - width)
    if not np.array_equal(np.sort(lowcols.ravel()), np.flatnonzero(degree == low)):
        return None
    if not np.array_equal(np.sort(lowrows.ravel()), np.arange(len(rows))):
        return None
    if (
        np.any(parts[lowcols] != np.arange(high)[:, None])
        or np.any(pairs[lowcols] != pairs[base])
        or np.any(pairs[base] >= high)
    ):
        return None
    highcols = np.flatnonzero(degree == high)
    high_ids = parts[highcols] * low + pairs[highcols]
    if variant == 1:
        high_ids = pairs[highcols] * low + parts[highcols]
    if variant == 2:
        high_ids = (parts[highcols] + pairs[highcols]) % low * low + parts[highcols]
    groups = np.empty(width, np.int32)
    groups[highcols] = np.unique(high_ids, return_inverse=True)[1]
    groups[lowcols] = low * low + np.arange(high)[:, None] * high + pairs[base]
    sequence = np.argsort(pairs[base], kind="stable")
    lowcols = lowcols[:, sequence].copy()
    highcols = highcols[np.argsort(groups[highcols], kind="stable")]
    order = np.concatenate((highcols, lowcols.ravel())).astype(np.int32)
    roots, orbit = orbit_order(order, syms)
    if len(roots) != high * high + low * low or not np.array_equal(orbit, groups):
        return None
    return order, groups, lowcols, lowrows


@njit(cache=True, no_cfunc_wrapper=True)
def select(graph, samples, count, size, budget, boost, tries):
    rows, lens, cols, degree, positions, rank = graph
    nwords = (count + 63) // 64
    hits = np.zeros(len(rows), np.int32)
    for sample in range(count):
        for slot in range(samples[sample, 0]):
            hits[samples[sample, slot + 1]] += 1
    centers = np.argsort(-hits)
    centres = min(len(centers), size * 3)
    lookup = np.full(len(rows), -1, np.int32)
    for idx in range(centres):
        if hits[centers[idx]] < 2:
            centres = idx
            break
        lookup[centers[idx]] = idx
    legal = np.zeros((centres, rows.shape[1], cols.shape[1] + 1, nwords), np.uint64)
    good = np.zeros((centres, nwords), np.uint64)
    busy = np.full(len(cols), -1, np.int32)
    oddrow = np.full(len(rows), -1, np.int32)
    for sample in range(count):
        word = sample >> 6
        bit = np.uint64(1) << np.uint64(sample & 63)
        length = samples[sample, 0]
        for idx in range(length):
            row = samples[sample, idx + 1]
            oddrow[row] = sample
            mask = np.int32(samples[sample, idx + 17])
            while mask:
                busy[rows[row, np.int32(trail(np.uint64(mask)))]] = sample
                mask &= mask - 1
        for idx in range(length):
            row = samples[sample, idx + 1]
            label = lookup[row]
            if label < 0:
                continue
            valid = True
            for pos in range(lens[row]):
                col = rows[row, pos]
                if busy[col] != sample:
                    legal[label, pos, 0, word] |= bit
                    continue
                found = False
                for hit in range(degree[col]):
                    other = cols[col, hit]
                    if oddrow[other] == sample:
                        continue
                    ok = True
                    for test in range(lens[other]):
                        adj = rows[other, test]
                        if adj != col and busy[adj] == sample:
                            ok = False
                            break
                    if ok:
                        legal[label, pos, hit + 1, word] |= bit
                        found = True
                if not found:
                    valid = False
                    break
            if valid:
                good[label, word] |= bit
    selected = np.zeros((size, 18), np.int32)
    refs = 0
    mask = np.zeros(nwords, np.uint64)
    sources = np.zeros((tries * centres, 18), np.int32)
    cover = np.zeros((tries * centres, nwords), np.uint64)
    counts = np.zeros(tries * centres, np.int32)
    total = 0
    for label in range(centres):
        row = centers[label]
        for attempt in range(tries):
            mask[:] = good[label]
            length = 1
            sources[total, 1] = row
            for num in range(lens[row]):
                pos = (num + attempt) % lens[row]
                col = rows[row, pos]
                top = 0
                picked = -1
                for option in range(degree[col] + 1):
                    score = 0
                    for idx in range(nwords):
                        score += np.int32(pop(mask[idx] & legal[label, pos, option, idx]))
                    score *= 12 if option == 0 else 10
                    if score > top:
                        picked = option
                        top = score
                if top == 0:
                    length = 0
                    break
                if picked:
                    other = cols[col, picked - 1]
                    unique = True
                    for earlier in range(length):
                        if sources[total, earlier + 1] == other:
                            unique = False
                    if unique:
                        length += 1
                        sources[total, length] = other
                for idx in range(nwords):
                    mask[idx] &= legal[label, pos, picked, idx]
            if length < 2:
                break
            sources[total, 0] = length
            cover[total] = mask
            for idx in range(nwords):
                counts[total] += np.int32(pop(mask[idx]))
                good[label, idx] &= ~mask[idx]
            total += 1
    mask[:] = ~np.uint64(0)
    num = 0
    used = np.zeros(len(rows), np.int32)
    for step in range(size):
        best = 0
        winner = -1
        for cand in range(total):
            cost = sources[cand, 0]
            if refs + cost > budget or not counts[cand]:
                continue
            row = sources[cand, 1]
            gain = 0
            for idx in range(nwords):
                gain += np.int32(pop(mask[idx] & cover[cand, idx]))
            value = (gain * 100 + boost * counts[cand]) * 100 // ((cost + 2) * (4 + used[row]))
            if value > best:
                winner = cand
                best = value
        if winner < 0:
            break
        selected[num] = sources[winner]
        used[sources[winner, 1]] += 1
        counts[winner] = 0
        refs += sources[winner, 0]
        num += 1
        for idx in range(nwords):
            mask[idx] &= ~cover[winner, idx]
    return selected[:num], refs
