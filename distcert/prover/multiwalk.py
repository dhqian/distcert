"""Resumable depth-first search of one level below a fixed root qubit, used by stepped. It works on bit masks of the
root's component, writes SPLIT_CHECK, SPLIT_QUBIT and single-row CLOSE_STAB records, and closes nodes with the packing
routines of greedy_pack, walk_pack448, walk_pack1024 and batchpack, chosen by the number of mask words. walk() returns
when the output buffer is full, when the subtree of the root is finished, or at a node of zero syndrome, which the
caller tests for a stabilizer."""

import numpy as np
from numba import njit
from .pack_records import put
from .greedy_pack import compact, triple, population
from .walk_pack448 import seven
from .walk_pack1024 import wide
from . import batchpack
from numba.cpython.unsafe.numbers import trailing_zeros


@njit(cache=True, _nrt=False)
def crowded_pivot(odd, amount, masks, free, reverse, conflict):
    best = 2
    for part in range(len(free)):
        single = double = many = four = five = np.uint64(0)
        for cursor in range(amount):
            bits = masks[odd[cursor], part]
            five |= four & bits
            four |= many & bits
            many |= double & bits
            double |= single & bits
            single |= bits
        for hits, bits in ((5, five), (4, four), (3, many)):
            if hits > best and (bits & free[part]):
                best = hits
                conflict = reverse[part * 64 + trailing_zeros(bits & free[part])]
    return conflict


@njit(inline="always")
def flip(col, columns, odd, loc_odd, amount):
    for idx in range(1, columns[col, 0] + 1):
        row = columns[col, idx]
        at = loc_odd[row]
        if at < 0:
            loc_odd[row] = amount
            odd[amount] = row
            amount += 1
        else:
            amount -= 1
            last = odd[amount]
            odd[at] = last
            loc_odd[last] = at
            loc_odd[row] = -1
    return amount


@njit(cache=True, _nrt=False)
def choose(checks, columns, odd, amount, state, root, freq, penalty):
    best = 1 << 30
    pivot = -1
    if penalty:
        for idx in range(amount):
            row = odd[idx]
            for slot in range(1, checks[row, 0] + 1):
                col = checks[row, slot]
                freq[col] += 1
    for idx in range(amount):
        row = odd[idx]
        score = 0
        for slot in range(1, checks[row, 0] + 1):
            col = checks[row, slot]
            if col >= root and not state[col]:
                shared = freq[col] - 1 if penalty else 0
                score += 8 + penalty * shared
        if score < best:
            best = score
            pivot = row
    if penalty:
        for idx in range(amount):
            row = odd[idx]
            for slot in range(1, checks[row, 0] + 1):
                freq[checks[row, slot]] = 0
    return pivot


def init_state(graph, maximum, count):
    checks, columns, stabs, _, _, _ = graph
    size = len(columns)
    control = np.zeros(6, np.int64)
    frames = np.empty((size + 2, 4), np.int32)
    trail = np.empty(size + 2, np.int32)
    state = np.zeros(size, np.int8)
    odd = np.empty(len(checks), np.int32)
    loc_odd = np.full(len(checks), -1, np.int32)
    hits = np.zeros(len(stabs), np.int32)
    weights = np.zeros(count, np.int32)
    seen = np.zeros(len(checks), np.uint8)
    seq = np.empty(4 * maximum + checks.shape[1] + 4, np.int32)
    freq = np.zeros(size, np.int32)
    ranked = np.empty_like(odd)
    return (control, frames, trail, state, odd, loc_odd, hits, freq, ranked), (seq, weights, seen)


@njit(cache=True, _nrt=False)
def edge_cost(
    checks, columns, odd, amount, masks, free, neighbors, reverse, freq, layers, cached, extra, inside, options
):
    if not cached:
        for part in range(3):
            single = double = np.uint64(0)
            for idx in range(amount):
                raw = masks[odd[idx], part]
                double |= single & raw
                single |= raw
            layers[1, part] = single & free[part]
            layers[2, part] = double & free[part]
    for part in range(3):
        bits = free[part] if options[0] and len(extra) else layers[1, part]
        while bits:
            col = reverse[part * 64 + trailing_zeros(bits)]
            price = 6 - 9 * (columns[col, 0] - 5)
            if len(extra) and (layers[1, part] & (np.uint64(1) << trailing_zeros(bits))):
                price += 5
            bits &= bits - np.uint64(1)
            for word in range(3):
                raw = neighbors[col, word]
                price += (
                    2 * population(raw & layers[1, word])
                    + population(raw & layers[2, word])
                    - population(raw & free[word])
                )
            freq[col] = price
    for idx in range(amount):
        row = odd[idx]
        bonus = 7
        for part in range(3):
            bonus -= population(masks[row, part] & free[part]) + population(masks[row, part] & layers[2, part])
        for part in range(3):
            bits = masks[row, part] & free[part]
            while bits:
                col = reverse[part * 64 + trailing_zeros(bits)]
                bits &= bits - np.uint64(1)
                freq[col] += bonus
    best = 1 << 30
    pivot = -1
    for idx in range(amount):
        row = odd[idx]
        score = 0
        for part in range(3):
            bits = masks[row, part] & free[part]
            while bits:
                col = reverse[part * 64 + trailing_zeros(bits)]
                bits &= bits - np.uint64(1)
                price = freq[col]
                score += price + (6 * price * price >> 8)
        if score < best:
            best = score
            pivot = row
    if options[0]:
        best = best * options[0] // 100
        for idx in range(len(extra)):
            singles = 0
            for part in range(3):
                singles += population(extra[idx, part] & inside[part])
            if singles & 1:
                score = 0
                for part in range(3):
                    bits = extra[idx, part] & free[part]
                    while bits:
                        col = reverse[part * 64 + trailing_zeros(bits)]
                        bits &= bits - np.uint64(1)
                        price = max(1, freq[col])
                        score += price + (6 * price * price >> 8)
                if score < best:
                    pivot = np.int64(extra[idx, 3])
                    best = score
    return pivot


@njit(cache=True, _nrt=False)
def walk(limit, root, graph, stack, island, workspace, stream, denom, strategy, penalty, grow, neighbors, extra):
    checks, columns, stabs, linked, pairs, order = graph
    control, frames, trail, state, odd, loc_odd, hits, freq, ranked, options = stack
    local, reverse, masks, free = island
    inside = workspace[0][3]
    depth, end, amount, weight, current, nodes = control
    pos = 0
    stop = len(stream) - 16 * (limit * 4 + checks.shape[1] + 10)
    reason = 0
    while True:
        if pos >= stop:
            reason = 1
            break
        if current != -1:
            nodes += 1
            stab = -1
            if current >= 0:
                trail[end] = current
                end += 1
                bit = local[current]
                if len(extra):
                    inside[bit >> 6] ^= np.uint64(1) << (bit & 63)
                free[bit >> 6] ^= np.uint64(1) << (bit & 63)
                state[current] = 1
                weight += 1
                amount = flip(current, columns, odd, loc_odd, amount)
                for slot in range(1, linked[current, 0] + 1):
                    row = linked[current, slot]
                    hits[row] += 2
                    if hits[row] >= stabs[row, 0]:
                        if hits[row] > stabs[row, 0] or state[stabs[row, 1]] != 1:
                            stab = row
            if amount == 0:
                frames[depth, 0] = current
                current = -1
                reason = 2
                break
            if weight < limit:
                if stab >= 0:
                    stream[pos] = 36
                    stream[pos + 1] = 1
                    pos = put(stream, pos + 2, stab)
                else:
                    budget = limit - weight
                    after, conflict = pos, -1
                    if amount >= budget:
                        if len(free) == 4 and denom == 2 and grow:
                            after, conflict = batchpack.triple(
                                odd,
                                loc_odd,
                                amount,
                                budget,
                                columns,
                                pairs,
                                masks,
                                reverse,
                                free,
                                workspace,
                                stream,
                                pos,
                                strategy,
                                grow,
                                ranked,
                                extra,
                                inside,
                                options,
                            )
                        elif len(free) == 3 and denom == 2 and grow:
                            after, conflict = triple(
                                odd,
                                loc_odd,
                                amount,
                                budget,
                                columns,
                                pairs,
                                masks,
                                reverse,
                                free,
                                workspace,
                                stream,
                                pos,
                                strategy,
                                grow,
                                ranked,
                            )
                        elif len(free) == 3:
                            after, conflict = compact(
                                odd,
                                loc_odd,
                                amount,
                                budget,
                                columns,
                                pairs,
                                masks,
                                reverse,
                                free,
                                workspace,
                                stream,
                                pos,
                                denom,
                                strategy,
                                grow,
                                3,
                            )
                        elif len(free) == 8 and denom == 1 and grow == 3 and amount < 64 and len(reverse) <= 448:
                            after, conflict = seven(
                                odd,
                                loc_odd,
                                amount,
                                budget,
                                columns,
                                pairs,
                                masks,
                                reverse,
                                free,
                                workspace,
                                stream,
                                pos,
                                ranked,
                            )
                        elif len(free) == 16 and strategy == 10 and amount < 64:
                            after, conflict = wide(
                                odd,
                                loc_odd,
                                amount,
                                budget,
                                columns,
                                pairs,
                                masks,
                                reverse,
                                free,
                                workspace,
                                stream,
                                pos,
                                ranked,
                                grow,
                            )
                        elif len(free) == 7:
                            after, conflict = compact(
                                odd,
                                loc_odd,
                                amount,
                                budget,
                                columns,
                                pairs,
                                masks,
                                reverse,
                                free,
                                workspace,
                                stream,
                                pos,
                                denom,
                                strategy,
                                grow,
                                7,
                            )
                        else:
                            after, conflict = compact(
                                odd,
                                loc_odd,
                                amount,
                                budget,
                                columns,
                                pairs,
                                masks,
                                reverse,
                                free,
                                workspace,
                                stream,
                                pos,
                                denom,
                                strategy,
                                grow,
                                0,
                            )
                    if after > pos:
                        pos = after
                    else:
                        if strategy > 8 and denom > 1:
                            conflict = crowded_pivot(odd, amount, masks, free, reverse, conflict)
                        if conflict >= 0:
                            branch = ~conflict
                        elif len(neighbors) and denom == 2:
                            branch = edge_cost(
                                checks,
                                columns,
                                odd,
                                amount,
                                masks,
                                free,
                                neighbors,
                                reverse,
                                freq,
                                workspace[0][3:],
                                amount >= budget and amount < 64 and grow != 0,
                                extra,
                                inside,
                                options,
                            )
                        else:
                            branch = choose(checks, columns, odd, amount, state, root, freq, penalty)
                        if branch < 0:
                            stream[pos] = 18
                            pos = put(stream, pos + 1, order[~branch])
                        else:
                            stream[pos] = 16
                            pos = put(stream, pos + 1, branch)
                        frames[depth, 0] = current
                        frames[depth, 1] = branch
                        frames[depth, 2] = 0
                        frames[depth, 3] = end
                        depth += 1
                        current = -3
                        if branch < 0:
                            current = ~branch
                            continue
        if current == -1:
            current = frames[depth, 0]
        while True:
            if current >= 0:
                state[current] = 2
                if len(extra):
                    bit = local[current]
                    inside[bit >> 6] ^= np.uint64(1) << (bit & 63)
                weight -= 1
                amount = flip(current, columns, odd, loc_odd, amount)
                for slot in range(1, linked[current, 0] + 1):
                    hits[linked[current, slot]] -= 2
            if depth == 0:
                state[root] = 0
                break
            branch = frames[depth - 1, 1]
            cursor = frames[depth - 1, 2]
            if branch < 0:
                if not cursor:
                    frames[depth - 1, 2] = 1
                    current = -2
                    break
            else:
                current = -3
                while cursor < checks[branch, 0]:
                    cursor += 1
                    col = checks[branch, cursor]
                    if col >= root and state[col] == 0:
                        frames[depth - 1, 2] = cursor
                        current = col
                        break
                if current >= 0:
                    break
            depth -= 1
            while end > frames[depth, 3]:
                end -= 1
                col = trail[end]
                bit = local[col]
                free[bit >> 6] ^= np.uint64(1) << (bit & 63)
                state[col] = 0
            current = frames[depth, 0]
        if depth == 0:
            break
    control[0] = depth
    control[1] = end
    control[2] = amount
    control[3] = weight
    control[4] = current
    control[5] = nodes
    return pos, reason
