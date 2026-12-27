"""Resumable depth-first search that writes the records of one subtree of a level proof into a byte buffer.

`walk` branches with SPLIT_CHECK on an odd check with few free qubits or with SPLIT_QUBIT, and closes nodes with
CLOSE_STAB on a single row of G or with a packing of odd checks in which an odd check may be replaced by its sum with
an even check that shares a qubit (CLOSE_PACK, or CLOSE_LP for fractional packings). It returns when the buffer is
nearly full or at a node without odd checks, and keeps its state in `control` so that the caller can resume it.
"""

import numpy as np
from numba.extending import register_jitable
from numba import njit, literally
from numba.cpython.unsafe.numbers import trailing_zeros


@njit(inline="always")
def put(stream, pos, value):
    if value < 128:
        stream[pos] = value
        return pos + 1
    stream[pos] = 128 | (value & 127)
    value >>= 7
    if value >= 128:
        stream[pos + 1] = 128 | (value & 127)
        pos += 1
        value >>= 7
        if value >= 128:
            stream[pos + 1] = 128 | (value & 127)
            pos += 1
            value >>= 7
    stream[pos + 1] = value
    return pos + 2


@register_jitable(cache=True, _nrt=False, no_cfunc_wrapper=True)
def write_lp(stream, pos, seq, count, denom, weights, extra, boost, clean):
    if denom == 1 and extra == 0 and clean:
        stream[pos] = 32
        pos = put(stream, pos + 1, count)
        for idx in range(count):
            pos = put(stream, pos, seq[idx])
        return pos
    unique = 0
    for idx in range(count + extra):
        row = seq[idx]
        if weights[row] == 0:
            seq[unique] = row
            unique += 1
        weights[row] += extra + 1 if idx < count else 1
    if extra:
        weights[boost] += 1 - extra
    stream[pos] = 33
    pos = put(stream, pos + 1, denom * (extra + 1))
    pos = put(stream, pos, unique)
    for idx in range(unique):
        row = seq[idx]
        pos = put(stream, pos, row)
        pos = put(stream, pos, weights[row])
        weights[row] = 0
    return pos


@register_jitable(cache=True, _nrt=False, no_cfunc_wrapper=True)
def raise_one(columns, pairs, loc_odd, masks, reverse, full, seq, count, seen):
    rows = len(pairs)
    for idx in range(count):
        row = seq[idx]
        if row >= rows or seen[row]:
            continue
        seen[row] = 1
        extra = 0
        failed = False
        for word in range(len(full)):
            bits = masks[row, word] & full[word]
            while bits:
                col = reverse[word * 64 + trailing_zeros(bits)]
                found = False
                for slot in range(1, columns[col, 0] + 1):
                    other = columns[col, slot]
                    if loc_odd[other] >= 0 or pairs[row, other] < 0:
                        continue
                    busy = np.uint64(0)
                    for part in range(len(full)):
                        busy |= full[part] & ~masks[row, part] & masks[other, part]
                    if busy == 0:
                        seq[count + extra] = pairs[row, other]
                        extra += 1
                        bits &= ~masks[other, word]
                        found = True
                        break
                if not found:
                    failed = True
                    break
            if failed:
                break
        if not failed and extra:
            return extra, row
    return 0, -1


@njit(inline="always")
def population(bits):
    bits -= (bits >> 1) & np.uint64(0x5555555555555555)
    bits = (bits & np.uint64(0x3333333333333333)) + ((bits >> 2) & np.uint64(0x3333333333333333))
    bits = (bits + (bits >> 4)) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return np.int64((bits * np.uint64(0x0101010101010101)) >> 56)


@njit(cache=True, no_cfunc_wrapper=True)
def compact(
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
    span,
):
    width = literally(span) or len(free)
    layers, seq, weights, seen, paired = workspace
    full = layers[0]
    for part in range(width):
        full[part] = 0
        layers[1, part] = 0
        layers[2, part] = 0
    count = 0
    target = denom * budget
    conflict = -1
    peak = -1
    rounds = denom
    starting = denom
    for iteration in range(denom + 2 if grow else denom):
        if iteration == rounds:
            if count == target:
                for idx in range(amount):
                    seen[odd[idx]] = 0
                extra, boost = raise_one(columns, pairs, loc_odd, masks, reverse, full, seq, count, seen)
                if extra:
                    return write_lp(stream, pos, seq, count, denom, weights, extra, boost, False), -1
            if count < target - grow:
                break
            for part in range(width):
                layers[denom, part] = full[part]
                full[part] = 0
            denom += 1
            target += budget
            rounds += 2
        for cursor in range(amount):
            idx = cursor if denom == starting else amount - 1 - cursor
            row = odd[idx]
            label = row
            used = len(pairs)
            hit = -1
            for part in range(width):
                bits = full[part] & masks[row, part]
                if bits:
                    hit = part * 64 + trailing_zeros(bits)
                    break
            if hit >= 0:
                col = reverse[hit]
                clash = np.uint64(0)
                impossible = np.uint64(0)
                for part in range(width):
                    raw = full[part] & masks[row, part]
                    if part == (hit >> 6):
                        raw &= raw - np.uint64(1)
                    clash |= raw
                    impossible |= raw & ~paired[col, part]
                last = 0 if impossible else columns[col, 0]
                best = 1 << 30
                for slot in range(1, last + 1):
                    other = columns[col, slot]
                    if loc_odd[other] >= 0 or pairs[row, other] < 0:
                        continue
                    busy = np.uint64(0)
                    for part in range(width):
                        busy |= full[part] & (masks[row, part] ^ masks[other, part])
                    if busy == 0:
                        if not grow:
                            used = other
                            label = pairs[row, other]
                            break
                        score = 0
                        for part in range(width):
                            raw = free[part] & (masks[row, part] ^ masks[other, part])
                            score += 3 * population(raw & layers[denom - 1, part]) + population(raw)
                        if score < best:
                            best = score
                            used = other
                            label = pairs[row, other]
                if used == len(pairs):
                    if conflict == -1:
                        conflict = col
                    if iteration == rounds - 1:
                        hits = 0
                        for slot in range(1, columns[col, 0] + 1):
                            hits += loc_odd[columns[col, slot]] >= 0
                        value = 8 * int(clash == 0) + hits
                        if value > peak:
                            peak = value
                            conflict = col
                    continue
            seq[count] = label
            count += 1
            if count > target:
                return write_lp(stream, pos, seq, count, denom, weights, 0, -1, True), -1
            for part in range(width):
                bits = (masks[row, part] ^ masks[used, part]) & free[part]
                if denom == 1:
                    full[part] |= bits
                else:
                    full[part] |= layers[denom - 1, part] & bits
                    if denom >= 4:
                        layers[3, part] |= layers[2, part] & bits
                    if denom >= 3:
                        layers[2, part] |= layers[1, part] & bits
                    layers[1, part] |= bits
    if count == target and (denom != starting or not grow):
        for idx in range(amount):
            seen[odd[idx]] = 0
        extra, boost = raise_one(columns, pairs, loc_odd, masks, reverse, full, seq, count, seen)
        if extra:
            return write_lp(stream, pos, seq, count, denom, weights, extra, boost, False), -1
    if count < target - strategy:
        conflict = -1
    return pos, conflict


@register_jitable(cache=True, _nrt=False, no_cfunc_wrapper=True)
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


@register_jitable(cache=True, _nrt=False, no_cfunc_wrapper=True)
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
    return (control, frames, trail, state, odd, loc_odd, hits, freq), (seq, weights, seen)


@njit(cache=True, _nrt=False, no_cfunc_wrapper=True)
def walk(limit, root, graph, stack, island, workspace, stream, denom, strategy, penalty, grow):
    checks, columns, stabs, linked, pairs, order = graph
    control, frames, trail, state, odd, loc_odd, hits, freq = stack
    local, reverse, masks, free = island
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
                        if len(free) == 7:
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
