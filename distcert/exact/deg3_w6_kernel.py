"""Proof kernel for codes with checks of weight six and qubits of degree three, with up to 256 extra checks.

install compiles bit-set tables of the extra checks (compile_tables, intersections) and switches the proof to expand,
which walks the tree of one level like odd_extra_kernel.expand. Its packings may exchange odd checks for odd extra
checks (replace, cluster), predict chooses the odd check to branch on, and a node can also be closed by the sum of two
stabilizers that meet at a qubit outside the path (CLOSE_STAB with two terms, found by join).
"""

import numpy as np
from numba.extending import register_jitable
from numba import njit
from .witness_algebra import bit, ctz, popcount
from .trees import flip_mask, toggle, in_span, terminal, quick, write, scratch_pack, prune
from .perimeter import narrow_pack
from .main_kernel import narrow, narrow_memory
from .sampled_kernel import masked_row, extend


@njit(cache=True, no_cfunc_wrapper=True)
def compile_tables(rows, cols, edge, joint, sources, overlap):
    masks = np.zeros((len(rows), 64, 4), np.uint64)
    incidence = np.zeros((len(rows), 4), np.uint64)
    parity = np.zeros((len(cols), 4), np.uint64)
    survival = np.zeros((len(rows), 6, 4), np.uint64)
    cross = np.zeros((len(rows), len(rows)), np.uint64)
    for extra in range(len(sources)):
        word = extra >> 6
        flag = bit(extra)
        for pos in range(1, sources[extra, 0] + 1):
            incidence[sources[extra, pos], word] |= flag
        for row in range(len(rows)):
            mask = np.int64(overlap[extra, row])
            while mask:
                low = mask & -mask
                masks[row, low, word] |= flag
                mask ^= low
    for row in range(len(rows)):
        for mask in range(1, 64):
            low = mask & -mask
            for word in range(4):
                masks[row, mask, word] |= masks[row, mask - low, word] | masks[row, low, word]
    for row in range(len(rows)):
        for pos in range(6):
            col = rows[row, pos + 1]
            for word in range(4):
                parity[col, word] = masks[row, 1 << pos, word]
                survival[row, pos, word] = ~np.uint64(0)
            for slot in range(1, 4):
                added = cols[col, slot]
                if added == row:
                    continue
                for word in range(4):
                    survival[row, pos, word] &= ~masks[added, 63 ^ edge[col, slot], word]
                for other in range(len(rows)):
                    cross[row, other] |= np.uint64(joint[other, added]) << (6 * pos)
    return masks, incidence, parity, survival, cross


@register_jitable(cache=True, no_cfunc_wrapper=True)
def hits_of(active, count, avail, masks, incidence, work):
    for word in range(4):
        work[0, word] = 0
        work[1, word] = 0
        work[2, word] = 0
    for idx in range(count):
        row = active[idx]
        free = avail[row]
        for word in range(4):
            touch = masks[row, free, word]
            work[0, word] ^= incidence[row, word]
            work[2, word] |= work[1, word] & touch
            work[1, word] |= touch


@register_jitable(cache=True, no_cfunc_wrapper=True)
def replace(active, count, avail, joint, masks, remote, work, stored, depth, branch, config):
    left = -1
    right = -1
    for idx in range(count):
        row = active[idx]
        for pos in range(idx):
            if joint[row, active[pos]] & avail[row]:
                if left < 0 and right < 0:
                    left, right = idx, pos
                else:
                    if left != idx and left != pos:
                        left = -1
                    if right != idx and right != pos:
                        right = -1
                    if left < 0 and right < 0:
                        return -1
    if left < 0 and right < 0:
        for word in range(4):
            free = work[0, word] & ~work[1, word]
            if free:
                for idx in range(count):
                    stored[depth, idx] = active[idx]
                stored[depth, count] = len(avail) + word * 64 + ctz(free)
                return 0
        if config < 4:
            return -1
    for idx in range(count):
        if (left >= 0 or right >= 0) and (idx != left and idx != right):
            continue
        row = active[idx]
        size = 0
        for word in range(4):
            free = work[0, word] & ~work[2, word] & (~work[1, word] | masks[row, avail[row], word])
            while free:
                extra = word * 64 + ctz(free)
                free &= free - np.uint64(1)
                for pos in range(size):
                    if not remote[extra, branch[-1, pos]]:
                        for slot in range(count):
                            stored[depth, slot] = active[slot]
                        stored[depth, idx] = len(avail) + extra
                        stored[depth, count] = len(avail) + branch[-1, pos]
                        return 0
                if size < 16:
                    branch[-1, size] = extra
                    size += 1
    return -1


@njit(cache=True, no_cfunc_wrapper=True)
def intersections(cols, edge, overlap):
    result = np.full((len(overlap), len(overlap)), -1, np.int32)
    touched = np.empty(len(overlap), np.int32)
    for col in range(len(cols)):
        count = 0
        for idx in range(len(overlap)):
            if overlap[idx, cols[col, 1]] & edge[col, 1]:
                for pos in range(count):
                    other = touched[pos]
                    result[idx, other] = result[other, idx] = col if result[idx, other] == -1 else -2
                touched[count] = idx
                count += 1
    return result


@njit(inline="always", cache=True)
def combine(first, second):
    if first == -1 or first == second:
        return second
    if second == -1:
        return first
    return -2


@njit(inline="always", cache=True)
def contact(left, right, table, avail, cols, edge, action):
    col = table[left, right]
    if col < 0:
        return col
    if not (avail[cols[col, 1]] & edge[col, 1]):
        return -1
    return col if action > 1 else -2


@register_jitable(cache=True, no_cfunc_wrapper=True)
def cluster(active, count, rows, cols, edge, joint, avail, overlap, table, stored, depth, branch, work, action):
    shared = -1
    for idx in range(count):
        row = active[idx]
        collision = np.uint64(0)
        for pos in range(idx):
            collision |= np.uint64(joint[row, active[pos]])
        collision &= np.uint64(avail[row])
        if collision:
            if popcount(collision) > 1:
                return -1
            shared = combine(shared, rows[row, ctz(collision) + 1])
            if shared == -2:
                return -1
    best = -2
    size = 0
    for turn in range(2):
        if best != -2:
            break
        for word in range(4):
            free = work[0, word] & (~work[1, word] if turn == 0 else work[1, word] & ~work[2, word])
            while free:
                extra = word * 64 + ctz(free)
                free &= free - np.uint64(1)
                conflict = shared
                if turn:
                    for pos in range(count):
                        row = active[pos]
                        mask = np.uint64(overlap[extra, row] & avail[row])
                        if mask:
                            conflict = -2 if popcount(mask) > 1 else combine(shared, rows[row, ctz(mask) + 1])
                            break
                    if conflict == -2:
                        continue
                for prev in range(1, size):
                    first = branch[-1, prev]
                    hit = combine(conflict, branch[-1, 16 + prev])
                    if hit == -2:
                        continue
                    hit = combine(hit, contact(first, extra, table, avail, cols, edge, action))
                    if hit == -2:
                        continue
                    for idx in range(prev):
                        second = branch[-1, idx]
                        last = combine(hit, branch[-1, 16 + idx])
                        last = combine(last, contact(second, extra, table, avail, cols, edge, action))
                        last = combine(last, contact(second, first, table, avail, cols, edge, action))
                        if last == -2 or (best != -2 and last >= 0):
                            continue
                        stored[depth, count] = len(rows) + first
                        stored[depth, count + 1] = len(rows) + second
                        stored[depth, count + 2] = len(rows) + extra
                        best = last
                        break
                    if best == -1 or (turn and best != -2):
                        break
                if best == -1 or (turn and best != -2):
                    break
                if size < 16:
                    branch[-1, size] = extra
                    branch[-1, 16 + size] = conflict
                    size += 1
            if best == -1 or (turn and best != -2):
                break
    if best == -2:
        return -1
    for idx in range(count):
        stored[depth, idx] = active[idx]
    branch[depth, 0] = best
    return int(best >= 0)


@register_jitable(cache=True, no_cfunc_wrapper=True)
def predict(active, count, avail, joint, pairs, discount, filters, rows, work, config, gap):
    masks, incidence, parity, survival, cross = filters
    best = 1 << 30
    winner = active[0]
    for idx in range(count):
        row = active[idx]
        direct = np.uint64(0)
        near = np.uint64(0)
        free = np.uint64(avail[row] & ~discount[row])
        for pos in range(count):
            other = active[pos]
            direct |= np.uint64(joint[row, other])
            near |= np.uint64(pairs[row, other])
        cost = config[8] * popcount(free) + config[0] * popcount(free & direct) + config[1] * popcount(free & near)
        if cost >= best:
            continue
        free &= ~direct
        for word in range(4):
            work[3, word] = ~work[2, word] & (~work[1, word] | masks[row, avail[row], word])
        while free:
            place = ctz(free)
            col = rows[row, place + 1]
            free &= free - np.uint64(1)
            survived = 0
            for word in range(4):
                now = work[3, word] & (work[0, word] ^ parity[col, word])
                survived += popcount(now & survival[row, place, word])
            cost += config[2] * (survived == 0) + config[3] * (survived < 2) + config[4] * (survived < 3)
            if config[5] and near & bit(place):
                for pos in range(count):
                    other = active[pos]
                    if other != row:
                        contact = (cross[row, other] >> (6 * place)) & np.uint64(avail[other] & ~discount[other])
                        cost += config[5] * popcount(contact)
            if cost >= best:
                break
        if cost < best:
            best = cost
            winner = row
    return winner


def install(proof, parameters=()):
    data, cols, stabs, stabcols, span, layout, shells = proof.problem
    joint, edge, suffix = layout
    offers, sources, overlap, remote, slack, samples, pairs = shells
    assert len(sources) <= 256
    # empirical defaults, overridden by `parameters`: weights of the branch cost, limits and switches of the closures
    config = np.array([-16, 4, 8, 2, 1, 5, 2, 2, 16, 4, 2, 16, 8, 1, 2, 0], np.int64)
    config[: len(parameters)] = parameters
    if config[13]:
        config[13] = int(all(len(np.unique(stabcols[points, 1:])) == 13 for points in stabs[:, 1:]))
    filters = compile_tables(data[0], cols, edge, joint, sources, overlap)
    table = intersections(cols, edge, overlap)
    shells = offers, sources, overlap.astype(np.uint8), remote, slack, samples, pairs.astype(np.uint8)
    proof.problem = (*narrow(proof.problem[:6]), shells, filters, config, proof.order.argsort().astype(np.int32), table)
    proof.allocate = memory
    proof.kernel = expand


def memory(size, checks, stabilizers, target):
    state = list(narrow_memory(size, checks, stabilizers, target, True))
    state[12] = np.empty((target + 2, 32), np.int32)
    return (*state, np.empty((5, 4), np.uint64))


@register_jitable(cache=True, no_cfunc_wrapper=True)
def join(qubit, stabs, stabcols, leaders, hits, priority, path, weight):
    for place in range(1, 4):
        row = stabcols[qubit, place]
        amount = hits[row] + 2 - (leaders[row] == qubit)
        if amount < 4:
            continue
        for pos in range(1, 7):
            col = stabs[row, pos]
            if col == qubit:
                continue
            for edge in range(1, 4):
                other = stabcols[col, edge]
                if other == row or hits[other] + amount < 9:
                    continue
                if hits[other] + amount == 9:
                    if leaders[row] == col or leaders[other] == col:
                        continue
                    if (priority[leaders[row]] < priority[leaders[other]]) == (amount == 5):
                        continue
                for step in range(weight):
                    if path[step] == col:
                        break
                else:
                    return row, other
    return -1, -1


@njit(cache=True, no_cfunc_wrapper=True)
def expand(
    target, buf, data, cols, stabs, stabcols, span, tables, shells, filters, config, priority, table, state, quota, mode
):
    rows, leaders, roots, orbit, hashes, filt, costs, bridge, eligible = data
    (
        meta,
        blocked,
        kill,
        hits,
        active,
        location,
        path,
        split,
        ptr,
        pack,
        stored,
        packed,
        branch,
        graph,
        taken,
        pending,
        discount,
        work,
    ) = state
    joint, edge, suffix = tables
    fast = len(bridge) > 0
    depth, count, syndrome = meta[0], np.int64(meta[1]), meta[2]
    offset = 0
    while offset < len(buf) - 32 - 5 * target and quota > 0:
        qubit = -1
        root = ptr[0] - 1
        if depth == 0:
            if ptr[0] == len(roots):
                buf[offset] = 2
                return offset + 1, 1
            root = ptr[0]
            qubit = roots[root]
            ptr[0] += 1
            for idx in range(len(taken)):
                taken[idx] = suffix[root, idx]
        else:
            row = split[depth]
            if row < 0:
                if ptr[depth] < -row:
                    qubit = branch[depth, ptr[depth]]
                    ptr[depth] += 1
                    buf[offset] = 18
                    offset = write(buf, offset + 1, qubit)
                else:
                    buf[offset] = 32
                    offset = write(buf, offset + 1, target - depth + 1)
                    for pos in range(target - depth + 1):
                        offset = write(buf, offset, stored[depth, pos])
                    for pos in range(-row):
                        flip_mask(branch[depth, pos], cols, edge, taken)
            else:
                if pending[depth]:
                    qubit = rows[row, ctz(pending[depth]) + 1]
                    pending[depth] &= pending[depth] - np.uint64(1)
                else:
                    restore = np.uint64(ptr[depth])
                    while restore:
                        col = rows[row, ctz(restore) + 1]
                        flip_mask(col, cols, edge, taken)
                        restore &= restore - np.uint64(1)
            if qubit == -1:
                depth -= 1
                previous = path[depth]
                count = toggle(previous, cols, active, location, count)
                syndrome ^= hashes[previous]
                for idx in range(1, 4):
                    stab = stabcols[previous, idx]
                    if hits[stab] >= 4:
                        for pos in range(1, 7):
                            other = stabs[stab, pos]
                            if other != leaders[stab] or hits[stab] >= 5:
                                kill[other] -= 1
                                if not kill[other]:
                                    flip_mask(other, cols, edge, discount)
                    hits[stab] -= 2 - (leaders[stab] == previous)
                continue
        quota -= 1
        weight = depth + 1
        if weight > target:
            continue
        budget = target - weight
        flip_mask(qubit, cols, edge, taken)
        if depth:
            if fast and budget > 2 and split[depth] >= 0:
                after = quick(
                    qubit, cols, location, bridge, eligible, stored, depth, packed[depth], budget, buf, offset
                )
                if after > offset:
                    offset = after
                    continue
        if budget <= 2:
            next_hash = syndrome ^ hashes[qubit]
            if not budget and next_hash:
                continue
            if budget:
                term = terminal(qubit, cols, active, count, location, rows, hashes, filt, next_hash, budget)
                if term >= 0:
                    buf[offset] = 38
                    offset = write(buf, offset + 1, term)
                    continue
        path[depth] = qubit
        count = toggle(qubit, cols, active, location, count)
        syndrome ^= hashes[qubit]
        close = -1
        for idx in range(1, 4):
            stab = stabcols[qubit, idx]
            if hits[stab] + 2 - (leaders[stab] == qubit) >= 6:
                close = stab
                break
        if count == 0:
            if not in_span(path, weight, *span):
                buf[offset] = 3
                return offset + 1, -weight
        elif budget > 0:
            width = -1
            partner = -1
            if config[13] and close < 0 and count <= budget:
                close, partner = join(qubit, stabs, stabcols, leaders, hits, priority, path, weight)
            if close < 0 and count > budget and count < 64:
                width = prune(active, count, budget, stored, weight, branch, graph, 6, rows, joint, taken)
            if close < 0 and count == budget:
                hits_of(active, count, taken, filters[0], filters[1], work)
                width = replace(
                    active, count, taken, joint, filters[0], shells[3], work, stored, weight, branch, config[9]
                )
            if close < 0 and count + 2 == budget:
                hits_of(active, count, taken, filters[0], filters[1], work)
                width = cluster(
                    active,
                    count,
                    rows,
                    cols,
                    edge,
                    joint,
                    taken,
                    shells[2],
                    table,
                    stored,
                    weight,
                    branch,
                    work,
                    config[14],
                )
            elif close < 0 and width != 0 and count >= budget:
                status = extend(active, count, budget, location, stored, -1, joint, taken, shells, rows, 1, discount)
                if status >= 0:
                    width = int(status > 0)
                    if status:
                        branch[weight, 0] = status - 1
                    for pos in range(budget + 1):
                        stored[weight, pos] = stored[-1, pos]
                elif count == budget:
                    width = narrow_pack(
                        active, count, rows, location, taken, joint, stored, branch, weight, shells[:3], 2
                    )
            if close >= 0:
                buf[offset] = 36
                buf[offset + 1] = 1 + (partner >= 0)
                offset = write(buf, offset + 2, close)
                if partner >= 0:
                    offset = write(buf, offset, partner)
            elif width == 0:
                buf[offset] = 32
                offset = write(buf, offset + 1, budget + 1)
                for pos in range(budget + 1):
                    offset = write(buf, offset, stored[weight, pos])
            else:
                for idx in range(1, 4):
                    stab = stabcols[qubit, idx]
                    hits[stab] += 2 - (leaders[stab] == qubit)
                    if hits[stab] >= 4:
                        for pos in range(1, 7):
                            other = stabs[stab, pos]
                            if other != leaders[stab] or hits[stab] >= 5:
                                if not kill[other]:
                                    flip_mask(other, cols, edge, discount)
                                kill[other] += 1
                if width > 0:
                    depth += 1
                    ptr[depth] = 0
                    split[depth] = -width
                    continue
                if count + 2 == budget:
                    row = predict(
                        active, count, taken, joint, shells[6], discount, filters, rows, work, config, budget - count
                    )
                else:
                    row = masked_row(active, count, taken, costs, root, discount, 1, 37, joint, shells, True, branch)
                buf[offset] = 16
                offset = write(buf, offset + 1, row)
                depth += 1
                ptr[depth] = 0
                split[depth] = row
                pending[depth] = taken[row]
                ptr[depth] = taken[row]
                if fast and budget > 3:
                    packed[depth] = min(budget, scratch_pack(active, count, row, joint, taken, stored, depth))
                continue
        count = toggle(qubit, cols, active, location, count)
        syndrome ^= hashes[qubit]
    meta[0] = depth
    meta[1] = count
    meta[2] = syndrome
    return offset, 0
