"""Proof kernel whose packings combine odd checks with odd extra checks, and the sampling of its nodes.

expand walks the tree of one level and can be resumed in chunks; extend and trio add odd extra checks to packings,
and masked_row chooses the odd check to branch on. record keeps a reservoir sample of the nodes at which a packing
falls one check short, with their odd checks and the free qubits of the packed checks; learn and dictionary use these
samples to choose extra checks.
"""

import numpy as np
from numba.extending import register_jitable
from numba import njit
from .witness_algebra import ctz, popcount
from .trees import flip_mask, toggle, in_span, terminal, quick, write, scratch_pack, greedy, prune
from .perimeter import narrow_pack


@njit(inline="always", cache=True)
def masked_row(active, count, avail, costs, root, discount, guard, style, joint, shells, protect, scratch):
    offers, sources, overlap, remote, slack, samples, pairs = shells
    available = 0
    if protect:
        for idx in range(count):
            row = active[idx]
            for pos in range(1, offers[row, 0] + 1):
                extra = offers[row, pos]
                for prev in range(count):
                    other = active[prev]
                    if overlap[extra, other] & avail[other]:
                        break
                else:
                    if available < scratch.shape[1]:
                        scratch[-1, available] = extra
                        available += 1
    winner = -1
    best = 2147483647
    for idx in range(count):
        row = active[idx]
        cost = 2 * costs[root, row]
        if guard:
            cost = popcount(np.uint64(avail[row] & ~discount[row])) * 16
        if style:
            free = avail[row] & ~discount[row]
            direct = np.uint64(0)
            near = np.uint64(0)
            for pos in range(count):
                other = active[pos]
                direct |= np.uint64(joint[row, other])
                near |= np.uint64(pairs[row, other])
            if style == 99:
                light = np.uint64(pairs[-1, row])
                cost = 16 * popcount(free & light) + 4 * popcount(free & ~light)
                cost += 6 * popcount(near & free & light) + 2 * popcount(near & free & ~light)
            else:
                cost += (style // 10 - 5) * 8 * popcount(direct & free)
                cost += (style % 10 - 5) * 4 * popcount(near & free)
        if available:
            free = avail[row] & ~discount[row]
            for prev in range(available):
                extra = scratch[-1, prev]
                if sources[extra, 1] != row:
                    cost -= np.int64(popcount(free & ~overlap[extra, len(offers) + row]))
        if cost < best:
            winner = row
            best = cost
    return winner


@register_jitable(cache=True, no_cfunc_wrapper=True)
def record(active, count, stored, depth, packed, avail, samples):
    control, centers, claims, masks = samples
    if max(count, packed) >= centers.shape[1]:
        return
    control[0] += 1
    slot = control[0] - 1
    if slot >= len(centers):
        control[1] = (control[1] * 1664525 + 1013904223) & 0xFFFFFFFF
        slot = (control[1] * control[0]) >> 32
        if slot >= len(centers):
            return
    centers[slot, 0] = count
    claims[slot, 0] = packed
    for pos in range(count):
        centers[slot, pos + 1] = active[pos]
    for pos in range(packed):
        row = stored[depth, pos]
        claims[slot, pos + 1] = row
        masks[slot, pos + 1] = avail[row]


@register_jitable(cache=True, no_cfunc_wrapper=True)
def extend(active, count, budget, location, stored, depth, joint, avail, shells, rows, single, discount):
    offers, sources, overlap, remote, slack, samples, pairs = shells
    if count + slack < budget or not len(offers):
        return -1
    packed = 0
    for idx in range(count):
        row = active[idx]
        for pos in range(packed):
            if joint[row, stored[depth, pos]] & avail[row]:
                break
        else:
            stored[depth, packed] = row
            packed += 1
            if packed > budget:
                return 0
    if packed + slack < budget:
        return -1
    if packed == budget and len(samples[1]):
        record(active, count, stored, depth, packed, avail, samples)
    local = packed
    candidate = -1
    for idx in range(count):
        row = active[idx]
        for pos in range(1, offers[row, 0] + 1):
            extra = offers[row, pos]
            blocked = False
            conflict = -1
            for prev in range(local):
                other = stored[depth, prev]
                mask = np.uint64(overlap[extra, other] & avail[other])
                if mask:
                    if (
                        not single
                        or local != count
                        or local != budget
                        or conflict >= 0
                        or popcount(mask) > 1
                        or (single == 2 and not mask & discount[other])
                    ):
                        blocked = True
                        break
                    conflict = rows[other, ctz(mask) + 1]
            if blocked:
                continue
            odd = 0
            for part in range(1, sources[extra, 0] + 1):
                odd ^= int(location[sources[extra, part]] >= 0)
            if not odd:
                continue
            if conflict >= 0:
                stored[depth, packed] = extra + len(offers)
                candidate = conflict + 1
                continue
            for prev in range(local, packed):
                if remote[extra, stored[depth, prev] - len(offers)]:
                    blocked = True
                    break
            if not blocked:
                stored[depth, packed] = extra + len(offers)
                packed += 1
                if packed > budget:
                    return 0
    return candidate


@register_jitable(cache=True, no_cfunc_wrapper=True)
def trio(active, count, rows, location, joint, avail, shells, stored, branch, depth):
    offers, sources, overlap, remote, slack, samples, pairs = shells
    shared = -1
    for idx in range(count):
        row = active[idx]
        union = np.uint64(0)
        for prev in range(idx):
            union |= np.uint64(joint[row, active[prev]])
        mask = union & avail[row]
        if mask:
            if shared >= 0 or popcount(mask) > 1:
                return -1
            shared = rows[row, ctz(mask) + 1]
    size = 0
    for idx in range(count):
        row = active[idx]
        for offer in range(1, offers[row, 0] + 1):
            extra = offers[row, offer]
            conflict = shared
            for prev in range(count):
                other = active[prev]
                mask = np.uint64(overlap[extra, other] & avail[other])
                if mask:
                    if conflict >= 0 or popcount(mask) > 1:
                        conflict = -2
                        break
                    conflict = rows[other, ctz(mask) + 1]
            if conflict == -2:
                continue
            odd = 0
            for part in range(1, sources[extra, 0] + 1):
                odd ^= int(location[sources[extra, part]] >= 0)
            if not odd:
                continue
            for left in range(size):
                first = branch[-1, left]
                if remote[extra, first]:
                    continue
                hit = branch[-1, 16 + left]
                if conflict >= 0 and hit >= 0 and hit != conflict:
                    continue
                hit = max(hit, conflict)
                for right in range(left):
                    second = branch[-1, right]
                    last = branch[-1, 16 + right]
                    if hit >= 0 and last >= 0 and hit != last:
                        continue
                    if remote[extra, second] or remote[first, second]:
                        continue
                    stored[depth, count] = first + len(offers)
                    stored[depth, count + 1] = second + len(offers)
                    stored[depth, count + 2] = extra + len(offers)
                    for prev in range(count):
                        stored[depth, prev] = active[prev]
                    branch[depth, 0] = max(hit, last)
                    return int(max(hit, last) >= 0)
            if size < 16:
                branch[-1, size] = extra
                branch[-1, 16 + size] = conflict
                size += 1
    return -1


@njit(cache=True, no_cfunc_wrapper=True)
def expand(target, buf, data, cols, stabs, stabcols, span, tables, shells, state, quota, mode):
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
    ) = state
    joint, edge, suffix = tables
    style = mode // 10000000000
    triple = style >= 10000
    multi = style // 1000 % 10
    single = (style // 100) % 10
    style %= 100
    method = (mode // 1000000000) % 10
    mode %= 1000000000
    masked = True
    if mode >= 1000000:
        mode -= 1000000
    guard = mode // 100000
    if guard > 0:
        mode %= 100000
    limit = mode // 1000
    mode = -(mode % 1000) if mode >= 1000 else mode
    exact = mode <= -200
    if exact:
        mode += 200
    fast = masked and len(bridge) > 0 and mode <= -100
    if mode <= -100:
        mode += 100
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
            if masked:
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
                        blocked[branch[depth, pos]] = 0
                        if masked:
                            flip_mask(branch[depth, pos], cols, edge, taken)
            elif masked:
                if pending[depth]:
                    qubit = rows[row, ctz(pending[depth]) + 1]
                    pending[depth] &= pending[depth] - np.uint64(1)
                else:
                    restore = np.uint64(ptr[depth])
                    while restore:
                        col = rows[row, ctz(restore) + 1]
                        flip_mask(col, cols, edge, taken)
                        restore &= restore - np.uint64(1)
            else:
                while ptr[depth] < rows[row, 0]:
                    ptr[depth] += 1
                    col = rows[row, ptr[depth]]
                    if not blocked[col] and orbit[col] >= root:
                        qubit = col
                        break
                if qubit == -1:
                    for pos in range(1, rows[row, 0] + 1):
                        col = rows[row, pos]
                        if blocked[col] == depth + 1:
                            blocked[col] = 0
                            if masked:
                                flip_mask(col, cols, edge, taken)
            if qubit == -1:
                depth -= 1
                previous = path[depth]
                if not depth:
                    blocked[previous] = 0
                    if masked:
                        flip_mask(previous, cols, edge, taken)
                count = toggle(previous, cols, active, location, count)
                syndrome ^= hashes[previous]
                for idx in range(1, stabcols[previous, 0] + 1):
                    stab = stabcols[previous, idx]
                    if guard and hits[stab] + 2 >= stabs[stab, 0]:
                        for pos in range(1, stabs[stab, 0] + 1):
                            other = stabs[stab, pos]
                            if other != leaders[stab] or hits[stab] + 1 >= stabs[stab, 0]:
                                kill[other] -= 1
                                if masked and not kill[other]:
                                    flip_mask(other, cols, edge, discount)
                    hits[stab] -= 2 - (leaders[stab] == previous)
                continue
        quota -= 1
        weight = depth + 1
        if weight > target:
            continue
        budget = target - weight
        if masked and depth:
            flip_mask(qubit, cols, edge, taken)
        if depth:
            if not masked:
                blocked[qubit] = weight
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
        if masked and not depth:
            flip_mask(qubit, cols, edge, taken)
        if not masked:
            blocked[qubit] = weight
        count = toggle(qubit, cols, active, location, count)
        syndrome ^= hashes[qubit]
        votes = shells[5][0]
        if len(votes) > 2:
            for idx in range(1, 4):
                stab = stabcols[qubit, idx]
                if 3 <= hits[stab] <= 4:
                    importance = 1 << min(30, max(0, 4 + budget - count))
                    votes[2 + 7 * stab] += importance
                    for pos in range(1, 7):
                        col = stabs[stab, pos]
                        for step in range(weight):
                            if path[step] == col:
                                votes[2 + 7 * stab + pos] += importance
                                break
        close = -1
        for idx in range(1, stabcols[qubit, 0] + 1):
            stab = stabcols[qubit, idx]
            if hits[stab] + 2 - (leaders[stab] == qubit) >= stabs[stab, 0]:
                close = stab
                break
        if count == 0:
            if not in_span(path, weight, *span):
                buf[offset] = 3
                return offset + 1, -weight
        elif budget > 0:
            width = -1
            if masked and close < 0 and limit > 0 and count > budget and count < 64:
                if method:
                    width = greedy(active, count, budget, stored, weight, branch, limit, rows, joint, taken, method)
                if not method or width == -2:
                    width = prune(active, count, budget, stored, weight, branch, graph, limit, rows, joint, taken)
            if close < 0 and triple and count + 2 == budget:
                width = trio(active, count, rows, location, joint, taken, shells, stored, branch, weight)
            elif close < 0 and width != 0:
                status = extend(
                    active, count, budget, location, stored, -1, joint, taken, shells, rows, single, discount
                )
                if status >= 0:
                    width = int(status > 0)
                    if status:
                        branch[weight, 0] = status - 1
                    for pos in range(budget + 1):
                        stored[weight, pos] = stored[-1, pos]
                elif multi and count == budget:
                    width = narrow_pack(
                        active, count, rows, location, taken, joint, stored, branch, weight, shells[:3], multi
                    )
            if close >= 0:
                buf[offset] = 36
                buf[offset + 1] = 1
                offset = write(buf, offset + 2, close)
            elif width == 0:
                buf[offset] = 32
                offset = write(buf, offset + 1, budget + 1)
                for pos in range(budget + 1):
                    offset = write(buf, offset, stored[weight, pos])
            else:
                for idx in range(1, stabcols[qubit, 0] + 1):
                    stab = stabcols[qubit, idx]
                    hits[stab] += 2 - (leaders[stab] == qubit)
                    if guard and hits[stab] + 2 >= stabs[stab, 0]:
                        for pos in range(1, stabs[stab, 0] + 1):
                            other = stabs[stab, pos]
                            if other != leaders[stab] or hits[stab] + 1 >= stabs[stab, 0]:
                                if masked and not kill[other]:
                                    flip_mask(other, cols, edge, discount)
                                kill[other] += 1
                if width > 0:
                    depth += 1
                    ptr[depth] = 0
                    split[depth] = -width
                    continue
                if masked:
                    row = masked_row(
                        active, count, taken, costs, root, discount, guard, style, joint, shells, triple, branch
                    )
                else:
                    row = active[0]
                    for pos in range(1, count):
                        if costs[root, active[pos]] < costs[root, row]:
                            row = active[pos]
                buf[offset] = 16
                offset = write(buf, offset + 1, row)
                depth += 1
                ptr[depth] = 0
                split[depth] = row
                if masked:
                    pending[depth] = taken[row]
                    ptr[depth] = taken[row]
                if fast and budget > 3:
                    packed[depth] = min(budget, scratch_pack(active, count, row, joint, taken, stored, depth))
                continue
        if not depth:
            blocked[qubit] = 0
            if masked:
                flip_mask(qubit, cols, edge, taken)
        count = toggle(qubit, cols, active, location, count)
        syndrome ^= hashes[qubit]
    meta[0] = depth
    meta[1] = count
    meta[2] = syndrome
    return offset, 0
