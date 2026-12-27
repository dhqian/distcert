"""Proof kernel whose packings combine odd checks with odd extra checks.

expand walks the tree of one level and can be resumed in chunks. Nodes are closed by short-tail completion
(CLOSE_TAIL), by a lightening stabilizer (CLOSE_STAB) or by a packing (CLOSE_PACK) that may contain odd extra checks:
extend adds extra checks that avoid the packed checks, possibly after branching on one shared qubit, and trio packs
the odd checks with three extra checks. Otherwise a node branches on qubits (SPLIT_QUBIT) or on an odd check chosen
by branch_cost or extra_check_index (SPLIT_CHECK).
"""

import numpy as np
from . import branch_cost
from . import extra_check_index
from numba.extending import register_jitable
from numba import njit
from .witness_algebra import ctz, popcount
from .trees import flip_mask, toggle, in_span, terminal, quick, write, scratch_pack, greedy, prune
from .perimeter import narrow_pack
from .sampled_kernel import masked_row, record


@register_jitable(cache=True, no_cfunc_wrapper=True)
def before(active, count, taken, joint, rows, cols, policy):
    for idx in range(count):
        row = active[idx]
        free = taken[row]
        for pos in range(idx):
            hit = np.uint64(joint[row, active[pos]] & free)
            if hit:
                col = rows[row, ctz(hit) + 1]
                if policy & (1 if cols[col, 0] == 3 else 2):
                    return col
    return -1


@register_jitable(cache=True, no_cfunc_wrapper=True)
def extend(active, count, budget, location, stored, depth, joint, avail, shells, rows, single, discount, root):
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
                if remote[extra, stored[depth, prev] - len(offers)] > root:
                    blocked = True
                    break
            if not blocked:
                stored[depth, packed] = extra + len(offers)
                packed += 1
                if packed > budget:
                    return 0
    return candidate


@register_jitable(cache=True, no_cfunc_wrapper=True)
def trio(active, count, rows, location, joint, avail, shells, stored, branch, depth, root):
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
                if remote[extra, first] > root:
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
                    if remote[extra, second] > root or remote[first, second] > root:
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
def expand(target, buf, data, cols, stabs, stabcols, span, tables, shells, config, state, quota, mode):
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
    action = config[-1][7]
    labels, links, coverage = config[2]
    small = action & 16
    policy = (action >> 5) & 3
    slack = 2 * ((action >> 7) & 15)
    fast = False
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
            if row == -100:
                if not ptr[depth]:
                    qubit = branch[depth, packed[depth] - 1]
                    ptr[depth] = 1
                else:
                    weight = depth
                    budget = target - depth
                    early = before(active, count, taken, joint, rows, cols, policy) if packed[depth] < 16 else -1
                    if early >= 0:
                        branch[depth, packed[depth]] = early
                        packed[depth] += 1
                        buf[offset] = 18
                        offset = write(buf, offset + 1, early)
                        ptr[depth] = 0
                    else:
                        if small:
                            odd, once, twice = extra_check_index.scan(active, count, taken, root, coverage)
                            row = extra_check_index.pick(
                                active,
                                count,
                                taken,
                                joint,
                                shells[-1],
                                config[1],
                                config[-1],
                                root,
                                odd,
                                once,
                                twice,
                                coverage,
                            )
                        else:
                            row = branch_cost.pick(
                                active,
                                count,
                                taken,
                                discount,
                                joint,
                                shells,
                                (config[0], config[1], config[-1]),
                                branch,
                            )
                        buf[offset] = 16
                        offset = write(buf, offset + 1, row)
                        split[depth] = row
                        pending[depth] = taken[row]
                        ptr[depth] = taken[row]
                    continue
            elif row < 0:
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
                for extra_idx in range(packed[depth]):
                    flip_mask(branch[depth, extra_idx], cols, edge, taken)
                packed[depth] = 0
                depth -= 1
                previous = path[depth]
                if not depth:
                    blocked[previous] = 0
                    if masked:
                        flip_mask(previous, cols, edge, taken)
                count = toggle(previous, cols, active, location, count)
                syndrome ^= hashes[previous]
                for idx in range(1, stabcols[previous, 0] + 1 if not small or cols[roots[root], 0] > 3 else 1):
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
        close = -1
        for idx in range(1, stabcols[qubit, 0] + 1 if not small or cols[roots[root], 0] > 3 else 1):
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
            odd = np.uint64(0)
            once = np.uint64(0)
            twice = np.uint64(0)
            if small and count <= budget:
                odd, once, twice = extra_check_index.scan(active, count, taken, root, coverage)
            if masked and close < 0 and limit > 0 and count > budget and count < 64:
                if action & 1:
                    width = greedy(active, count, budget, stored, weight, branch, limit, rows, joint, taken, 2)
                else:
                    width = prune(active, count, budget, stored, weight, branch, graph, limit, rows, joint, taken)
            if close < 0 and triple and (count + 2 == budget or (small and count == budget)):
                found = odd & ~once
                if count < budget:
                    found = extra_check_index.triple(found, links, root)
                if found:
                    for pos in range(count):
                        row = active[pos]
                        conflict = np.uint64(0)
                        for prev in range(pos):
                            conflict |= np.uint64(joint[row, active[prev]])
                        if taken[row] & conflict:
                            break
                        stored[weight, pos] = row
                    else:
                        for pos in range(count, budget + 1):
                            stored[weight, pos] = labels[root, ctz(found)]
                            found &= found - np.uint64(1)
                        width = 0
                if width and count < budget and (not small or action & 4096):
                    width = trio(active, count, rows, location, joint, taken, shells, stored, branch, weight, root)
            if close < 0 and count == budget and action & 2 and width:
                width = narrow_pack(
                    active, count, rows, location, taken, joint, stored, branch, weight, shells[:3], multi
                )
            elif close < 0 and width != 0 and (count == budget or (count > budget and not action & 4)):
                status = extend(
                    active, count, budget, location, stored, -1, joint, taken, shells, rows, single, discount, root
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
                for idx in range(1, stabcols[qubit, 0] + 1 if not small or cols[roots[root], 0] > 3 else 1):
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
                if policy and count + 2 <= budget <= count + slack:
                    early = before(active, count, taken, joint, rows, cols, policy)
                    if early >= 0:
                        depth += 1
                        branch[depth, 0] = early
                        packed[depth] = 1
                        split[depth] = -100
                        buf[offset] = 18
                        offset = write(buf, offset + 1, early)
                        ptr[depth] = 0
                        continue
                if count + 2 == budget or (action & 8 and count + 2 < budget):
                    if small:
                        row = extra_check_index.pick(
                            active,
                            count,
                            taken,
                            joint,
                            shells[-1],
                            config[1],
                            config[-1],
                            root,
                            odd,
                            once,
                            twice,
                            coverage,
                        )
                    else:
                        row = branch_cost.pick(
                            active, count, taken, discount, joint, shells, (config[0], config[1], config[-1]), branch
                        )
                elif masked:
                    row = masked_row(
                        active, count, taken, costs, root, discount, guard, style, joint, shells, False, branch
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
