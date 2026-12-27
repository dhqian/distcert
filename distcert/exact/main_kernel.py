"""Main proof kernel of the general search, its variants and their configuration.

rapid walks the tree of one level from the symmetry orbits and can be resumed in chunks. Nodes are closed by short-tail
completion (CLOSE_TAIL, tested with a hash filter of syndromes), a lightening stabilizer (CLOSE_STAB) or a packing of
odd checks (CLOSE_PACK), possibly after branching on the qubits where the packed checks overlap (SPLIT_QUBIT); otherwise
they branch on an odd check (SPLIT_CHECK). compact, radial, swap_tree, mend_tree and short_tree run it with options:
bit-mask packings for small codes, the shell variant, extra checks traded into packings (exchange), repairs learned by
train_repairs (unequal_rows.cancel), and qubits of degree at most four. configure selects the kernel and its tables for
a proof, and narrow converts the tables to 16-bit integers.
"""

import numpy as np
from numba.extending import register_jitable
from numba import njit
from .witness_algebra import bit, ctz, popcount
from .trees import write, flip_mask, rank_row, greedy, span_work, masked_row, prices, reach, stack
from .perimeter import narrow_pack
from .mask_choices import buckets
from .main_kernel_packing import trade, price, all_rows, prune as prune_repairs
from .unequal_rows import cancel


@njit(cache=True, no_cfunc_wrapper=True, _nrt=False, forceinline=True)
def emit_pack(buf, offset, stored, depth, budget):
    buf[offset] = 32
    offset = write(buf, offset + 1, budget + 1)
    for pos in range(budget + 1):
        value = stored[depth, pos]
        buf[offset] = value | (128 * (value >= 128))
        buf[offset + 1] = value >> 7
        offset += 1 + int(value >= 128)
    return offset


def memory(size, checks, stabilizers, target):
    return (
        *stack(size, checks, stabilizers, target),
        np.empty((target + 2, checks), np.int32),
        np.zeros(target + 2, np.int32),
        np.zeros(target + 2, np.int32),
    )


def narrow(problem):
    data, cols, stabs, stabcols, span, tables = problem
    if max(len(cols), len(stabs), len(data[0])) >= 32768 or data[0].shape[1] > 17:
        return None
    data = (*[part.astype(np.uint16) for part in data[:4]], *data[4:])
    tables = (tables[0].astype(np.uint16), *tables[1:])
    return data, cols.astype(np.uint16), stabs.astype(np.uint16), stabcols.astype(np.uint16), span, tables


def narrow_memory(size, checks, stabilizers, target, ordinary):
    state = list(stack(size, checks, stabilizers, target))
    state[10] = np.empty(state[10].shape, np.uint16)
    state[12] = np.empty(state[12].shape, np.uint16)
    if ordinary:
        state[4] = np.empty(checks, np.uint16)
        return tuple(state)
    return (
        *state,
        np.empty((target + 2, checks), np.uint16),
        np.zeros(target + 2, np.int32),
        np.zeros(target + 2, np.int32),
    )


@njit(cache=True, no_cfunc_wrapper=True)
def incidence(rows, cols):
    touch = np.zeros((len(cols), len(rows)), np.uint16)
    for col in range(len(cols)):
        for pos in range(1, cols[col, 0] + 1):
            touch[col, cols[col, pos]] = 1 << (pos - 1)
    return touch


def configure(proof, level, direct, near):
    data, cols, stabs, stabcols, span, tables = proof.problem
    rows = data[0]
    small = proof.run.expanded and len(cols) <= 256
    shell = level == -2
    look = (
        tables[3]
        if level < 0 or small
        else (np.zeros((len(rows), len(rows)), np.int16) if near == 50 else reach(rows, cols))
    )
    cost = data[6] if level < 0 else prices(rows, cols, level)
    touch = np.empty((0, 0), np.uint16) if shell else incidence(rows, cols)
    proof.problem = (
        data,
        cols,
        stabs,
        stabcols,
        span,
        (tables[0], tables[1], tables[2], look, cost, touch, tables[4], tables[5], tables[6]),
    )
    proof.mode = -direct if level < 0 else direct * 100 + near
    proof.kernel = radial if shell else compact if small else rapid
    proof.allocate = memory


@njit(inline="always", cache=True)
def tail(row, qubit, rows, hashes, filt, syndrome, budget):
    if not syndrome or filt[syndrome]:
        return False
    if budget == 2:
        for pos in range(1, rows[row, 0] + 1):
            col = rows[row, pos]
            if col != qubit and filt[syndrome ^ hashes[col]]:
                return False
    return True


@register_jitable(cache=True, no_cfunc_wrapper=True)
def triple_pack(active, count, budget, stored, depth, branch, matrix, free):
    used = 0
    todo = np.uint64(0)
    left = center = right = np.uint64(0)
    free0, free1, free2 = free[0, 0], free[0, 1], free[0, 2]
    for idx in range(count):
        row = active[idx]
        first, second, third = matrix[row, 0], matrix[row, 1], matrix[row, 2]
        if (first & left) | (second & center) | (third & right):
            todo |= bit(idx)
            continue
        stored[depth, used] = row
        used += 1
        if used > budget:
            return 0
        left |= first & free0
        center |= second & free1
        right |= third & free2
    size = 0
    while used <= budget:
        best = 8 - size
        pick = -1
        field = todo
        while field:
            idx = np.int64(ctz(field))
            row = active[idx]
            cost = (
                popcount(matrix[row, 0] & left) + popcount(matrix[row, 1] & center) + popcount(matrix[row, 2] & right)
            )
            if cost < best:
                best = cost
                pick = idx
                if cost == 0 or cost == 1 and not size:
                    break
            field &= field - np.uint64(1)
        if pick < 0:
            return -1
        todo ^= bit(pick)
        row = active[pick]
        stored[depth, used] = row
        used += 1
        first, second, third = matrix[row, 0], matrix[row, 1], matrix[row, 2]
        overlap0, overlap1, overlap2 = first & left, second & center, third & right
        free0 ^= overlap0
        free1 ^= overlap1
        free2 ^= overlap2
        left = (left | first) & free0
        center = (center | second) & free1
        right = (right | third) & free2
        for block in range(3):
            overlap = (overlap0, overlap1, overlap2)[block]
            while overlap:
                branch[depth, size] = block * 64 + ctz(overlap)
                size += 1
                overlap &= overlap - np.uint64(1)
    return size


@register_jitable(cache=True, no_cfunc_wrapper=True)
def small_pack(active, count, budget, stored, depth, branch, matrix, free):
    used = 0
    todo = np.uint64(0)
    for block in range(4):
        free[1, block] = np.uint64(0)
        free[2, block] = free[0, block]
    for idx in range(count):
        row = active[idx]
        shared = np.uint64(0)
        for block in range(4):
            shared |= matrix[row, block] & free[1, block]
        if shared:
            todo |= bit(idx)
            continue
        stored[depth, used] = row
        used += 1
        if used > budget:
            return 0
        for block in range(4):
            free[1, block] |= matrix[row, block] & free[2, block]
    size = 0
    while used <= budget:
        best = 13 - size
        pick = -1
        field = todo
        while field:
            idx = np.int64(ctz(field))
            row = active[idx]
            cost = 0
            for block in range(4):
                cost += popcount(matrix[row, block] & free[1, block])
            if cost < best:
                best = cost
                pick = idx
                if cost == 0 or cost == 1 and not size:
                    break
            field &= field - np.uint64(1)
        if pick < 0:
            return -1
        todo ^= bit(pick)
        row = active[pick]
        stored[depth, used] = row
        used += 1
        for block in range(4):
            cover = free[1, block]
            overlap = matrix[row, block] & cover
            free[2, block] ^= overlap
            while overlap:
                branch[depth, size] = block * 64 + ctz(overlap)
                size += 1
                overlap &= overlap - np.uint64(1)
            free[1, block] = (cover | matrix[row, block]) & free[2, block]
    return size


@njit(cache=True, no_cfunc_wrapper=True)
def compact(target, buf, data, cols, stabs, stabcols, span, tables, state, quota, mode):
    return rapid(target, buf, data, cols, stabs, stabcols, span, tables, state, quota, mode, True)


@njit(cache=True, no_cfunc_wrapper=True)
def radial(target, buf, data, cols, stabs, stabcols, span, tables, state, quota, mode):
    return rapid(target, buf, data, cols, stabs, stabcols, span, tables, state, quota, mode, False, True)


@njit(cache=True, no_cfunc_wrapper=True)
def swap_tree(target, buf, data, cols, stabs, stabcols, span, tables, state, quota, mode):
    layout, exchange = tables
    return rapid(target, buf, data, cols, stabs, stabcols, span, layout, state, quota, mode, False, False, exchange)


@njit(cache=True, no_cfunc_wrapper=True)
def mend_tree(target, buf, data, cols, stabs, stabcols, span, tables, state, quota, mode):
    layout, repairs = tables
    return rapid(
        target, buf, data, cols, stabs, stabcols, span, layout, state, quota, mode, False, False, None, repairs
    )


def sampler(problem):
    events = np.zeros((len(problem[1]), 64, 64), np.int32)
    work = np.empty((5, 128), np.int32)
    sample = events, np.empty((0, 64, 17), np.int32), np.empty((0, 0), np.uint8), work
    joint, edge, suffix, pairs, prices, touch, refs, tools, shells = problem[-1]
    tables = (
        joint.astype(np.uint8),
        edge,
        suffix,
        pairs.astype(np.uint8),
        prices,
        touch.astype(np.uint8),
        refs,
        tools,
        shells,
    )
    return (*problem[:-1], (tables, sample))


def train_repairs(problem, buf, mode, target):
    data, cols, stabs, stabcols, span, tables = problem
    rows = data[0]
    state = narrow_memory(len(cols), len(rows), len(stabs), target, False)
    sampling = sampler(problem)
    for _ in range(12):
        length, status = mend_tree(target, buf, *sampling, state, 90000, mode)
        if status:
            break
    return (*assemble(sampling), state[6][:-status] if status < 0 else None)


def assemble(sampling):
    data, cols, stabs, stabcols, span, (tables, sample) = sampling
    events, _, _, work = sample
    rows = data[0]
    links, priority, extra = cancel.assemble(rows, cols, tables[1], events)
    repairs = np.empty((0, 64, 64), np.int32), links, priority, work
    header = np.empty((len(extra), 3), np.int32)
    header[:, 0] = 2
    header[:, 1:] = extra
    return (*sampling[:-1], (tables, repairs)), header


@njit(cache=True, inline="always")
def short_price(active, count, avail, links, costs):
    best = 2147483647
    winner = -1
    for idx in range(count):
        row = active[idx]
        mask = np.uint32(0)
        free = avail[row]
        for pos in range(count):
            mask |= links[row, active[pos]]
        score = costs[row, free] - 20 * popcount(np.uint64(mask & free)) + 10 * popcount(np.uint64((mask >> 8) & free))
        if score < best:
            best = score
            winner = row
    return winner


@njit(cache=True, inline="always")
def update_mask(col, cols, edge, taken, short):
    if short:
        taken[cols[col, 1]] ^= edge[col, 1]
        taken[cols[col, 2]] ^= edge[col, 2]
        taken[cols[col, 3]] ^= edge[col, 3]
        if cols[col, 0] == 4:
            taken[cols[col, 4]] ^= edge[col, 4]
    else:
        flip_mask(col, cols, edge, taken)


@njit(cache=True, _nrt=False, no_cfunc_wrapper=True)
def rapid(
    target,
    buf,
    data,
    cols,
    stabs,
    stabcols,
    span,
    tables,
    state,
    quota,
    mode,
    small=False,
    shell=False,
    exchange=None,
    repairs=None,
    short=False,
):
    rows, leaders, roots, orbit, hashes, filt, costs, bridge, eligible = data
    (
        meta,
        blocked,
        kill,
        hits,
        old,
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
        history,
        counts,
        syndromes,
    ) = state
    joint, edge, suffix, pairs, prices, touch, refs, tools, shells = tables
    matrix, free, temp = tools
    depth = meta[0]
    offset = 0
    while offset < len(buf) - 64 - 12 * target and quota > 0:
        if not depth:
            root = ptr[0]
            if root == len(roots):
                buf[offset] = 2
                return offset + 1, 1
            qubit = roots[root]
            ptr[0] += 1
            for idx in range(len(rows)):
                taken[idx] = suffix[root, idx]
            if small:
                free[0, :] = np.uint64(0)
                for col in range(len(cols)):
                    if orbit[col] >= root:
                        free[0, col >> 6] |= bit(col)
        else:
            row = split[depth]
            if row < 0 and ptr[depth] < -row:
                qubit = branch[depth, ptr[depth]]
                ptr[depth] += 1
                buf[offset] = 18
                offset = write(buf, offset + 1, qubit)
            elif row >= 0 and pending[depth]:
                qubit = rows[row, ctz(pending[depth]) + 1]
                pending[depth] &= pending[depth] - np.uint64(1)
            else:
                if row < 0:
                    offset = emit_pack(buf, offset, stored, depth, target - depth)
                    for pos in range(-row):
                        col = branch[depth, pos]
                        update_mask(col, cols, edge, taken, short)
                        if small:
                            free[0, col >> 6] ^= bit(col)
                else:
                    mask = np.uint64(ptr[depth])
                    while mask:
                        col = rows[row, ctz(mask) + 1]
                        update_mask(col, cols, edge, taken, short)
                        if small:
                            free[0, col >> 6] ^= bit(col)
                        mask &= mask - np.uint64(1)
                depth -= 1
                previous = path[depth]
                for pos in range(1, stabcols[previous, 0] + 1):
                    stab = stabcols[previous, pos]
                    hits[stab] -= 2 - (leaders[stab] == previous)
                continue
        quota -= 1
        weight = depth + 1
        budget = target - weight
        if budget < 0:
            continue
        update_mask(qubit, cols, edge, taken, short)
        if small:
            free[0, qubit >> 6] ^= bit(qubit)
        syndrome = syndromes[depth] ^ hashes[qubit]
        if not budget and syndrome:
            continue
        fresh = bit(cols[qubit, 0]) - np.uint64(1)
        active = history[weight]
        count = 0
        if shell:
            for pos in range(1, cols[qubit, 0] + 1):
                location[cols[qubit, pos]] = pos - 1
            for pos in range(counts[depth]):
                row = history[depth, pos]
                incoming = location[row]
                fresh ^= bit(incoming) if incoming >= 0 else np.uint64(0)
                active[count] = row
                count += incoming < 0
            for pos in range(1, cols[qubit, 0] + 1):
                location[cols[qubit, pos]] = -1
        else:
            for pos in range(counts[depth]):
                row = history[depth, pos]
                incoming = touch[qubit, row]
                fresh ^= np.uint64(incoming)
                active[count] = row
                count += incoming == 0
        while fresh:
            active[count] = cols[qubit, ctz(fresh) + 1]
            count += 1
            fresh &= fresh - np.uint64(1)
        path[depth] = qubit
        if count == 0:
            if not span_work(path, weight, span[0], span[1], span[2], graph):
                buf[offset] = 3
                return offset + 1, -weight
            continue
        if not budget:
            continue
        if budget <= 2 and tail(active[count - 1], qubit, rows, hashes, filt, syndrome, budget):
            buf[offset] = 38
            offset = write(buf, offset + 1, active[count - 1])
            continue
        close = -1
        for pos in range(1, stabcols[qubit, 0] + 1):
            stab = stabcols[qubit, pos]
            if hits[stab] + 2 - (leaders[stab] == qubit) >= stabs[stab, 0]:
                close = stab
                break
        if close >= 0:
            buf[offset] = 36
            if len(refs):
                buf[offset + 1] = refs[close, 0]
                offset += 2
                for idx in range(1, refs[close, 0] + 1):
                    offset = write(buf, offset, refs[close, idx])
            else:
                buf[offset + 1] = 1
                offset = write(buf, offset + 2, close)
            continue
        width = -1
        if budget < count < 64:
            if repairs is not None and len(repairs[2]):
                width = prune_repairs(
                    active, count, budget, stored, weight, branch, graph, rows, taken, repairs[2], repairs[3], joint
                )
                if width > 0:
                    width = cancel.repair(
                        repairs[1],
                        history,
                        weight,
                        count,
                        stored,
                        budget + 1,
                        branch,
                        width,
                        joint,
                        taken,
                        touch,
                        repairs[3],
                    )
            elif small and mode >= 10000:
                width = buckets(active, count, budget, stored, weight, branch, taken, tools, graph, pack)
            elif small and len(cols) <= 3 * 64:
                width = triple_pack(active, count, budget, stored, weight, branch, matrix, free)
            elif small:
                width = small_pack(active, count, budget, stored, weight, branch, matrix, free)
            else:
                if (short or exchange is not None or mode == 4254) and count == budget + 1:
                    width = all_rows(active, count, taken, stored, weight, branch, rows, joint)
                else:
                    width = greedy(active, count, budget, stored, weight, branch, 12, rows, joint, taken, 2)
                if repairs is not None and width > 0:
                    cancel.sample(
                        repairs[0],
                        history,
                        weight,
                        count,
                        stored,
                        budget + 1,
                        branch,
                        width,
                        cols,
                        joint,
                        taken,
                        touch,
                        edge,
                        kill,
                    )
                if exchange is not None and width == 1:
                    if trade(
                        active,
                        count,
                        taken,
                        stored,
                        weight,
                        budget + 1,
                        branch[weight, 0],
                        touch,
                        exchange[0],
                        exchange[1],
                    ):
                        width = 0
        elif (shell or mode >= 10000) and count == budget and count < len(rows) and len(shells[0]):
            for idx in range(count):
                location[active[idx]] = idx
            width = narrow_pack(
                active,
                count,
                rows,
                location,
                taken,
                joint,
                stored,
                branch,
                weight,
                shells,
                4 if shell else mode // 10000,
            )
            for idx in range(count):
                location[active[idx]] = -1
        if not width:
            offset = emit_pack(buf, offset, stored, weight, budget)
            continue
        for pos in range(1, stabcols[qubit, 0] + 1):
            stab = stabcols[qubit, pos]
            hits[stab] += 2 - (leaders[stab] == qubit)
        depth = weight
        syndromes[depth] = syndrome
        counts[depth] = count
        if width > 0:
            split[depth] = -width
            ptr[depth] = 0
        else:
            if small:
                best = 100000
                row = active[0]
                for idx in range(count):
                    cand = active[idx]
                    contact = np.uint32(0)
                    for pos in range(count):
                        contact |= joint[cand, active[pos]]
                    cost = (4 if mode >= 10000 else 2) * popcount(np.uint64(taken[cand])) - popcount(
                        np.uint64(contact & taken[cand])
                    )
                    if cost < best:
                        best = cost
                        row = cand
            elif shell:
                row = masked_row(active, count, taken, joint, costs, ptr[0] - 1, -mode, 0, pairs, discount, 0)
            elif mode < 0:
                row = masked_row(active, count, taken, joint, costs, ptr[0] - 1, 0, -mode, pairs, discount, 0)
            elif exchange is not None:
                row = price(active, count, taken, joint, prices, pairs, mode)
            elif short:
                row = short_price(active, count, taken, joint, prices)
            else:
                row = rank_row(active, count, taken, joint, prices, pairs, discount, mode)
            split[depth] = row
            pending[depth] = taken[row]
            ptr[depth] = taken[row]
            buf[offset] = 16
            offset = write(buf, offset + 1, row)
    meta[0] = depth
    return offset, 0


@njit(cache=True, no_cfunc_wrapper=True)
def short_tree(target, buf, data, cols, stabs, stabcols, span, tables, state, quota, mode):
    return rapid(
        target, buf, data, cols, stabs, stabcols, span, tables, state, quota, mode, False, False, None, None, True
    )
