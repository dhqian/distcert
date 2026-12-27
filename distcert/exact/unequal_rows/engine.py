"""The compiled proof search of unequal_rows.

generate proves one level below a SPLIT_SYM root over the qubit orbits. It branches on odd checks and on single
qubits and closes nodes by CLOSE_STAB with a stabilizer and by packings of odd checks, unhit regions and extra checks
(packing), written as CLOSE_PACK or as CLOSE_LP with weights 1/2 and 1.
"""

import numpy as np
from numba.extending import register_jitable
from numba import njit
from .geometry import first, count
from .cancel import sample, repair, narrow


@njit(cache=True, inline="always")
def short_id(buf, ptr, number):
    buf[ptr] = number | (128 * (number >= 128))
    buf[ptr + 1] = number >> 7
    return ptr + 1 + (number >= 128)


@njit(cache=True, inline="always")
def emit(buf, ptr, number):
    number = np.int32(number)
    if number >= 16384:
        buf[ptr] = 128 | number
        ptr += 1
        number >>= 7
    return short_id(buf, ptr, number)


@njit(cache=True, inline="always")
def close_pack(buf, ptr, pack, depth, code, short):
    if code < 256:
        buf[ptr] = 32
        buf[ptr + 1] = code
        ptr += 2
        if short:
            for idx in range(code):
                ptr = short_id(buf, ptr, pack[depth, idx])
        else:
            for idx in range(code):
                ptr = emit(buf, ptr, pack[depth, idx])
    else:
        size = code & 255
        buf[ptr] = 33
        buf[ptr + 1] = 2
        buf[ptr + 2] = size
        ptr += 3
        for idx in range(size):
            ptr = emit(buf, ptr, pack[depth, idx])
            buf[ptr] = 1 + (idx < ((code >> 8) - 1))
            ptr += 1
    return ptr


@register_jitable(cache=True, no_cfunc_wrapper=True)
def packing(checks, joint, free, odd, size, budget, pack, depth, branch, work, graph, pending, level):
    pending[depth] = budget + 1
    kept = 0
    for idx in range(size):
        row = odd[depth, idx]
        mask = free[row]
        for pos in range(kept):
            if mask & joint[row, pack[depth, pos]]:
                break
        else:
            pack[depth, kept] = row
            kept += 1
            if kept > budget:
                return 0
    if size > 56 or kept + min(4, (budget + 1) // 2) < budget:
        return -1
    original = size
    for idx in range(size):
        row = odd[depth, idx]
        work[0, idx] = row
        work[1, idx] = 0
        graph[idx] = 0
        for pos in range(idx):
            shared = count(joint[row, work[0, pos]] & free[row])
            work[1, idx] += shared
            work[1, pos] += shared
            if level and shared:
                graph[idx] |= 1 << pos
                graph[pos] |= 1 << idx
    while size > budget + 1:
        worst = 0
        for idx in range(1, size):
            if work[1, idx] >= work[1, worst]:
                worst = idx
        row = work[0, worst]
        size -= 1
        work[0, worst] = work[0, size]
        work[1, worst] = work[1, size]
        for idx in range(size):
            work[1, idx] -= count(joint[row, work[0, idx]] & free[row])
    length = 0
    for idx in range(size):
        row = work[0, idx]
        pack[depth, idx] = row
        if not work[1, idx]:
            continue
        shared = np.uint32(0)
        for pos in range(idx):
            shared |= joint[row, work[0, pos]]
        shared &= free[row]
        while shared:
            col = checks[row, first(shared) + 1]
            for pos in range(length):
                if branch[depth, pos] == col:
                    break
            else:
                branch[depth, length] = col
                length += 1
                if length > 16:
                    return -1
            shared &= shared - np.uint32(1)
    if length and level:
        remaining = np.int64((1 << original) - 1)
        full = 0
        scan = remaining
        while scan:
            idx = first(scan)
            adjacent = graph[idx] & remaining
            scan &= scan - 1
            if not adjacent & (adjacent - 1):
                work[2, full] = odd[depth, idx]
                full += 1
                remaining &= ~(adjacent | (1 << idx))
                if adjacent:
                    scan = remaining
        need = 2 * (budget - full) + 1
        if need > count(remaining):
            return length
        if need < 0:
            for idx in range(budget + 1):
                pack[depth, idx] = work[2, idx]
            return 0
        extra = 0
        while remaining and need:
            idx = first(remaining)
            remaining &= remaining - 1
            row = odd[depth, idx]
            seen = np.uint32(0)
            repeat = np.uint32(0)
            for pos in range(full, full + (2 * (budget - full) + 1 - need)):
                shared = joint[row, work[2, pos]]
                repeat |= seen & shared
                seen |= shared
            repeat &= free[row]
            if repeat and count(remaining) >= need:
                continue
            while repeat:
                col = checks[row, first(repeat) + 1]
                repeat &= repeat - np.uint32(1)
                for pos in range(extra):
                    if work[3, pos] == col:
                        break
                else:
                    work[3, extra] = col
                    extra += 1
                    if extra >= length:
                        return length
            work[2, full + (2 * (budget - full) + 1 - need)] = row
            need -= 1
        total = 2 * budget + 1 - full
        if not need:
            for idx in range(total):
                pack[depth, idx] = work[2, idx]
            for idx in range(extra):
                branch[depth, idx] = work[3, idx]
            pending[depth] = total + 256 * (full + 1)
            return extra
    return length


@register_jitable(cache=True, no_cfunc_wrapper=True)
def select(joint, far, cost, tuning, free, bans, odd, depth, size, checks, qubits):
    bestprice = 1 << 40
    selected = -1
    for idx in range(size):
        row = odd[depth, idx]
        avail = free[row] & ~bans[row]
        price = np.int64(cost[row, avail]) if avail < cost.shape[1] else count(avail) * 256
        if tuning[3] and avail < cost.shape[1]:
            price = 0
            rest = np.int64(avail)
            while rest:
                col = checks[row, first(rest) + 1]
                narrowest = 6
                for pos in range(1, qubits[col, 0] + 1):
                    other = qubits[col, pos]
                    if other != row:
                        width = count(free[other] & ~bans[other]) - 1
                        narrowest = min(narrowest, width)
                price += cost[row, rest & -rest] * max(8, 256 + tuning[3] * (narrowest - 4)) // 256
                rest &= rest - 1
        if tuning[0] != 0 or tuning[1] != 0:
            same = np.uint32(0)
            near = np.uint32(0)
            repeated = np.uint32(0)
            for pos in range(size):
                dest = odd[depth, pos]
                same |= joint[row, dest]
                repeated |= near & far[row, dest]
                near |= far[row, dest]
            price += count(same & avail) * tuning[0] + count(near & avail) * tuning[1]
            if tuning[3] and tuning[4] & 2:
                price += count(repeated & avail) * 256
        if price < bestprice:
            bestprice = price
            selected = row
            if not avail:
                return row
    return selected


@register_jitable(cache=True, no_cfunc_wrapper=True)
def update_bans(stabs, other, leaders, qubits, position, col, gap, bans, blocked, log, top):
    for idx in range(1, other[col, 0] + 1):
        stab = other[col, idx]
        leader = leaders[stab]
        now = gap[stab] - 2 + (leader == col)
        gap[stab] = now
        if now <= 2:
            for pos in range(1, stabs[stab, 0] + 1):
                target = stabs[stab, pos]
                if blocked[target] or (target == leader and now == 2):
                    continue
                log[top] = target
                top += 1
                blocked[target] = stab + 1
                for at in range(1, qubits[target, 0] + 1):
                    bans[qubits[target, at]] |= position[target, at]
    return top


@njit(cache=True, inline="always")
def toggle(qubits, position, free, col):
    for idx in range(1, qubits[col, 0] + 1):
        free[qubits[col, idx]] ^= position[col, idx]


@register_jitable(cache=True, no_cfunc_wrapper=True)
def logical(basis, path, depth):
    for idx in range(basis.shape[1]):
        val = np.uint64(0)
        for pos in range(1, depth + 1):
            val ^= basis[path[pos], idx]
        if val:
            return True
    return False


@njit(cache=True, no_cfunc_wrapper=True)
def generate(tables, state, basis, limit, buf, instrument, regions, ext, short):
    links, weights, priority, mode = ext
    membership, touched, all_areas, groups, reach, conflict = regions
    checks, qubits, position, touch, joint, far, cost, tuning, stabs, other, leaders = tables
    (
        cursor,
        order,
        offsets,
        free,
        bans,
        blocked,
        gap,
        odd,
        sizes,
        path,
        branch,
        length,
        slot,
        pack,
        pending,
        log,
        tops,
        rootcost,
        stats,
        work,
        graph,
    ) = state
    depth = cursor[0]
    orbit = cursor[1]
    ptr = 0
    while ptr < len(buf) - 1024:
        if depth == 0:
            if orbit >= len(offsets) - 1:
                buf[ptr] = 2
                return ptr + 1, 1
            col = order[offsets[orbit]]
            if orbit:
                for pos in range(offsets[orbit - 1] + 1, offsets[orbit]):
                    toggle(qubits, position, free, order[pos])
            orbit += 1
        elif slot[depth] >= length[depth]:
            if pending[depth] > 0:
                ptr = close_pack(buf, ptr, pack, depth, pending[depth], short)
            for pos in range(length[depth]):
                toggle(qubits, position, free, branch[depth, pos])
            for pos in range(tops[depth - 1], tops[depth]):
                target = log[pos]
                blocked[target] = 0
                toggle(qubits, position, bans, target)
            col = path[depth]
            for idx in range(1, other[col, 0] + 1):
                stab = other[col, idx]
                gap[stab] += 2 - (leaders[stab] == col)
            depth -= 1
            continue
        else:
            col = branch[depth, slot[depth]]
            slot[depth] += 1
            if pending[depth]:
                buf[ptr] = 18
                ptr = emit(buf, ptr + 1, col)
        toggle(qubits, position, free, col)
        child = depth + 1
        path[child] = col
        if instrument:
            rootcost[orbit - 1] += 1
        size = 0
        mask = np.int64((1 << qubits[col, 0]) - 1)
        for idx in range(sizes[depth]):
            row = odd[depth, idx]
            bit = touch[col, row]
            odd[child, size] = row
            mask ^= bit
            size += bit == 0
        while mask:
            odd[child, size] = qubits[col, first(mask) + 1]
            mask &= mask - 1
            size += 1
        budget = limit - child
        if not size:
            if logical(basis, path, child):
                buf[ptr] = 3
                return ptr + 1, -child
            continue
        if not budget:
            continue
        if blocked[col]:
            buf[ptr] = 36
            buf[ptr + 1] = 1
            ptr = emit(buf, ptr + 2, blocked[col] - 1)
            if instrument:
                stats[0, budget, size] += 1
            continue
        empty = -1
        for idx in range(size):
            row = odd[child, idx]
            if not free[row]:
                empty = row
                break
        if empty >= 0:
            buf[ptr] = 16
            ptr = emit(buf, ptr + 1, empty)
            continue
        chain = -1
        room = budget
        areas = all_areas
        if areas:
            for idx in range(1, child + 1):
                areas &= ~membership[path[idx]]
            if tuning[4] & 1:
                for idx in range(size):
                    row = odd[child, idx]
                    rest = np.int64(free[row])
                    while rest:
                        areas &= ~membership[checks[row, first(rest) + 1]]
                        rest &= rest - 1
            else:
                for idx in range(size):
                    areas &= ~touched[odd[child, idx]]
            best = 0
            for group in groups:
                candidate = group & areas
                if count(candidate) > count(best):
                    best = candidate
            if tuning[4] & 2:
                prefix = offsets[orbit - 1]
                rest = areas
                chosen = np.int64(0)
                while rest:
                    bit = first(rest)
                    chosen |= 1 << bit
                    rest &= ~conflict[prefix, bit]
                    rest &= ~(1 << bit)
                if count(chosen) > count(best):
                    best = chosen
                rest = best
                while rest:
                    areas &= ~conflict[prefix, first(rest)]
                    rest &= rest - 1
                areas &= ~best
                while areas:
                    bit = first(areas)
                    best |= 1 << bit
                    areas &= ~conflict[prefix, bit]
                    areas &= ~(1 << bit)
            areas = best
            room = max(0, room - count(areas))
        if size > room:
            if mode == 2:
                chain = narrow(checks, free, odd, size, budget, pack, child, branch, work, pending, priority)
                if chain > 0:
                    chain = repair(links, odd, child, size, pack, budget + 1, branch, chain, joint, free, touch, work)
            else:
                chain = packing(
                    checks,
                    joint,
                    free,
                    odd,
                    size,
                    room,
                    pack,
                    child,
                    branch,
                    work,
                    graph,
                    pending,
                    tuning[2] if room == budget else 0,
                )
                if mode == 1 and 0 < chain <= 8 and pending[child] == budget + 1:
                    sample(
                        weights,
                        odd,
                        child,
                        size,
                        pack,
                        budget + 1,
                        branch,
                        chain,
                        qubits,
                        joint,
                        free,
                        touch,
                        position,
                        blocked,
                    )
            if room != budget and chain >= 0:
                used = room + 1
                if chain == 0:
                    for idx in range(size):
                        if used > budget:
                            break
                        row = odd[child, idx]
                        for at in range(used):
                            if row == pack[child, at] or free[row] & joint[row, pack[child, at]]:
                                break
                        else:
                            pack[child, used] = row
                            used += 1
                while used <= budget:
                    pack[child, used] = len(checks) + first(areas)
                    areas &= areas - 1
                    used += 1
                pending[child] = budget + 1
            if chain == 0:
                ptr = close_pack(buf, ptr, pack, child, pending[child], short)
                if instrument:
                    stats[1, budget, size] += 1
                continue
        tops[child] = update_bans(stabs, other, leaders, qubits, position, col, gap, bans, blocked, log, tops[depth])
        depth = child
        sizes[depth] = size
        slot[depth] = 0
        if chain > 0:
            effective = chain + int(all_areas != 0)
            for idx in range(chain):
                effective -= blocked[branch[depth, idx]] != 0
            if mode == 2 and tuning[4]:
                effective = (5 * effective + 3) // 4
            for idx in range(size):
                row = odd[child, idx]
                if count(free[row] & ~bans[row]) < effective:
                    chain = -1
                    break
        if chain > 0:
            length[depth] = chain
            if instrument:
                stats[2, budget, size] += 1
        else:
            pending[depth] = 0
            row = select(joint, far, cost, tuning, free, bans, odd, depth, size, checks, qubits)
            buf[ptr] = 16
            ptr = emit(buf, ptr + 1, row)
            width = 0
            available = np.int64(free[row])
            while available:
                branch[depth, width] = checks[row, first(available) + 1]
                available &= available - 1
                width += 1
            length[depth] = width
            if instrument:
                stats[3 + (width == 0), budget, size] += 1
    cursor[0] = depth
    cursor[1] = orbit
    return ptr, 0
