"""Template proof tree, written as tokens, on a small pattern matrix in which every qubit lies in four checks.

generate runs the depth-first search of one level from the given roots. Inner nodes branch on an odd check
(SPLIT_CHECK) or on a chain of qubits chosen by decide (SPLIT_QUBIT), and nodes close by packing or fractional packing
(CLOSE_PACK, CLOSE_LP). Tokens below 128 are literal certificate bytes; a token 128 + i stands for check i of the
pattern if i is less than the number c of pattern checks, and for qubit i - c otherwise. pattern_copies translates the
tokens into the check and qubit indices of each copy of the pattern.
"""

import numpy as np
from numba.extending import register_jitable
from numba import njit
from .asymmetric.packing import pop, bit_index, pack, conflicts


@njit(inline="always")
def emit(out, offset, active, whole, half):
    if half:
        out[offset] = 33
        out[offset + 1] = 2
        out[offset + 2] = pop(whole | half)
        offset += 3
    else:
        out[offset] = 32
        out[offset + 1] = pop(whole)
        offset += 2
    while whole:
        out[offset] = active[bit_index(whole)] + 128
        offset += 1
        if half:
            out[offset] = 2
            offset += 1
        whole &= whole - 1
    while half:
        out[offset] = active[bit_index(half)] + 128
        out[offset + 1] = 1
        offset += 2
        half &= half - 1
    return offset


@njit(cache=True, no_cfunc_wrapper=True)
def setup(matrix):
    height, size = matrix.shape
    rows = np.zeros((height, 16), np.int32)
    columns = np.zeros((size, 4), np.int32)
    used = np.zeros(size, np.int32)
    width = np.zeros(height, np.int32)
    masks = np.zeros((size, 4), np.int32)
    touch = np.zeros((size, height), np.int32)
    joint = np.zeros((height, height), np.int32)
    for row in range(height):
        for col in range(size):
            if matrix[row, col]:
                slot = used[col]
                rows[row, width[row]] = col
                columns[col, slot] = row
                masks[col, slot] = 1 << width[row]
                touch[col, row] = 1 << slot
                for prev in range(slot):
                    dest = columns[col, prev]
                    joint[row, dest] |= masks[col, slot]
                    joint[dest, row] |= masks[col, prev]
                width[row] += 1
                used[col] += 1
    overlap = np.zeros((size, height), np.uint64)
    for col in range(size):
        for slot in range(4):
            dest = columns[col, slot]
            for row in range(height):
                overlap[col, row] |= np.uint64(joint[row, dest]) << np.uint64(16 * slot)
    select = np.zeros(16, np.uint64)
    for mark in range(16):
        for slot in range(4):
            if (mark >> slot) & 1:
                select[mark] |= np.uint64(65535) << np.uint64(16 * slot)
    internal = np.zeros((size, 4), np.int32)
    for col in range(size):
        for skip in range(4):
            for left in range(4):
                if left != skip:
                    for right in range(left):
                        if right != skip:
                            internal[col, skip] += pop(joint[columns[col, left], columns[col, right]]) - 1
    return rows, columns, masks, touch, joint, overlap, select, ((1 << width) - 1).astype(np.int32), internal


@njit(inline="always")
def toggle(col, columns, masks, free):
    for slot in range(4):
        free[columns[col, slot]] ^= masks[col, slot]


@register_jitable(cache=True, _nrt=False, no_cfunc_wrapper=True)
def price(col, count, odd, data, free, edges, cfg, penalty, single):
    rows, columns, masks, touch, joint, overlap, select, initial = data[:8]
    if single >= 0:
        remain = 15 ^ touch[col, odd[single]]
        gone = 1 << single
    else:
        remain = 15
        gone = 0
        for idx in range(count):
            mark = touch[col, odd[idx]]
            remain ^= mark
            gone |= (mark != 0) << idx
    active = select[remain]
    unit = np.uint64(0x0001000100010001)
    added = np.uint64(0)
    delta = -cfg[0] if single >= 0 else (pop(gone) - 2) * cfg[1]
    for idx in range(count):
        if not (gone >> idx) & 1:
            row = odd[idx]
            change = overlap[col, row] & active & (unit * np.uint64(free[row]))
            if change:
                for lane in range(4):
                    shift = np.uint64(16 * lane)
                    added += np.uint64(pop((change >> shift) & np.uint64(65535))) << shift
            delta += penalty[pop(edges[idx] & ~gone) + pop(change)]
    for slot in range(4):
        if remain & (1 << slot):
            row = columns[col, slot]
            degree = np.int64((added >> np.uint64(16 * slot)) & np.uint64(65535))
            internal = 0
            others = remain ^ (1 << slot)
            while others:
                dest = columns[col, bit_index(others)]
                others &= others - 1
                internal += pop(joint[row, dest] & free[row]) - 1
            delta += penalty[min(63, degree + internal)]
    return np.exp2(delta), gone


@register_jitable(cache=True, _nrt=False, no_cfunc_wrapper=True)
def estimate(odd, count, free, data, cfg):
    rows, columns, masks, touch, joint, overlap, select, initial, internal = data
    best = 1.0e20
    pivot = -1
    unit = np.uint64(0x0001000100010001)
    for idx in range(count):
        row = odd[idx]
        meet = 0
        degree = 0
        for other in range(count):
            contact = joint[row, odd[other]] & free[row]
            meet |= contact
            degree += pop(contact)
        bits = free[row] & ~meet
        score = pop(free[row]) + cfg[5] * pop(meet) + cfg[6] * (degree - pop(meet))
        while bits and score < best:
            col = rows[row, bit_index(bits)]
            bits &= bits - 1
            hit = touch[col, row]
            mask = select[15 ^ hit]
            links = 0
            for other in range(count):
                dest = odd[other]
                if dest != row:
                    links += pop(overlap[col, dest] & mask & (unit * np.uint64(free[dest])))
            score += links + cfg[7] * internal[col, bit_index(hit)]
        if score < best:
            best, pivot = score, row
    return pivot


@register_jitable(cache=True, _nrt=False, no_cfunc_wrapper=True)
def decide(odd, count, need, depth, free, data, chain, aux, work, cfg, penalty):
    rows, columns, masks, touch, joint = data[:5]
    edges = aux[0]
    cost, code, members, loss, trial = work
    if count >= need:
        whole, half, length = pack(odd, count, need, free, rows, joint, chain, aux, cfg)
        if length < 2:
            return length, whole, half, -1
        if depth > cfg[4] and length <= 62:
            return length, whole, half, -1
    else:
        whole, half, length = 0, 0, -1
        if depth > cfg[4]:
            pivot = estimate(odd, count, free, data, cfg)
            return 0, 0, 0, pivot
        conflicts(odd, count, free, joint, edges, aux[1], aux[6])
    amount = 0
    for idx in range(count):
        row = odd[idx]
        bits = aux[6][idx]
        while bits:
            col = rows[row, bit_index(bits)]
            bits &= bits - 1
            if cost[col] == 0:
                cost[col], members[amount] = price(col, count, odd, data, free, edges, cfg, penalty, -1)
                code[amount] = col
                amount += 1
    best = 1.0e90
    pivot = -1
    if length > 0:
        if length <= 62:
            best = 0.0
            for pos in range(length):
                best += cost[chain[pos]]
        chosen = (1 << count) - 1
        for step in range(count - need):
            for idx in range(count):
                loss[idx] = 0.0
            for pos in range(amount):
                sub = members[pos] & chosen
                if sub & (sub - 1):
                    value = cost[code[pos]] / (pop(sub) - 1)
                    while sub:
                        loss[bit_index(sub)] += value
                        sub &= sub - 1
            remove = bit_index(chosen)
            for idx in range(count):
                if loss[idx] > loss[remove]:
                    remove = idx
            chosen ^= 1 << remove
        total = 0.0
        other = 0
        for pos in range(amount):
            sub = members[pos] & chosen
            if sub & (sub - 1):
                total += cost[code[pos]]
                trial[other] = code[pos]
                other += 1
        if total < best:
            length, whole, half = other, chosen, 0
            for pos in range(other):
                chain[pos] = trial[pos]
        for pos in range(1, length):
            col = chain[pos]
            idx = pos
            while idx and cost[chain[idx - 1]] > cost[col]:
                chain[idx] = chain[idx - 1]
                idx -= 1
            chain[idx] = col
    else:
        length = 0
        for idx in range(count):
            row = odd[idx]
            bits = free[row]
            total = 0.0
            while bits:
                col = rows[row, bit_index(bits)]
                bits &= bits - 1
                value = cost[col]
                if value == 0:
                    value = price(col, count, odd, data, free, edges, cfg, penalty, idx)[0]
                total += value
                if total >= best:
                    break
            if total < best:
                best, pivot = total, row
    for pos in range(amount):
        cost[code[pos]] = 0.0
    return length, whole, half, pivot


@njit(cache=True, no_cfunc_wrapper=True)
def generate(data, roots, level, cfg, output, stats):
    rows, columns, masks, touch, joint, overlap, select, initial = data[:8]
    free = initial.copy()
    size = len(columns)
    aux = (
        np.empty(64, np.int64),
        np.empty(64, np.int64),
        np.empty(64, np.int64),
        np.empty(len(rows), np.int32),
        np.empty(size, np.int32),
        np.empty(size),
        np.empty(64, np.int64),
    )
    work = (np.zeros(size), np.empty(size, np.int32), np.empty(size, np.int64), np.empty(64), np.empty(size, np.int32))
    stack = np.zeros((level + 1, 6), np.int64)
    odd = np.empty((level + 1, 64), np.int32)
    counts = np.zeros(level + 1, np.int32)
    chain = np.empty((level + 1, size), np.int32)
    depth = 0
    offset = 0
    penalty = np.array([cfg[2] * (1.0 - cfg[3] ** idx) for idx in range(64)])
    root = 0
    while offset < len(output) - 512:
        if depth == 0:
            if root == len(roots):
                return offset
            col = roots[root, 0]
        else:
            pos, length, batch, whole, half, pivot = stack[depth]
            if pos == length:
                if pivot >= 0:
                    output[offset] = 16
                    output[offset + 1] = 128 + pivot
                    offset += 2
                    scan = free[pivot]
                    while scan:
                        chain[depth, length] = rows[pivot, bit_index(scan)]
                        length += 1
                        scan &= scan - 1
                    stats[root, 0] += length - pos
                    stack[depth, 1] = length
                    stack[depth, 5] = -2
                    continue
                if pivot == -1:
                    offset = emit(output, offset, odd[depth], whole, half)
                    stats[root, 2] += 1
                for idx in range(length):
                    toggle(chain[depth, idx], columns, masks, free)
                depth -= 1
                if depth == 0:
                    for idx in range(1, roots.shape[1]):
                        toggle(roots[root, idx], columns, masks, free)
                    stats[root, 3] = offset
                    root += 1
                continue
            col = chain[depth, pos]
            if pos < batch:
                output[offset] = 18
                output[offset + 1] = 128 + len(rows) + col
                offset += 2
                stats[root, 1] += 1
            stack[depth, 0] += 1
        toggle(col, columns, masks, free)
        active = 15
        count = 0
        for pos in range(counts[depth]):
            row = odd[depth, pos]
            mark = touch[col, row]
            active ^= mark
            odd[depth + 1, count] = row
            count += mark == 0
        while active:
            odd[depth + 1, count] = columns[col, bit_index(active)]
            count += 1
            active &= active - 1
        if count == 0:
            return -2
        depth += 1
        counts[depth] = count
        if depth == level:
            length, whole, half, pivot = 0, 0, 0, -2
        else:
            length, whole, half, pivot = decide(
                odd[depth], count, level - depth + 1, depth, free, data, chain[depth], aux, work, cfg, penalty
            )
        stack[depth, 0] = 0
        stack[depth, 1] = length
        stack[depth, 2] = length
        stack[depth, 3] = whole
        stack[depth, 4] = half
        stack[depth, 5] = pivot
    return -1
