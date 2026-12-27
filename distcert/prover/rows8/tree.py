"""Numba kernels of the rows8 tree search. walk() searches the subtree of one root orbit depth first and writes
CLOSE_STAB (including the equality case), CLOSE_PACK, CLOSE_LP, SPLIT_QUBIT and SPLIT_CHECK records; try_pack() packs
odd checks with disjoint free qubits, replaces a colliding check by a pair term through the shared qubit, and adds
odd ring checks. walk() returns when the subtree is done, when the output buffer is nearly full, or at a node with
zero syndrome, which the caller tests against the stabilizer space."""

import numpy as np
from numba import njit
from .layout import emit
from .bitsets import include, overlaps


@njit(cache=True, _nrt=False)
def swap_bit(bit, total, cols, odd, slots):
    for index in range(1, cols[bit, 0] + 1):
        row = cols[bit, index]
        slot = slots[row]
        if slot >= 0:
            total -= 1
            last = odd[total]
            odd[slot] = last
            slots[last] = slot
            slots[row] = -1
        else:
            odd[total] = row
            slots[row] = total
            total += 1
    return total


@njit(cache=True, _nrt=False)
def adjust(bit, direction, gcols, sizes, top, hits):
    closed = -1
    for slot in range(1, gcols[bit, 0] + 1):
        row = gcols[bit, slot]
        hits[row] += direction * (2 - int(bit == top[row]))
        if hits[row] >= sizes[row, 0]:
            closed = row
    return closed


@njit(cache=True, _nrt=False, inline="always")
def find_exit(row, bit, cols, labels, slots, bits):
    offsets, values, table, busy, free = bits
    base = 1
    while cols[bit, base] != row:
        base += 1
    busy[offsets[bit]] ^= values[bit]
    for side in range(1, cols[bit, 0] + 1):
        other = cols[bit, side]
        if slots[other] >= 0 or labels[bit, base, side] < 0:
            continue
        if not overlaps(table, other, busy):
            busy[offsets[bit]] ^= values[bit]
            return other, labels[bit, base, side]
    busy[offsets[bit]] ^= values[bit]
    return -1, -1


@njit(cache=True, _nrt=False)
def put_pack(out, pos, pack, length):
    out[pos] = 0x20
    pos = emit(out, pos + 1, length)
    for index in range(length):
        pos = emit(out, pos, pack[index])
    return pos


@njit(cache=True, _nrt=False)
def append_rings(graph, state, length, total, budget, bits, high):
    rows, cols, stabilizers, gcols, top, labels, prices, near, terms, base = graph
    fixed, odd, slots, hits, costs, pack, alts, rejects = state
    offsets, values, table, busy, free = bits
    for index in range(total):
        row = odd[index]
        for gap in range(4, 9):
            if fixed[rows[row, gap]] == 0:
                continue
            for version in range(3 if high else 2):
                variant = 10 + gap - 4 if version == 2 else 2 * (gap - 4) + version
                code = 17 * row + variant
                if not overlaps(table, len(rows) + code, busy):
                    parity = 0
                    for slot in range(1, terms[code, 0] + 1):
                        parity ^= int(slots[terms[code, slot]] >= 0)
                    if parity:
                        pack[length] = base + code
                        length += 1
                        if length > budget:
                            return length
                        include(table, len(rows) + code, busy, free)
        if high:
            for code in range(17 * row + 15, 17 * row + 17):
                if not overlaps(table, len(rows) + code, busy):
                    parity = 0
                    for slot in range(1, terms[code, 0] + 1):
                        parity ^= int(slots[terms[code, slot]] >= 0)
                    if parity:
                        pack[length] = base + code
                        length += 1
                        if length > budget:
                            return length
                        include(table, len(rows) + code, busy, free)
    return length


@njit(cache=True, _nrt=False)
def try_pack(graph, state, total, budget, bits, out, pos, stats, high):
    rows, cols, stabilizers, gcols, top, labels, prices, near, terms, base = graph
    fixed, odd, slots, hits, costs, pack, alts, rejects = state
    offsets, values, table, busy, free = bits
    busy[:] = np.uint64(0)
    length = 0
    missed = 0
    pivot = -1
    pivot_score = -1
    for index in range(total):
        row = odd[index]
        if overlaps(table, row, busy):
            for slot in range(1, rows[row, 0] + 1):
                bit = rows[row, slot]
                if busy[offsets[bit]] & values[bit]:
                    rejects[missed, 0] = row
                    rejects[missed, 1] = bit
                    missed += 1
                    break
        else:
            pack[length] = row
            length += 1
            if length > budget:
                stats[1] += 1
                return put_pack(out, pos, pack, length), -1
            include(table, row, busy, free)
    raw = length
    for index in range(missed):
        row, bit = rejects[index, 0], rejects[index, 1]
        if length + missed - index >= budget - 2:
            for slot in range(1, rows[row, 0] + 1):
                test = rows[row, slot]
                if test != bit and (busy[offsets[test]] & values[test]):
                    break
            else:
                other, label = find_exit(row, bit, cols, labels, slots, bits)
                if other >= 0:
                    pack[length] = label
                    length += 1
                    if length > budget:
                        stats[2] += 1
                        return put_pack(out, pos, pack, length), -1
                    include(table, row, busy, free)
                    include(table, other, busy, free)
                    continue
        score = cols[bit, 0]
        for slot in range(1, cols[bit, 0] + 1):
            score += 4 * int(slots[cols[bit, slot]] >= 0)
        if score > pivot_score:
            pivot_score = score
            pivot = bit
    before = length
    if len(terms) and budget - length <= 2:
        stats[8 + budget - length] += 1
        length = append_rings(graph, state, length, total, budget, bits, high)
        if length > budget:
            stats[14 + budget - before] += 1
            return put_pack(out, pos, pack, length), -1
    if length == budget:
        for index in range(raw):
            row = pack[index]
            count = 0
            for slot in range(1, rows[row, 0] + 1):
                bit = rows[row, slot]
                if fixed[bit]:
                    continue
                other, label = find_exit(row, bit, cols, labels, slots, bits)
                if other < 0:
                    break
                alts[count] = label
                count += 1
            else:
                if count == 0:
                    out[pos] = 0x10
                    return emit(out, pos + 1, row), -1
                stats[3] += 1
                stats[20 + budget - before] += 1
                out[pos] = 0x21
                pos = emit(out, pos + 1, count)
                pos = emit(out, pos, count + length)
                for slot in range(length):
                    pos = emit(out, pos, pack[slot])
                    pos = emit(out, pos, 1 if slot == index else count)
                for slot in range(count):
                    pos = emit(out, pos, alts[slot])
                    pos = emit(out, pos, 1)
                return pos, -1
    if length + (5 if high else 1) < budget:
        pivot = -1
    return pos, pivot


@njit(cache=True, _nrt=False)
def refresh(graph, state):
    rows, cols, stabilizers, gcols, top, labels, prices, near, terms, base = graph
    fixed, odd, slots, hits, costs, pack, alts, rejects = state
    for row in range(len(rows)):
        price = 0
        for slot in range(1, rows[row, 0] + 1):
            bit = rows[row, slot]
            if not fixed[bit]:
                price += prices[bit]
        costs[row] = price


@njit(cache=True, inline="always")
def resize(cols, costs, bit, price):
    for slot in range(1, cols[bit, 0] + 1):
        costs[cols[bit, slot]] += price


@njit(cache=True, _nrt=False)
def choose(graph, state, total):
    rows, cols, stabilizers, gcols, top, labels, prices, near, terms, base = graph
    fixed, odd, slots, hits, costs, pack, alts, rejects = state
    best = 1 << 50
    split = -1
    for index in range(total):
        row = odd[index]
        cost = costs[row]
        if cost >= best:
            continue
        if len(near):
            for slot in range(total):
                other = odd[slot]
                cost += near[row, other]
        if cost < best:
            best = cost
            split = row
    return split


@njit(cache=True, _nrt=False)
def walk(graph, state, bits, frames, stack, out, stats, high, limit, pos, depth, total, weight):
    offsets, values, table, busy, free = bits
    rows, cols, stabilizers, gcols, top, labels, prices, near, terms, base = graph
    fixed, odd, slots, hits, costs, pack, alts, rejects = state
    while depth >= 0:
        if pos >= len(out) - 65536:
            break
        step = frames[depth, 0]
        count = frames[depth, 1]
        if step >= 0:
            if step > 0:
                bit = stack[depth, step - 1]
                if bit >= 0:
                    total = swap_bit(bit, total, cols, odd, slots)
                    adjust(bit, -1, gcols, stabilizers, top, hits)
                    weight -= 1
                    fixed[bit] = -1
            if step >= count:
                for index in range(count):
                    bit = stack[depth, index]
                    if bit >= 0:
                        fixed[bit] = 0
                        free[offsets[bit]] |= values[bit]
                        resize(cols, costs, bit, prices[bit])
                depth -= 1
                continue
            bit = stack[depth, step]
            frames[depth, 0] = step + 1
            stats[0] += 1
            if bit >= 0:
                weight += 1
                fixed[bit] = 1
                free[offsets[bit]] ^= values[bit]
                resize(cols, costs, bit, -prices[bit])
                total = swap_bit(bit, total, cols, odd, slots)
                closed = adjust(bit, 1, gcols, stabilizers, top, hits)
                if total == 0:
                    stats[4] += 1
                    return pos, depth, total, weight, 1
                if weight == limit:
                    continue
                if closed >= 0:
                    stats[5] += 1
                    out[pos] = 0x24
                    out[pos + 1] = 1
                    pos = emit(out, pos + 2, closed)
                    continue
        budget = limit - weight
        pivot = -1
        if total + (5 if high else 2) >= budget:
            new_pos, pivot = try_pack(graph, state, total, budget, bits, out, pos, stats, high)
            if new_pos > pos:
                pos = new_pos
                continue
        depth += 1
        frames[depth, 0] = 0
        if pivot >= 0:
            stats[6] += 1
            out[pos] = 0x12
            pos = emit(out, pos + 1, pivot)
            stack[depth, 0] = pivot
            stack[depth, 1] = -1
            frames[depth, 1] = 2
        else:
            stats[7] += 1
            split = choose(graph, state, total)
            out[pos] = 0x10
            pos = emit(out, pos + 1, split)
            count = 0
            for slot in range(1, rows[split, 0] + 1):
                bit = rows[split, slot]
                if not fixed[bit]:
                    stack[depth, count] = bit
                    count += 1
            frames[depth, 1] = count
    return pos, depth, total, weight, 0
