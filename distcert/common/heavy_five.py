"""decide_five, the version of heavy_pack.decide for stages in which every qubit lies in exactly five checks and the
qubit masks have four words (at most 256 qubits, fewer than 256 checks).

The loops over the checks of a qubit have the fixed length five, and the vector intrinsic disjoint tests overlaps of
four-word masks. decide_five returns the same actions as heavy_pack.decide.
"""

import numpy as np
from llvmlite import ir
from numba import njit, types
from numba.cpython.unsafe.numbers import trailing_zeros
from numba.extending import intrinsic
from .heavy_pack import record as slow_record, mask, xor, join, meet, count, any_bit, rank_rows


@njit(cache=True, _nrt=False)
def record(output, offset, terms, weights, total, denom, factor, center, extra):
    """heavy_pack.record with one-byte D, count and weights and term indices of at most two bytes; larger cases go to
    heavy_pack.record."""
    if total + extra >= 128 or denom * factor >= 127:
        return slow_record(output, offset, terms, weights, total, denom, factor, center, extra)
    for idx in range(total):
        weights[np.uint32(terms[idx])] += factor
    if center >= 0:
        weights[center] += 1 - extra
        for idx in range(total, total + extra):
            weights[np.uint32(terms[idx])] += 1
    pos = offset + 3
    unique = 0
    for idx in range(total + extra):
        term = np.uint32(terms[idx])
        mass = weights[term]
        weights[term] = 0
        wide = int(term >= 128)
        output[pos] = (term & 127) | (wide << 7)
        output[pos + 1] = term >> 7
        output[pos + 1 + wide] = mass
        pos += (2 + wide) * int(mass != 0)
        unique += int(mass != 0)
    output[offset] = 0x21
    output[offset + 1] = denom * factor
    output[offset + 2] = unique
    return pos


@intrinsic
def disjoint(typingctx, bits, row, full):
    """Whether the four-word row bits[row] avoids the four-word tuple full."""

    def codegen(context, builder, signature, args):
        word = ir.IntType(64)
        lanes = ir.VectorType(word, 4)
        index = context.cast(builder, args[1], signature.args[1], types.int64)
        table = context.make_array(signature.args[0])(context, builder, args[0]).data
        ptr = builder.gep(table, [builder.mul(index, word(4))])
        support = builder.load(builder.bitcast(ptr, lanes.as_pointer()), align=8)
        conflict = ir.Constant(lanes, None)
        for lane in range(4):
            element = builder.extract_value(args[2], lane)
            conflict = builder.insert_element(conflict, element, word(lane))
        hits = builder.bitcast(builder.and_(support, conflict), ir.IntType(256))
        return builder.icmp_unsigned("==", hits, ir.IntType(256)(0))

    return types.boolean(bits, row, full), codegen


@njit(cache=True, _nrt=False, inline="always")
def valid_choices(bits, cols, pivot, positions, outside):
    """Bit set of the slots 1..5 of qubit pivot whose check is even and avoids `outside`."""
    choices = np.uint64(0)
    for slot in range(1, 6):
        other = np.uint32(cols[pivot, slot])
        good = (positions[other] < 0) & disjoint(bits, other, outside)
        choices |= np.uint64(good) << np.uint64(slot)
    return choices


@njit(cache=True, _nrt=False, inline="always")
def locate(overlap):
    """Index of the lowest set bit of a nonzero four-word mask."""
    first = overlap[0] if overlap[0] else overlap[1]
    second = overlap[2] if overlap[2] else overlap[3]
    index = int(overlap[0] == 0) if first else 2 + int(overlap[2] == 0)
    return index * 64 + np.int64(trailing_zeros(first if first else second))


@njit(cache=True, _nrt=False)
def lift(terms, weights, total, output, offset, positions, bits, cols, labels, full, denom):
    """heavy_pack.lift for these stages."""
    for idx in range(total):
        center = np.uint32(terms[idx])
        if center >= len(bits):
            continue
        overlap = meet(mask(bits, center, None), full)
        outside = xor(full, overlap)
        extra = 0
        while any_bit(overlap):
            pivot = locate(overlap)
            choices = valid_choices(bits, cols, pivot, positions, outside)
            if not choices:
                break
            other = np.uint32(cols[pivot, trailing_zeros(choices)])
            terms[total + extra] = labels[center, other]
            overlap = xor(overlap, meet(overlap, mask(bits, other, None)))
            extra += 1
        if not any_bit(overlap):
            return record(output, offset, terms, weights, total, denom, extra + 1, center, extra)
    return offset


@njit(cache=True, _nrt=False)
def repair(bits, cols, pivot, positions, outside, avail, occupied):
    """An even check through qubit pivot that avoids `outside`; among several, the one with the fewest free qubits
    plus three times its occupied qubits. -1 if there is none."""
    choices = valid_choices(bits, cols, pivot, positions, outside)
    if not choices:
        return -1
    chosen = cols[pivot, trailing_zeros(choices)]
    if not (choices & (choices - np.uint64(1))):
        return chosen
    best = 1 << 30
    while choices:
        other = cols[pivot, trailing_zeros(choices)]
        choices &= choices - np.uint64(1)
        support = mask(bits, np.uint32(other), None)
        price = count(meet(support, avail)) + 3 * count(meet(support, occupied))
        if price < best:
            best, chosen = price, other
    return chosen


@njit(cache=True, _nrt=False)
def branch(rows, cols, bits, neighbors, odd, length, work, avail, single, dual, triple, params, remaining):
    """The odd check to branch on, as in heavy_pack.choose with fixed weights."""
    best = 1 << 50
    chosen = odd[0]
    if remaining < params[9]:
        for idx in range(length):
            row = np.uint32(odd[idx])
            raw = mask(bits, row, None)
            cost = 4 * count(meet(raw, avail)) + count(meet(raw, dual)) + 2 * count(meet(raw, triple))
            if cost < best:
                chosen = row
                best = cost
        return chosen
    for idx in range(length):
        row = np.uint32(odd[idx])
        raw = mask(bits, row, None)
        work[5, row] = 8 - count(meet(raw, single)) - count(meet(raw, dual))
    for idx in range(length):
        row = np.uint32(odd[idx])
        total = 0
        for place in range(1, rows[row, 0] + 1):
            bit = np.uint32(rows[row, place])
            raw = mask(neighbors, bit, None)
            price = count(meet(raw, single)) + count(meet(raw, dual)) - 4
            for slot in range(1, 6):
                price += work[5, np.uint32(cols[bit, slot])]
            price = max(1, price)
            cost = price + ((200 * price * price) >> 8)
            if (avail[bit // 64] >> np.uint64(bit & 63)) & np.uint64(1):
                total += cost
        if total < best:
            best, chosen = total, row
    for idx in range(length):
        work[5, odd[idx]] = 0
    return chosen


@njit(cache=True, _nrt=False)
def decide_five(stage, free, odd, positions, length, remaining, workspace, params, output, offset, stats):
    """Closure or branching decision at an open node, by a packing like that of heavy_pack.compact (D = 2, then 3)."""
    roots, order, rows, cols, gcols, top, weight, labels, bits, neighbors = stage
    work, terms, weights, costs, marks = workspace
    avail = free[0], free[1], free[2], free[3]
    blank = xor(avail, avail)
    single = dual = triple = blank
    for idx in range(length):
        support = mask(bits, np.uint32(odd[idx]), None)
        triple = join(triple, meet(dual, support))
        dual = join(dual, meet(single, support))
        single = join(single, support)
    single, dual, triple = meet(single, avail), meet(dual, avail), meet(triple, avail)
    if length > remaining:
        total = 0
        full = once = high = blank
        rank_rows(work, 2, odd, bits, length, None, triple, dual, 2)
        span = length
        denom = 2
        for turn in range(3):
            if turn == 2:
                if 2 * remaining - total > params[3]:
                    break
                denom = 3
                high = full
                full = blank
                span = length
            passed = 0
            for idx in range(span):
                row = np.uint32(work[3 if turn == 1 else 2, idx])
                term = row
                raw = mask(bits, row, None)
                blocked = meet(raw, full)
                hits = count(blocked)
                if hits > 1:
                    continue
                if hits:
                    low = int((blocked[1] | blocked[3]) != 0)
                    high_bit = int((blocked[2] | blocked[3]) != 0)
                    local = trailing_zeros(blocked[0] | blocked[1] | blocked[2] | blocked[3])
                    pivot = low * 64 + high_bit * 128 + np.int64(local)
                    other = repair(
                        bits, cols, pivot, positions, xor(full, blocked), avail, once if denom == 2 else high
                    )
                    if other < 0:
                        continue
                    term = labels[row, other]
                    raw = xor(raw, mask(bits, other, None))
                terms[total] = term
                total += 1
                if total > remaining * denom:
                    stats[3 + 2 * (denom - 2)] += 1
                    return -1, record(output, offset, terms, weights, total, denom, 1, -1, 0)
                support = meet(raw, avail)
                if denom == 2:
                    full = join(full, meet(once, support))
                else:
                    full = join(full, meet(high, support))
                    high = join(high, meet(once, support))
                once = join(once, support)
                if turn == 0:
                    work[3, passed] = row
                    passed += 1
            span = passed
            if turn and total == remaining * denom:
                written = lift(terms, weights, total, output, offset, positions, bits, cols, labels, full, denom)
                if written > offset:
                    stats[4 + 2 * (denom - 2)] += 1
                    return -1, written
        if denom * remaining - total <= params[0] and any_bit(triple):
            chosen = -1
            peak = -1000000000
            for word in range(4):
                candidates = triple[word]
                while candidates:
                    bit = 64 * word + np.int64(trailing_zeros(candidates))
                    candidates &= candidates - np.uint64(1)
                    hits = 0
                    score = 0
                    for slot in range(1, 6):
                        near = np.uint32(cols[bit, slot])
                        taken = positions[near] >= 0
                        hits += taken
                        support = mask(bits, near, None)
                        score -= count(meet(dual, support)) * int(taken)
                    priority = hits * 10000 + score
                    if priority > peak:
                        peak = priority
                        chosen = bit
            return -2 - chosen, offset
    return branch(
        rows, cols, bits, neighbors, odd, length, work, avail, single, dual, triple, params, remaining
    ), offset
