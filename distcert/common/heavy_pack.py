"""Packing closures and branching choices of the heavy_columns level prover (exact.kit.handoff.heavy_columns and
prover.heavy_columns).

decide is called at every open node with the odd checks and the remaining budget W - w. With qubit masks of three,
four or eight 64-bit words it runs compact, otherwise sparse. It returns (action, end position): action -1 after
writing a CLOSE_PACK or CLOSE_LP record, -2 - b to branch with SPLIT_QUBIT on the qubit order[b], and otherwise an
odd check to branch on with SPLIT_CHECK. The mask helpers work on tuples of 3, 4 or 8 words.
"""

import numpy as np
from numba import njit
from numba.cpython.unsafe.numbers import trailing_zeros
from numba.extending import intrinsic


@intrinsic
def pop(typingctx, value):
    """Population count of an integer."""

    def codegen(context, builder, signature, args):
        return builder.ctpop(args[0])

    return value(value), codegen


@njit(cache=True, _nrt=False, inline="always")
def put(output, offset, value):
    """Write value as an unsigned LEB128 varint at output[offset]; returns the next offset."""
    while value >= 128:
        output[offset] = 128 | value
        offset += 1
        value >>= 7
    output[offset] = value
    return offset + 1


@njit(cache=True, _nrt=False)
def record(output, offset, terms, weights, total, denom, factor, center, extra):
    """Write CLOSE_LP (0x21) with D = denom * factor at output[offset]; returns the end offset.

    The terms terms[:total] get weight `factor` each, the terms terms[total:total + extra] weight 1, and the weight
    of `center` is lowered by extra - 1. Repeated terms are merged. The term list is written first and moved when the
    varints of D and of the count need more than the one byte each reserved for them.
    """
    base = offset + 3
    pos = base
    for idx in range(total + extra):
        term = terms[idx]
        weights[term] += factor if idx < total else 1
    if center >= 0:
        weights[center] += 1 - extra
    count = 0
    for idx in range(total + extra):
        term = terms[idx]
        if weights[term]:
            count += 1
            pos = put(output, pos, term)
            pos = put(output, pos, weights[term])
            weights[term] = 0
    header = put(output, offset + 1, denom * factor)
    if count >= 128 or header > offset + 2:
        add = int(count >= 128) + int(count >= 16384) + header - offset - 2
        for idx in range(pos - 1, base - 1, -1):
            output[idx + add] = output[idx]
        pos += add
    output[offset] = 0x21
    put(output, header, count)
    return pos


@njit(cache=True, _nrt=False)
def mask(bits, row, tag):
    """Row `row` of bits as a tuple of 3 words (tag a tuple), 4 words (tag None) or 8 words (otherwise)."""
    if isinstance(tag, tuple):
        return bits[row, 0], bits[row, 1], bits[row, 2]
    if tag is None:
        return bits[row, 0], bits[row, 1], bits[row, 2], bits[row, 3]
    return (
        bits[row, 0],
        bits[row, 1],
        bits[row, 2],
        bits[row, 3],
        bits[row, 4],
        bits[row, 5],
        bits[row, 6],
        bits[row, 7],
    )


@njit(cache=True, _nrt=False)
def meet(left, right):
    if len(left) == 3:
        return left[0] & right[0], left[1] & right[1], left[2] & right[2]
    if len(left) == 4:
        return left[0] & right[0], left[1] & right[1], left[2] & right[2], left[3] & right[3]
    return (
        left[0] & right[0],
        left[1] & right[1],
        left[2] & right[2],
        left[3] & right[3],
        left[4] & right[4],
        left[5] & right[5],
        left[6] & right[6],
        left[7] & right[7],
    )


@njit(cache=True, _nrt=False)
def join(left, right):
    if len(left) == 3:
        return left[0] | right[0], left[1] | right[1], left[2] | right[2]
    if len(left) == 4:
        return left[0] | right[0], left[1] | right[1], left[2] | right[2], left[3] | right[3]
    return (
        left[0] | right[0],
        left[1] | right[1],
        left[2] | right[2],
        left[3] | right[3],
        left[4] | right[4],
        left[5] | right[5],
        left[6] | right[6],
        left[7] | right[7],
    )


@njit(cache=True, _nrt=False)
def xor(left, right):
    if len(left) == 3:
        return left[0] ^ right[0], left[1] ^ right[1], left[2] ^ right[2]
    if len(left) == 4:
        return left[0] ^ right[0], left[1] ^ right[1], left[2] ^ right[2], left[3] ^ right[3]
    return (
        left[0] ^ right[0],
        left[1] ^ right[1],
        left[2] ^ right[2],
        left[3] ^ right[3],
        left[4] ^ right[4],
        left[5] ^ right[5],
        left[6] ^ right[6],
        left[7] ^ right[7],
    )


@njit(cache=True, _nrt=False)
def count(masked):
    if len(masked) == 3:
        return np.int64(pop(masked[0]) + pop(masked[1]) + pop(masked[2]))
    value = pop(masked[0]) + pop(masked[1]) + pop(masked[2]) + pop(masked[3])
    if len(masked) == 8:
        value += pop(masked[4]) + pop(masked[5]) + pop(masked[6]) + pop(masked[7])
    return np.int64(value)


@njit(cache=True, _nrt=False)
def any_bit(masked):
    if len(masked) == 3:
        return (masked[0] | masked[1] | masked[2]) != 0
    value = masked[0] | masked[1] | masked[2] | masked[3]
    if len(masked) == 8:
        value |= masked[4] | masked[5] | masked[6] | masked[7]
    return value != 0


@njit(cache=True, _nrt=False)
def first(masked):
    for word in range(len(masked)):
        if masked[word]:
            return word * 64 + np.int64(trailing_zeros(masked[word]))
    return -1


@njit(cache=True, _nrt=False)
def lift(terms, weights, total, output, offset, positions, bits, cols, labels, full, tag, denom):
    """Gain the missing unit of weight when the packing terms[:total] is exactly at the budget.

    Looks for a term `center` (an input check) whose full qubits can all be covered by pair terms center + other,
    where other is an even check through the qubit with no full qubit outside center. Writes the packing with these
    extra terms by record (factor extra + 1) and returns the end offset, or `offset` if there is no such term.
    """
    for idx in range(total):
        center = terms[idx]
        if center >= len(bits) or (idx and terms[idx - 1] == center):
            continue
        overlap = meet(mask(bits, center, tag), full)
        outside = xor(full, overlap)
        extra = 0
        while any_bit(overlap):
            pivot = first(overlap)
            found = False
            for place in range(1, cols[pivot, 0] + 1):
                other = cols[pivot, place]
                if positions[other] >= 0:
                    continue
                support = mask(bits, other, tag)
                if not any_bit(meet(support, outside)) and labels[center, other] > 0:
                    terms[total + extra] = labels[center, other]
                    overlap = xor(overlap, meet(overlap, support))
                    extra += 1
                    found = True
                    break
            if not found:
                break
        if not any_bit(overlap):
            return record(output, offset, terms, weights, total, denom, extra + 1, center, extra)
    return offset


@njit(cache=True, _nrt=False)
def rank_rows(work, target, odd, bits, length, tag, conflict, secondary, scale):
    """Stable counting sort of the odd checks into work[target] by their number of qubits in `conflict` (with
    `scale`, by (scale * that number + their number of qubits in `secondary`) / 2), capped at 7."""
    if length < 256:
        grouped = np.uint64(0)
        for idx in range(length):
            row = odd[idx]
            raw = mask(bits, row, tag)
            level = count(meet(raw, conflict))
            if scale:
                level = (scale * level + count(meet(raw, secondary))) >> 1
            shift = np.uint64(8 * min(7, level))
            work[0, idx] = shift
            grouped += np.uint64(1) << shift
        grouped *= np.uint64(0x0101010101010101)
        for idx in range(length):
            shift = np.uint64(work[0, idx])
            grouped -= np.uint64(1) << shift
            dest = (grouped >> shift) & np.uint64(255)
            work[target, dest] = odd[idx]
        return
    for bucket in range(8):
        work[1, bucket] = 0
    for idx in range(length):
        row = odd[idx]
        level = count(meet(mask(bits, row, tag), conflict))
        if scale:
            level = (scale * level + count(meet(mask(bits, row, tag), secondary))) // 2
        level = min(7, level)
        work[0, idx] = level
        work[1, level] += 1
    cur = 0
    for bucket in range(8):
        cur += work[1, bucket]
        work[1, bucket] = cur
    for idx in range(length):
        level = work[0, idx]
        work[1, level] -= 1
        work[target, work[1, level]] = odd[idx]


@njit(cache=True, _nrt=False)
def choose(
    rows, cols, bits, neighbors, odd, positions, length, workspace, tag, avail, single, dual, triple, params, remaining
):
    """The odd check to branch on.

    With params[5] = 0 or a remaining budget below params[9], the cost of a check is a weighted count of its free
    qubits and of those in two (dual) or three (triple) odd checks. Otherwise it is a sum of prices of its free
    qubits, computed from their neighbourhoods and the odd checks through them, with weights from params.
    """
    work, terms, weights, costs, marks = workspace
    best = 1 << 50
    chosen = odd[0]
    if params[5] == 0 or remaining < params[9]:
        for idx in range(length):
            row = odd[idx]
            raw = mask(bits, row, tag)
            if params[5] == 0:
                cost = (
                    100 * count(meet(raw, avail))
                    + params[1] * count(meet(raw, dual))
                    + params[2] * count(meet(raw, triple))
                )
            else:
                cost = 4 * count(meet(raw, avail)) + count(meet(raw, dual)) + 2 * count(meet(raw, triple))
            if cost < best:
                chosen = row
                best = cost
        return chosen
    for idx in range(length):
        row = odd[idx]
        raw = mask(bits, row, tag)
        work[5, row] = (
            params[1]
            - count(meet(raw, single))
            - params[5] * count(meet(raw, dual))
            + params[6] * count(meet(raw, avail))
        )
        for place in range(1, rows[row, 0] + 1):
            marks[rows[row, place]] = 0
    for idx in range(length):
        row = odd[idx]
        cost = 0
        for place in range(1, rows[row, 0] + 1):
            bit = rows[row, place]
            if not (avail[bit // 64] >> np.uint64(bit & 63)) & np.uint64(1):
                continue
            if not marks[bit]:
                support = mask(neighbors, bit, tag)
                price = (
                    count(meet(support, single))
                    + params[5] * count(meet(support, dual))
                    - params[6] * count(meet(support, avail))
                )
                price += params[2] - params[8] * (cols[bit, 0] - 5)
                for slot in range(1, cols[bit, 0] + 1):
                    other = cols[bit, slot]
                    if positions[other] >= 0:
                        price += work[5, other]
                price = max(1, price)
                costs[bit] = price + ((params[7] * price * price) >> 8)
                marks[bit] = 1
            cost += costs[bit]
            if cost >= best:
                break
        if cost < best:
            chosen = row
            best = cost
    return chosen


@njit(cache=True, _nrt=False)
def compact(stage, free, odd, positions, length, remaining, workspace, params, output, offset, stats, tag):
    """decide for 3-, 4- and 8-word masks.

    When there are more odd checks than the budget, the odd checks are packed greedily so that every free qubit is
    covered at most D times: two passes with D = 2 and, if that falls at most params[3] terms short, two more with
    D = 3. A check that meets qubits already covered D times is replaced by its cheapest sum with an even check
    through such a qubit (a pair term), if that sum avoids them. A packing exactly at the budget is passed to lift.
    If no closure is found and the packing is at most
    params[0] terms short, the search branches on the qubit in three odd checks with the most odd checks through
    it; otherwise choose picks an odd check.
    """
    roots, order, rows, cols, gcols, top, weight, labels, bits, neighbors = stage
    work, terms, weights, costs, marks = workspace
    if isinstance(tag, tuple):
        avail = free[0], free[1], free[2]
    elif tag is None:
        avail = free[0], free[1], free[2], free[3]
    else:
        avail = free[0], free[1], free[2], free[3], free[4], free[5], free[6], free[7]
    blank = xor(avail, avail)
    single = blank
    dual = blank
    triple = blank
    for idx in range(length):
        support = meet(mask(bits, odd[idx], tag), avail)
        triple = join(triple, meet(dual, support))
        dual = join(dual, meet(single, support))
        single = join(single, support)
    if length > remaining:
        total = 0
        full = blank
        once = blank
        high = blank
        rank_rows(work, 2, odd, bits, length, tag, triple, dual, params[4])
        span = length
        denom = 2
        for turn in range(4):
            if turn == 2:
                if 2 * remaining - total > params[3]:
                    break
                denom = 3
                rank_rows(work, 2, odd, bits, length, tag, full, single, 0)
                high = full
                full = blank
                span = length
            passed = 0
            for idx in range(span):
                row = work[2, idx]
                term = row
                raw = mask(bits, row, tag)
                support = meet(raw, avail)
                blocked = meet(support, full)
                if any_bit(blocked):
                    if tag is None and count(blocked) > 1:
                        continue
                    pivot = first(blocked)
                    if tag is not None:
                        possible = mask(neighbors, len(cols) + pivot, tag)
                        if any_bit(xor(blocked, meet(possible, blocked))):
                            continue
                    outside = xor(full, blocked)
                    best = 100000
                    for place in range(1, cols[pivot, 0] + 1):
                        other = cols[pivot, place]
                        if positions[other] >= 0:
                            continue
                        flipped = mask(bits, other, tag)
                        if tag is None:
                            if any_bit(meet(flipped, outside)):
                                continue
                        elif any_bit(meet(xor(raw, flipped), full)):
                            continue
                        if not labels[row, other]:
                            continue
                        candidate = meet(xor(raw, flipped), avail)
                        price = count(candidate) + 3 * count(meet(candidate, once if denom == 2 else high))
                        if price < best:
                            best, term, support = price, labels[row, other], candidate
                    if term == row:
                        continue
                terms[total] = term
                total += 1
                if total > remaining * denom:
                    stats[3 + 2 * (denom - 2)] += 1
                    return -1, record(output, offset, terms, weights, total, denom, 1, -1, 0)
                if denom == 2:
                    full = join(full, meet(once, support))
                else:
                    full = join(full, meet(high, support))
                    high = join(high, meet(once, support))
                once = join(once, support)
                work[2, passed] = row
                passed += 1
            span = passed
            if (turn & 1) and total == remaining * denom:
                written = lift(terms, weights, total, output, offset, positions, bits, cols, labels, full, tag, denom)
                if written > offset:
                    stats[4 + 2 * (denom - 2)] += 1
                    return -1, written
        if denom * remaining - total <= params[0] and any_bit(triple):
            chosen = -1
            peak = 0
            for word in range(len(triple)):
                candidates = triple[word]
                while candidates:
                    bit = 64 * word + np.int64(trailing_zeros(candidates))
                    candidates &= candidates - np.uint64(1)
                    hits = 0
                    for idx in range(1, cols[bit, 0] + 1):
                        hits += positions[cols[bit, idx]] >= 0
                    if hits > peak:
                        peak = hits
                        chosen = bit
            if chosen >= 0:
                return -2 - chosen, offset
    return choose(
        rows,
        cols,
        bits,
        neighbors,
        odd,
        positions,
        length,
        workspace,
        tag,
        avail,
        single,
        dual,
        triple,
        params,
        remaining,
    ), offset


@njit(cache=True, _nrt=False)
def clear_neighbor(rows, cols, positions, labels, pivot, marks, allowed, center):
    """An even check through qubit pivot that forms a pair term with center and whose other qubits are unmarked or
    marked `allowed`; -1 if there is none."""
    for place in range(1, cols[pivot, 0] + 1):
        other = cols[pivot, place]
        if positions[other] >= 0 or not labels[center, other]:
            continue
        valid = True
        for idx in range(1, rows[other, 0] + 1):
            bit = rows[other, idx]
            if bit != pivot and marks[bit] and marks[bit] != allowed:
                valid = False
                break
        if valid:
            return other
    return -1


@njit(cache=True, _nrt=False)
def sparse(stage, state, odd, positions, length, remaining, workspace, output, offset):
    """decide for other mask widths, with per-qubit marks instead of masks.

    The odd checks with disjoint free parts are packed first; then each odd check that meets the packing in one
    qubit is replaced by a pair term through that qubit. CLOSE_PACK is written when there are more terms than the
    budget, and a CLOSE_LP as in lift when there are exactly as many. Otherwise returns the odd check with the
    cheapest free qubits, or, when the packing is at most one term short, -2 - q for a qubit q at which no pair
    term was found.
    """
    roots, order, rows, cols, gcols, top, weight, labels, bits, neighbors = stage
    work, terms, weights, costs, marks = workspace
    chosen = odd[0]
    best = 1 << 50
    total = 0
    end = 0
    missed = 0
    for idx in range(length):
        row = odd[idx]
        cost = 0
        blocked = 0
        pivot = -1
        base = end
        for place in range(1, rows[row, 0] + 1):
            bit = rows[row, place]
            if state[bit]:
                continue
            cost += max(5, 100 - 7 * cols[bit, 0])
            if marks[bit]:
                blocked += 1
                pivot = bit
            costs[end] = bit
            end += 1
        if cost < best:
            best, chosen = cost, row
        if blocked == 0:
            for pos in range(base, end):
                marks[costs[pos]] = row + 1
            terms[total] = row
            total += 1
            if total > remaining:
                break
        else:
            if blocked == 1:
                work[0, missed] = row
                work[1, missed] = pivot
                missed += 1
            end = base
    direct = total
    split = -1
    if total <= remaining and length >= remaining:
        for idx in range(missed):
            row = work[0, idx]
            pivot = work[1, idx]
            conflict = False
            for slot in range(1, rows[row, 0] + 1):
                bit = rows[row, slot]
                if bit != pivot and marks[bit]:
                    conflict = True
                    break
            if conflict:
                continue
            other = clear_neighbor(rows, cols, positions, labels, pivot, marks, -1, row)
            if other < 0:
                split = pivot
                continue
            for source in (np.int64(row), other):
                for slot in range(1, rows[source, 0] + 1):
                    bit = rows[source, slot]
                    if not state[bit] and not marks[bit]:
                        marks[bit] = len(rows) + 1
                        costs[end] = bit
                        end += 1
            terms[total] = labels[row, other]
            total += 1
            if total > remaining:
                break
    result = chosen
    if total > remaining:
        output[offset] = 0x20
        offset = put(output, offset + 1, total)
        for pos in range(total):
            offset = put(output, offset, terms[pos])
        result = -1
    elif total == remaining:
        for idx in range(direct):
            center = terms[idx]
            extra = 0
            valid = True
            for slot in range(1, rows[center, 0] + 1):
                bit = rows[center, slot]
                if state[bit]:
                    continue
                other = clear_neighbor(rows, cols, positions, labels, bit, marks, center + 1, center)
                if other < 0:
                    valid = False
                    break
                terms[total + extra] = labels[center, other]
                extra += 1
            if valid:
                offset = record(output, offset, terms, weights, total, 1, extra + 1, center, extra)
                result = -1
                break
    if result >= 0 and split >= 0 and total >= remaining - 1:
        result = -2 - split
    for pos in range(end):
        marks[costs[pos]] = 0
    return result, offset


@njit(cache=True, _nrt=False)
def decide(stage, free, state, odd, positions, length, remaining, workspace, params, output, offset, stats):
    """Closure or branching decision at an open node; see the module docstring."""
    if len(free) == 3:
        return compact(stage, free, odd, positions, length, remaining, workspace, params, output, offset, stats, (1,))
    if len(free) == 4:
        return compact(stage, free, odd, positions, length, remaining, workspace, params, output, offset, stats, None)
    if len(free) == 8:
        return compact(stage, free, odd, positions, length, remaining, workspace, params, output, offset, stats, True)
    return sparse(stage, state, odd, positions, length, remaining, workspace, output, offset)
