"""Greedy packing closures on qubit bit masks of any width, used by the hand-off search of multiwalk.

compact collects odd checks, replacing a check that meets qubits already used up by its sum with an even check
through such a qubit (a pair extra check), so that each free qubit is covered at most D times. It writes CLOSE_PACK
or CLOSE_LP when there are more than D times the remaining budget of terms, and otherwise returns a qubit to branch
on. When the packing reaches the budget exactly, raise_one and write_lp try to gain the missing unit of weight.
"""

import numpy as np
from numba import njit, literally
from numba.cpython.unsafe.numbers import trailing_zeros
from ..multiwalk import put, population
from . import vec512


@njit(cache=True, _nrt=False)
def write_lp(stream, pos, seq, count, denom, weights, extra, boost, clean):
    """Write the packing seq[:count] (and the extra terms after it) as CLOSE_PACK or CLOSE_LP.

    CLOSE_PACK is written when D = denom = 1, there are no extra terms and the terms are known to be distinct
    (`clean`). Otherwise the terms seq[:count] get weight extra + 1, the extra terms weight 1, the weight of `boost`
    is lowered by extra - 1, repeated terms are merged, and D = denom * (extra + 1).
    """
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


@njit(cache=True, _nrt=False)
def raise_one(columns, pairs, loc_odd, masks, reverse, full, seq, count, seen):
    """Find a check `row` of the packing seq[:count] whose full qubits can all be covered by pair terms row + other,
    where other is an even check through the qubit with no full qubit outside row.

    Appends these pair terms after seq[:count] and returns (their number, row), or (0, -1) if there is no such check.
    """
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
                    if len(full) == 8:
                        busy = np.uint64(vec512.blocks(masks, row, other, full))
                    else:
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


@njit(cache=True)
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
    """Greedy packing at a node with the odd checks odd[:amount] and budget = W - w.

    Each free qubit may be covered up to D = denom times. An odd check that meets a qubit already covered D times is
    replaced by its sum with an even check through that qubit (pairs[row, other]) if the sum meets no full qubit;
    with `grow`, the pair with the least overlap is chosen, and D is raised by one when the packing at D comes within
    `grow` terms of D * budget. Returns (end position, -1) after writing a closure. Otherwise returns (pos, conflict),
    where conflict is a qubit at which an odd check could not be placed, or -1 if the packing is more than `strategy`
    terms short.
    """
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
