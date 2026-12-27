"""Packing closure for components of at most 448 qubits (seven 64-bit mask words, stored in eight-word rows), used by
the hand-off search of multiwalk.

seven collects odd checks and sums of an odd check with an even check that shares a qubit (pair extra checks), first
with disjoint free parts (D = 1) and then covering each free qubit at most twice (D = 2). It writes CLOSE_PACK or
CLOSE_LP when there are more than D times the budget of them, and otherwise returns a qubit to branch on.
"""

import numpy as np
from numba import njit
from numba.cpython.unsafe.numbers import trailing_zeros
from . import vec512
from ..multiwalk import population
from .greedy_pack import write_lp


@njit(cache=True, _nrt=False)
def raise_one(columns, pairs, loc_odd, masks, reverse, full, seq, count, seen):
    """greedy_pack.raise_one for seven-word masks."""
    for cursor in range(count):
        row = seq[cursor]
        if row >= len(pairs) or seen[row]:
            continue
        seen[row] = 1
        extra = 0
        failed = False
        for word in range(7):
            bits = masks[row, word] & full[word]
            while bits:
                col = reverse[word * 64 + trailing_zeros(bits)]
                choices = np.uint64(0)
                if columns[col, 0] == 5:
                    for slot in range(1, 6):
                        adj = columns[col, slot]
                        valid = (loc_odd[adj] < 0) & (not vec512.blocks(masks, row, adj, full))
                        choices |= np.uint64(valid) << slot
                else:
                    for slot in range(1, columns[col, 0] + 1):
                        adj = columns[col, slot]
                        valid = (loc_odd[adj] < 0) & (not vec512.blocks(masks, row, adj, full))
                        choices |= np.uint64(valid) << slot
                while choices:
                    adj = columns[col, trailing_zeros(choices)]
                    if pairs[row, adj] >= 0:
                        seq[count + extra] = pairs[row, adj]
                        extra += 1
                        bits &= ~masks[adj, word]
                        break
                    choices &= choices - np.uint64(1)
                if not choices:
                    failed = True
                    break
            if failed:
                break
        if extra and not failed:
            return extra, row
    return 0, -1


@njit(inline="always")
def rank_rows(odd, amount, masks, free, layers, ranked):
    """Sort the odd checks into `ranked` by the number of their free qubits that lie in another odd check (0, 1, 2,
    3, 4, more). Leaves the free qubits of the odd checks in layers[2] and those in two or more in layers[3]."""
    for part in range(8):
        layers[2, part] = layers[3, part] = 0
    for cursor in range(amount):
        vec512.accumulate(masks, odd[cursor], layers)
    for part in range(8):
        layers[2, part] &= free[part]
        layers[3, part] &= free[part]
    zero = first = second = third = fourth = np.uint64(0)
    for cursor in range(amount):
        row = odd[cursor]
        cost = 0
        for part in range(7):
            cost += population(masks[row, part] & layers[3, part])
        mark = np.uint64(1) << cursor
        zero |= mark * np.uint64(cost == 0)
        first |= mark * np.uint64(cost <= 1)
        second |= mark * np.uint64(cost <= 2)
        third |= mark * np.uint64(cost <= 3)
        fourth |= mark * np.uint64(cost <= 4)
    used = np.uint64(0)
    at = 0
    for layer in (zero, first, second, third, fourth, (np.uint64(1) << amount) - np.uint64(1)):
        bits = layer ^ used
        used = layer
        while bits:
            ranked[at] = odd[trailing_zeros(bits)]
            bits &= bits - np.uint64(1)
            at += 1


@njit(cache=True, _nrt=False)
def price(row, other, masks, free, layers, denom):
    """Cost of the pair term row + other: its free qubits, plus 9 for each in an odd check and, for D = 2, 3 for each
    already used once."""
    score = 0
    for part in range(7):
        raw = masks[row, part] ^ masks[other, part]
        score += population(raw & free[part]) + 9 * population(raw & layers[2, part])
        if denom == 2:
            score += 3 * population(raw & layers[1, part])
    return score


@njit(cache=True, _nrt=False)
def seven(odd, loc_odd, amount, budget, columns, pairs, masks, reverse, free, workspace, stream, pos, ranked):
    """Greedy packing with D = 1 and then D = 2 at a node with the odd checks odd[:amount] and budget = W - w.

    Returns (end position, -1) after writing a closure. Otherwise returns (pos, conflict), where conflict is the
    qubit, among those at which an odd check could not be placed, that lies in the most odd checks; conflict is -1
    if the packing is more than 3 terms short of D * budget.
    """
    layers, seq, weights, seen, paired = workspace
    rank_rows(odd, amount, masks, free, layers, ranked)
    full = layers[0]
    for part in range(7):
        full[part] = 0
        layers[1, part] = 0
    count = 0
    conflict = peak = -1
    for denom in (1, 2):
        target = denom * budget
        if denom == 2:
            for part in range(7):
                layers[1, part] = full[part]
                full[part] = 0
        for iteration in range(denom):
            for cursor in range(amount):
                row = ranked[cursor if denom == 1 else amount - 1 - cursor]
                used = len(pairs)
                words = vec512.occupied(masks, row, layers)
                if words:
                    word = trailing_zeros(words)
                    bits = full[word] & masks[row, word]
                    hit = word * 64 + trailing_zeros(bits)
                    col = reverse[hit]
                    multiple = (words & (words - np.uint64(1))) | (bits & (bits - np.uint64(1)))
                    impossible = np.uint64(0)
                    if multiple:
                        for part in range(7):
                            impossible |= full[part] & masks[row, part] & ~paired[col, part]
                    if not impossible:
                        candidates = np.uint64(0)
                        if columns[col, 0] == 5:
                            for slot in range(1, 6):
                                other = columns[col, slot]
                                valid = (loc_odd[other] < 0) & (not vec512.clash(masks, row, other, layers))
                                candidates |= np.uint64(valid) << slot
                        else:
                            for slot in range(1, columns[col, 0] + 1):
                                other = columns[col, slot]
                                valid = (loc_odd[other] < 0) & (not vec512.clash(masks, row, other, layers))
                                candidates |= np.uint64(valid) << slot
                        best = -1
                        while candidates:
                            slot = trailing_zeros(candidates)
                            candidates &= candidates - np.uint64(1)
                            other = columns[col, slot]
                            if pairs[row, other] < 0:
                                continue
                            if used == len(pairs):
                                used = other
                                continue
                            if best < 0:
                                best = price(row, used, masks, free, layers, denom)
                            score = price(row, other, masks, free, layers, denom)
                            if score < best:
                                best = score
                                used = other
                    if used == len(pairs):
                        if iteration == denom - 1 and columns[col, 0] > peak:
                            value = 0
                            for slot in range(1, columns[col, 0] + 1):
                                value += loc_odd[columns[col, slot]] >= 0
                            if value > peak:
                                peak = value
                                conflict = col
                        continue
                seq[count] = row if used == len(pairs) else pairs[row, used]
                count += 1
                if count > target:
                    return write_lp(stream, pos, seq, count, denom, weights, 0, -1, True), -1
                vec512.take(masks, row, used, layers, free, denom == 2)
        if count == target:
            for idx in range(amount):
                seen[odd[idx]] = 0
            extra, boost = raise_one(columns, pairs, loc_odd, masks, reverse, full, seq, count, seen)
            if extra:
                return write_lp(stream, pos, seq, count, denom, weights, extra, boost, False), -1
        if count < target - 3:
            return pos, -1
    return pos, conflict
