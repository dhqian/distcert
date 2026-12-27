"""Packing closure on components of at most 192 qubits stored in four-word rows, used by multiwalk. triple() collects
odd checks, sums of an odd check with an even check (pair extra checks) and odd extra checks so that each free qubit
is covered at most D = 2 or 3 times, writes CLOSE_PACK or CLOSE_LP when there are enough of them, and otherwise
returns a qubit to branch on."""

from numba import njit
from numba.cpython.unsafe.numbers import trailing_zeros
import numpy as np
from .pack_records import write_lp
from .greedy_pack import bucket, population
from . import vec256


@njit(cache=True, _nrt=False)
def raise_one(columns, pairs, loc_odd, masks, reverse, full, seq, count, seen):
    for cursor in range(count):
        row = seq[cursor]
        if row >= len(pairs) or seen[row]:
            continue
        seen[row] = 1
        extra = 0
        failed = False
        for word in range(3):
            bits = masks[row, word] & full[word]
            while bits:
                col = reverse[word * 64 + trailing_zeros(bits)]
                choices = np.uint64(0)
                for slot in range(1, columns[col, 0] + 1):
                    adj = columns[col, slot]
                    valid = (loc_odd[adj] < 0) & (not vec256.blocks(masks, row, adj, full))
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
def rank_pressure(odd, amount, masks, ranked, layers, free):
    for part in range(3):
        layers[0, part] &= free[part]
        layers[2, part] &= free[part]
    first = second = third = fourth = fifth = np.uint64(0)
    for cursor in range(amount):
        row = odd[cursor]
        cost = 0
        for part in range(3):
            raw = masks[row, part]
            cost += population(raw & layers[2, part]) + 2 * population(raw & layers[0, part])
        mark = np.uint64(1) << cursor
        first |= mark * np.uint64(cost <= 3)
        second |= mark * np.uint64(cost <= 5)
        third |= mark * np.uint64(cost <= 7)
        fourth |= mark * np.uint64(cost <= 9)
        fifth |= mark * np.uint64(cost <= 12)
    at = 0
    used = np.uint64(0)
    for tier in (first, second, third, fourth, fifth, (np.uint64(1) << amount) - np.uint64(1)):
        bits = tier ^ used
        used = tier
        while bits:
            ranked[at] = odd[trailing_zeros(bits)]
            bits &= bits - np.uint64(1)
            at += 1


@njit(cache=True, _nrt=False)
def triple(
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
    strategy,
    grow,
    ranked,
    extra_rows,
    inside,
    options,
):
    layers, seq, weights, seen, paired = workspace
    full = layers[0]
    for part in range(4):
        layers[0, part] = layers[1, part] = layers[2, part] = 0
    if amount < 64:
        for cursor in range(amount):
            vec256.accumulate(masks, odd[cursor], layers)
        rank_pressure(odd, amount, masks, ranked, layers, free)
        for part in range(4):
            layers[4, part] = layers[1, part] & free[part]
            layers[5, part] = layers[2, part]
            layers[0, part] = layers[1, part] = layers[2, part] = 0
    else:
        for cursor in range(amount):
            ranked[cursor] = odd[cursor]
    count = 0
    conflict = peak = -1
    for denom in (2, 3):
        if denom == 3:
            if amount < 64:
                bucket(odd, amount, masks, ranked, full[0], full[1], full[2], True)
            else:
                for cursor in range(amount):
                    ranked[cursor] = odd[amount - cursor - 1]
            for part in range(4):
                layers[2, part] = full[part]
                full[part] = 0
        target = denom * budget
        kept = 0
        for iteration in range(2):
            for cursor in range(kept if iteration else amount):
                row = ranked[cursor]
                label = row
                other = len(pairs)
                words = vec256.occupied(masks, row, layers)
                if words:
                    word = trailing_zeros(words)
                    bits = full[word] & masks[row, word]
                    col = reverse[word * 64 + trailing_zeros(bits)]
                    single = ((words & (words - np.uint64(1))) | (bits & (bits - np.uint64(1)))) == 0
                    blocked = np.uint64(0)
                    if not single:
                        for part in range(3):
                            blocked |= full[part] & masks[row, part] & ~paired[col, part]
                    if not blocked:
                        choices = np.uint64(0)
                        for slot in range(1, columns[col, 0] + 1):
                            adj = columns[col, slot]
                            available = (loc_odd[adj] < 0) & (not vec256.clash(masks, row, adj, layers))
                            choices |= np.uint64(available) << slot
                        best = 1 << 30
                        while choices:
                            adj = columns[col, trailing_zeros(choices)]
                            choices &= choices - np.uint64(1)
                            if pairs[row, adj] < 0:
                                continue
                            if not choices and best == 1 << 30:
                                other = adj
                                break
                            score = 0
                            for part in range(3):
                                raw = masks[row, part] ^ masks[adj, part]
                                score += population(raw & free[part]) + 3 * population(raw & layers[denom - 1, part])
                            if score < best:
                                best, other = score, adj
                    if other == len(pairs):
                        value = 8 * int(single)
                        if value + columns[col, 0] > peak:
                            for slot in range(1, columns[col, 0] + 1):
                                value += loc_odd[columns[col, slot]] >= 0
                            if value > peak:
                                peak, conflict = value, col
                        continue
                    label = pairs[row, other]
                if not iteration:
                    ranked[kept] = row
                    kept += 1
                seq[count] = label
                count += 1
                if count > target:
                    return write_lp(stream, pos, seq, count, denom, weights, 0, -1, True), -1
                vec256.take(masks, row, other, layers, free, denom == 3)
        if count == target:
            for idx in range(amount):
                seen[odd[idx]] = 0
            extra, boost = raise_one(columns, pairs, loc_odd, masks, reverse, full, seq, count, seen)
            if extra:
                return write_lp(stream, pos, seq, count, denom, weights, extra, boost, False), -1
        if len(extra_rows) and 0 <= target - count < options[denom - 1]:
            for idx in range(len(extra_rows)):
                hit = np.uint64(0)
                for word in range(3):
                    hit |= extra_rows[idx, word] & full[word]
                if hit:
                    continue
                ones = 0
                for word in range(3):
                    ones += population(extra_rows[idx, word] & inside[word])
                if not ones & 1:
                    continue
                seq[count] = extra_rows[idx, 3]
                count += 1
                if count > target:
                    return write_lp(stream, pos, seq, count, denom, weights, 0, -1, True), -1
                for word in range(3):
                    raw = extra_rows[idx, word] & free[word]
                    full[word] |= layers[denom - 1, word] & raw
                    layers[2, word] |= layers[1, word] & raw
                    layers[1, word] |= raw
                if count == target:
                    for slot in range(amount):
                        seen[odd[slot]] = 0
                    extra, boost = raise_one(columns, pairs, loc_odd, masks, reverse, full, seq, count, seen)
                    if extra:
                        return write_lp(stream, pos, seq, count, denom, weights, extra, boost, False), -1
        if count < target - grow:
            break
    return pos, -1 if count < target - strategy else conflict
