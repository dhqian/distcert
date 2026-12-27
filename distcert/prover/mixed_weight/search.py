"""Numba kernel of the mixed_weight tree search. walk() searches the subtree of one orbit group depth first, keeping the
odd checks of the node in a swap list, and writes CLOSE_STAB (including the equality case), CLOSE_PACK, CLOSE_LP,
SPLIT_QUBIT and SPLIT_CHECK records into the output buffer. It stops when the subtree is done, when the output chunk
is full, or at a node with zero syndrome, which the caller tests against the stabilizer space."""

import numpy as np
from numba import njit
from .packing import attempt, put, pack_record


@njit(inline="always")
def fix(free, fixed, bit):
    fixed[bit] ^= 1
    free[bit >> 6] ^= np.uint64(1) << (bit & 63)


@njit(inline="always")
def toggle(columns, bit, odd, parity, number):
    for index in range(1, columns[bit, 0] + 1):
        check = columns[bit, index]
        pos = parity[check]
        if pos < 0:
            odd[number] = check
            parity[check] = number
            number += 1
        else:
            number -= 1
            last = odd[number]
            odd[pos] = last
            parity[last] = pos
            parity[check] = -1
    return number


@njit(inline="always")
def choose(odd, number, rows, fixed, columns, parity, config, paths, prices):
    best = 1 << 50
    selected = odd[0]
    for pos in range(number):
        check = odd[pos]
        price = 0
        for index in range(1, rows[check, 0] + 1):
            bit = rows[check, index]
            if fixed[bit]:
                continue
            price += prices[check, index]
            if config[3]:
                discount = config[3] + (config[15] if columns[bit, 0] > 3 else 0)
                for slot in range(1, columns[bit, 0] + 1):
                    if columns[bit, slot] != check and parity[columns[bit, slot]] >= 0:
                        price += discount
        if paths.size > 1:
            for index in range(number):
                if index != pos:
                    price += paths[check, odd[index]]
        if price < best:
            best, selected = price, check
    return selected


@njit(cache=True, _nrt=False)
def walk(
    data, stabilizers, active, counters, work, stack, limit, output, state, compact, config, stats, paths, shell, prices
):
    rows, columns, masks, pairs = data
    stabilizer_cols, thresholds, order = stabilizers
    odd, parity, free, fixed = active
    hits, chosen_bits = counters
    children, next_pos, support, cache = stack
    depth, number, weight = state[0], state[1], state[2]
    cursor = 0
    status = 0
    while depth >= 0:
        if cursor >= 262144:
            break
        index = next_pos[depth]
        if index > 0:
            last = children[depth, index]
            if last >= 0:
                weight -= 1
                number = toggle(columns, last, odd, parity, number)
                chosen_bits[last] = 0
                for slot in range(1, stabilizer_cols[last, 0] + 1):
                    hits[stabilizer_cols[last, slot]] -= 1
        if index >= children[depth, 0]:
            for slot in range(1, index + 1):
                bit = children[depth, slot]
                if bit >= 0:
                    fix(free, fixed, bit)
            depth -= 1
            continue
        index += 1
        next_pos[depth] = index
        bit = children[depth, index]
        stab = -1
        if bit >= 0:
            fix(free, fixed, bit)
            number = toggle(columns, bit, odd, parity, number)
            support[weight] = bit
            weight += 1
            chosen_bits[bit] = 1
            for slot in range(1, stabilizer_cols[bit, 0] + 1):
                row = stabilizer_cols[bit, slot]
                hits[row] += 1
                delta = 2 * hits[row] - thresholds[row, 0]
                if delta > 0 or (delta == 0 and chosen_bits[thresholds[row, 1]] == 0):
                    stab = row
        stats[0] += 1
        if number == 0:
            status = 2
            break
        if weight == limit:
            stats[5] += 1
            continue
        if stab >= 0:
            output[cursor] = 36
            output[cursor + 1] = 1
            cursor = put(output, cursor + 2, stab)
            stats[6] += 1
            continue
        budget = limit - weight
        if bit == -2:
            cursor = pack_record(output, cursor, cache[depth], budget + 1)
            stats[22] += 1
            continue
        if number >= budget - max(config[0], config[9]):
            end, branch, filled, reason = attempt(
                data, active, work, number, budget, output, cursor, compact, config, shell
            )
            if end != cursor:
                stats[reason] += 1
                cursor = end
                continue
        else:
            filled, branch = 0, -1
        depth += 1
        next_pos[depth] = 0
        if branch >= 0 and filled >= budget - config[0]:
            output[cursor] = 18
            cursor = put(output, cursor + 1, order[branch])
            children[depth, 0] = 2
            children[depth, 1] = branch
            children[depth, 2] = -1
            if reason == 22:
                children[depth, 2] = -2
                for pos in range(budget + 1):
                    cache[depth, pos] = work[1][pos]
            stats[7] += 1
        else:
            check = choose(odd, number, rows, fixed, columns, parity, config, paths, prices)
            output[cursor] = 16
            cursor = put(output, cursor + 1, check)
            total = 0
            for slot in range(1, rows[check, 0] + 1):
                candidate = rows[check, slot]
                if fixed[candidate] == 0:
                    total += 1
                    children[depth, total] = candidate
            children[depth, 0] = total
            stats[8 + min(10, max(-2, budget - number)) + 2] += 1
    if depth < 0:
        status = 1
    state[0], state[1], state[2] = depth, number, weight
    return cursor, status
