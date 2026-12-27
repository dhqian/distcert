"""Short extra checks for stepped. synthesize() looks for vectors of weight at most `keep` in the span of the checks
that meet one component, by elimination in random column orders and sums of two or three reduced rows, closes the
set under the component's symmetries, and returns each vector with its support in the component and the rows that
sum to it."""

import numpy as np
from numba import njit
from .greedy_pack import population


@njit(cache=True)
def eliminate(rows, size, order, keep, output, used):
    count = len(rows)
    words = rows.copy()
    for stage in range(count):
        for index in range(stage, size):
            pivot = order[index]
            mark = np.uint64(1) << (pivot & 63)
            found = -1
            for loc in range(stage, count):
                if words[loc, pivot >> 6] & mark:
                    found = loc
                    break
            if found >= 0:
                break
        if found < 0:
            return used
        order[stage], order[index] = order[index], order[stage]
        for part in range(3):
            words[stage, part], words[found, part] = words[found, part], words[stage, part]
        for loc in range(count):
            if loc != stage and words[loc, pivot >> 6] & mark:
                for part in range(3):
                    words[loc, part] ^= words[stage, part]
    for first in range(count):
        for second in range(first):
            bits0 = words[first, 0] ^ words[second, 0]
            bits1 = words[first, 1] ^ words[second, 1]
            bits2 = words[first, 2] ^ words[second, 2]
            for third in range(second + 1):
                left, mid, right = bits0, bits1, bits2
                if third < second:
                    left ^= words[third, 0]
                    mid ^= words[third, 1]
                    right ^= words[third, 2]
                weight = population(left) + population(mid) + population(right)
                if weight > keep:
                    continue
                known = False
                for index in range(used):
                    if left == output[index, 0] and mid == output[index, 1] and right == output[index, 2]:
                        known = True
                        break
                if not known:
                    output[used, 0], output[used, 1], output[used, 2] = left, mid, right
                    used += 1
                    if used == len(output):
                        return used
    return used


def synthesize(columns, group, masks, keep, passes, perms):
    rows = np.unique(np.concatenate([columns[col, 1 : columns[col, 0] + 1] for col in group]))
    if len(rows) >= len(group):
        return []
    table = masks[rows, :3].copy()
    output = np.empty((len(rows) * 8, 3), np.uint64)
    used = len(rows)
    output[:used] = table
    rng = np.random.default_rng(17)
    for repeat in range(passes):
        if used == len(output):
            break
        used = eliminate(table, len(group), rng.permutation(len(group)), keep, output, used)
    basis = {}
    for index, entry in enumerate(table):
        bits = int.from_bytes(entry.tobytes(), "little")
        choice = 1 << index
        while bits:
            lead = bits.bit_length()
            if lead not in basis:
                basis[lead] = bits, choice
                break
            raw, add = basis[lead]
            bits ^= raw
            choice ^= add
    records = []
    samples = sorted(
        (int.from_bytes(entry.tobytes(), "little") for entry in output[len(rows) : used]), key=int.bit_count
    )
    known = set(samples)
    for selected in samples:
        bits = selected
        indices = []
        while bits:
            indices.append((bits & -bits).bit_length() - 1)
            bits &= bits - 1
        for perm in perms:
            image = sum(perm[idx] for idx in indices)
            if image not in known and len(samples) < len(output):
                samples.append(image)
                known.add(image)
    for selected in sorted(known, key=int.bit_count)[: len(rows) * 3]:
        bits = selected
        choice = 0
        while bits:
            if bits.bit_length() not in basis:
                break
            raw, add = basis[bits.bit_length()]
            bits ^= raw
            choice ^= add
        if bits:
            continue
        support = [col for idx, col in enumerate(group) if selected >> idx & 1]
        witness = [row for idx, row in enumerate(rows) if choice >> idx & 1]
        entry = np.frombuffer(selected.to_bytes(24, "little"), np.uint64)
        records.append((support, witness, entry))
    return sorted(records, key=lambda item: (len(item[0]), len(item[1])))
