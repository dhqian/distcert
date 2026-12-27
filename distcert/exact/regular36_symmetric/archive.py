"""Class terms for the packing closures of the regular36_symmetric search.

extend rewrites the certificate header to layout 5. It declares one class row per qubit, a class term for each orbit
representative, and many class terms of class 1 built from sums of a check with neighbouring checks. Each orbit
subtree is then placed in a class context by a SPLIT_CLASS whose other children close at once (Tree.shells), so that
these terms can be used in it. atlas looks for a packing of odd checks and such terms at a node, or a fractional
packing in which the terms have weight 1/2, and record writes the CLOSE_PACK or CLOSE_LP record.
"""

import numpy as np
from numba.extending import register_jitable
from numba import njit
from .geometry import encode
from .decision import low

WORDS = 12


@njit(cache=True, no_cfunc_wrapper=True)
def patterns(selected):
    limits = np.zeros(1024, np.int32)
    values = np.zeros((1024, 32), np.int32)
    slots = np.full(32, -1, np.int32)
    for offset in range(len(selected)):
        slots[selected[offset]] = offset
    for key in range(1024):
        base = key >> 5
        variable = key & 31
        sequence = 0
        complement = 0
        while True:
            index = slots[base ^ sequence ^ complement]
            if index >= 0:
                values[key, limits[key]] = index
                limits[key] += 1
            sequence = (sequence - variable) & variable
            if not sequence:
                break
            complement ^= variable & (variable - 1)
    return limits, values


@njit(cache=True, no_cfunc_wrapper=True)
def assemble(rows, cols):
    neighbors = np.zeros((len(rows), 6, 2), np.int32)
    masks = np.zeros((len(rows) * 204, WORDS), np.uint64)
    pairs = np.zeros_like(neighbors)
    start = len(rows) * 192
    for row in range(len(rows)):
        for vertex in rows[row]:
            masks[start + row, vertex // 64] |= np.uint64(1) << np.uint64(vertex % 64)
    ptr = start + len(rows)
    for row in range(len(rows)):
        for pos in range(6):
            slot = 0
            for other in cols[rows[row, pos]]:
                if other != row:
                    neighbors[row, pos, slot] = other
                    if other < row:
                        pairs[row, pos, slot] = ptr
                        for block in range(WORDS):
                            masks[ptr, block] = masks[start + row, block] ^ masks[start + other, block]
                        ptr += 1
                    slot += 1
        for skip in range(6):
            for code in range(32):
                variant = (row * 6 + skip) * 32 + code
                pattern = code
                for pos in range(6):
                    if pos == skip:
                        continue
                    other = neighbors[row, pos, pattern & 1]
                    pattern >>= 1
                    for vertex in rows[other]:
                        if vertex != rows[row, pos]:
                            masks[variant, vertex // 64] ^= np.uint64(1) << np.uint64(vertex % 64)
                vertex = rows[row, skip]
                masks[variant, vertex // 64] ^= np.uint64(1) << np.uint64(vertex % 64)
    for row in range(len(rows)):
        for pos in range(6):
            for slot in range(2):
                other = neighbors[row, pos, slot]
                if other > row:
                    for peer in range(6):
                        if rows[other, peer] == rows[row, pos]:
                            for idx in range(2):
                                if neighbors[other, peer, idx] == row:
                                    pairs[row, pos, slot] = pairs[other, peer, idx]
    return neighbors, masks[:ptr], pairs


@njit(cache=True, no_cfunc_wrapper=True)
def encode_terms(masks, order):
    body = np.zeros(56 * len(masks), np.uint8)
    ptr = 0
    for index in range(len(masks)):
        body[ptr] = 1
        length = ptr + 1
        ptr += 2
        for block in range(masks.shape[1]):
            live = masks[index, block]
            if block == 0:
                live ^= np.uint64(1)
            while live:
                value = order[block * 64 + low(live)]
                live &= live - np.uint64(1)
                body[length] += 1
                if value >= 128:
                    body[ptr] = value | 128
                    value >>= 7
                    ptr += 1
                body[ptr] = value
                ptr += 1
    return body[:ptr]


@njit(cache=True, no_cfunc_wrapper=True)
def frequency(samples, height):
    freq = np.zeros(6 * height, np.float64)
    for sample in samples:
        for idx in range(sample[0]):
            row = sample[2 * idx + 1]
            mask = 63 ^ sample[2 * idx + 2]
            while mask:
                pos = low(mask)
                mask &= mask - 1
                freq[row * 6 + pos] += 1.0
    return freq


def extend(tree):
    rows, cols = tree.board[:2]
    roots = len(tree.parts)
    if len(cols) > WORDS * 64 or 27 * 204 * len(rows) + roots > 2**22:
        return False
    if any(part.min() != idx for idx, part in enumerate(tree.parts)):
        return False
    neighbors, full, pairs = assemble(rows, cols)
    freq = frequency(tree.samples, len(rows))
    selected = np.argsort(-freq, kind="stable")
    pattern = np.array([code for code in range(16) if code.bit_count() % 2 == 0])
    codes = np.concatenate((pattern, 31 - pattern))
    groups = (selected[:, None] * 32 + codes).ravel()
    slots = np.empty(len(freq), np.int32)
    slots[selected] = np.arange(len(freq)) * len(codes)
    pairs -= len(rows) * 193 - len(groups)
    masks = np.vstack((full[groups], full[len(rows) * 193 :], full[len(rows) * 192 : len(rows) * 193]))
    tree.archive = neighbors, masks, pairs, slots, *patterns(codes)
    masks = masks[: -len(rows)]
    base = len(rows) + len(tree.bank[-1])
    tree.options[18:22] = [2, 4, 3, 2]
    tree.options[22] = base + roots
    tree.options[[24, 25, 27]] = [2, 5, 3 if roots <= 2 else 4]
    tree.options[28] = 2
    tree.options[29:31] = [22 if roots <= 2 else 90, 6]
    tree.options[[4, 9, 11]] = [1, 1, 1]
    if roots > 2:
        tree.options[[2, 4, 5, 9, 11, 21]] = [160, 5, 10, 3, 2, 4]
    body = bytearray(tree.head[9:-4])
    body.extend(encode([len(cols)]))
    for vertex in tree.order:
        body.extend(encode([1, vertex]))
    body.extend(encode([roots + len(masks)]))
    for idx in range(roots):
        body.extend(encode([idx + 1, 1, tree.order[idx]]))
    body.extend(encode_terms(masks, tree.order).tobytes())
    body.extend(bytes(2))
    tree.head = tree.head[:5] + len(body).to_bytes(4, "little") + bytes(body)
    tree.shells = [
        (
            b"\x14" + b"".join(encode([16, base + prev]) for prev in range(idx)),
            encode([16, base + idx]) * (len(cols) - idx - 1),
        )
        for idx in range(roots)
    ]
    return True


@register_jitable(cache=True, _nrt=False, no_cfunc_wrapper=True)
def atlas(gap, active, count, free, archive, work, options, stats):
    neighbors, masks, pairs, slots, limits, values = archive
    choices, output, loads, occupied, live, once, pack, added = work
    loads.fill(0)
    repair = False
    for idx in range(count):
        row = active[idx]
        if loads[row]:
            if gap > options[28]:
                return 0
            repair = True
        loads[row] = 64
        mask = free[row]
        for pos in range(6):
            step = (mask >> pos) & 1
            loads[neighbors[row, pos, 0]] += step
            loads[neighbors[row, pos, 1]] += step
    if repair:
        added.fill(np.uint64(0))
        for idx in range(count):
            row = active[idx]
            if loads[row] <= 64:
                continue
            taken = False
            mask = free[row]
            while mask:
                pos = low(mask)
                mask &= mask - 1
                for slot in range(2):
                    other = neighbors[row, pos, slot]
                    if loads[other] < 64:
                        continue
                    for prev in range(idx + 1, count):
                        if active[prev] == other:
                            break
                    else:
                        continue
                    donor = neighbors[row, pos, 1 - slot]
                    if loads[donor] != 2 or taken:
                        return 0
                    term = pairs[row, pos, 1 - slot]
                    for block in range(WORDS):
                        present = masks[len(masks) - len(loads) + donor, block] & live[block]
                        if present & added[block]:
                            return 0
                        added[block] |= present
                    pack[idx] = term
                    taken = True
            if not taken:
                return 0
    stats[2, gap // 2] += 1
    possible = 0
    for idx in range(count):
        row = active[idx]
        required = 0
        optional = 0
        for pos in range(6):
            allowance = (free[row] >> pos) & 1
            required |= int(loads[neighbors[row, pos, 0]] > allowance) << pos
            optional |= int(loads[neighbors[row, pos, 1]] <= allowance) << pos
        bad = required & ~optional
        skips = 63 ^ free[row]
        if bad:
            if (bad & free[row]) or (bad & (bad - 1)):
                continue
            skips = bad
        while skips:
            skip = low(skips)
            skips &= skips - 1
            below = (1 << skip) - 1
            pattern = (required & below) | ((required >> 1) & ~below)
            either = ((optional & below) | ((optional >> 1) & ~below)) & ~pattern
            key = (pattern << 5) | either
            if limits[key]:
                choices[possible] = (slots[row * 6 + skip] << 10) | key
                possible += 1
    if not possible:
        return 0
    retries = options[20] if gap == 2 else options[21]
    if possible * 2 <= gap:
        retries = 0
    half = options[23 + gap // 2]
    for turn in range(retries + half):
        scale = 1 + int(turn >= retries)
        target = gap * scale
        taken = 0
        occupied.fill(np.uint64(0))
        if repair:
            for block in range(WORDS):
                occupied[block] = added[block]
        if scale > 1:
            once.fill(np.uint64(0))
        index = turn % possible
        for offset in range(possible):
            code = choices[index]
            index += 1
            if index == possible:
                index = 0
            variable = code & 31
            base = code >> 10
            key = (code & 1023) | (((turn * 13) & variable) << 5)
            use = 0
            for slot in range(limits[key]):
                candidate = base + values[key, slot]
                clash = np.uint64(0)
                for block in range(WORDS):
                    clash |= occupied[block] & masks[candidate, block]
                if not clash:
                    output[taken] = candidate
                    taken += 1
                    if taken > target:
                        stats[scale + 2, gap // 2] += 1
                        if repair:
                            stats[11, gap // 2] += 1
                            return scale + 4
                        return scale
                    if scale > 1:
                        for block in range(WORDS):
                            touched = masks[candidate, block] & live[block]
                            occupied[block] |= once[block] & touched
                            once[block] |= touched
                        use += 1
                        if use >= options[27]:
                            break
                    else:
                        for block in range(WORDS):
                            occupied[block] |= masks[candidate, block] & live[block]
                        if variable != 31:
                            break
    return 0


@register_jitable(cache=True, _nrt=False, no_cfunc_wrapper=True)
def record(data, ptr, active, count, work, gap, remap, options, scale):
    selected = work[1]
    repair = scale > 4
    scale = scale & 3
    half = int(scale > 1)
    need = count + gap * scale + 1
    data[ptr] = 32 + half
    data[ptr + 1] = scale
    data[ptr + 1 + half] = need
    ptr += 2 + half
    for idx in range(need):
        value = remap[active[idx]] if idx < count else selected[idx - count] + options[22]
        if repair and idx < count and work[2][active[idx]] > 64:
            value = work[6][idx] + options[22]
        while value >= 128:
            data[ptr] = value | 128
            ptr += 1
            value >>= 7
        data[ptr] = value
        ptr += 1
        if half:
            data[ptr] = scale if idx < count else 1
            ptr += 1
    return ptr
