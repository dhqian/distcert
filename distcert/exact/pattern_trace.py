"""Proof search on the pattern of pattern_continuation, written as a trace of (record, index) pairs.

The pattern is a small check matrix whose qubits lie in three checks each. archive builds the library of terms: the
checks, the sums of a check and a neighbouring check across one of its qubits, and the sums of a check and one neighbour
at every qubit but one. run walks the tree of one level from a root qubit and writes a trace that pattern_continuation
translates into every copy of the pattern: branches on an odd check or a qubit, and closures by packing or fractional
packing of terms chosen by fill_pack and rescue. verify can check each packing again before it is written.
"""

import numpy as np
from numba.extending import register_jitable
from numba import njit
from .binary import low, pop, one


WORDS = 12


@njit(cache=True, no_cfunc_wrapper=True)
def prepare(rows, cols):
    width = rows.shape[1]
    size = len(rows)
    neighbors = np.empty((size, width, 2), np.int32)
    relation = np.zeros((len(cols), size), np.int32)
    positions = np.zeros_like(cols)
    value = np.empty_like(rows)
    near = np.zeros((size, size), np.int32)
    cross = np.zeros((size, size), np.int32)
    paths = np.zeros((size, size), np.int64)
    for row in range(size):
        for pos in range(width):
            col = rows[row, pos]
            index = 0
            for slot in range(3):
                other = cols[col, slot]
                if other == row:
                    relation[col, row] = 1 << slot
                    positions[col, slot] = 1 << pos
                    value[row, pos] = slot
                else:
                    neighbors[row, pos, index] = other
                    index += 1
                    cross[row, other] |= 1 << pos
                    for target in rows[other]:
                        if col == target:
                            continue
                        for dest in cols[target]:
                            if dest != other:
                                near[row, dest] |= 1 << pos
                                paths[row, dest] += 1 << (6 * pos)
    return neighbors, relation, positions, near, cross, paths


@njit(cache=True, no_cfunc_wrapper=True)
def archive(rows, neighbors, cap):
    width = rows.shape[1]
    stride = 1 << (width - 1)
    atoms = len(rows) * width
    source = np.full((len(rows) + 2 * atoms + atoms * stride, width), -1, np.int32)
    masks = np.zeros((len(source), WORDS), np.uint64)
    for row in range(len(rows)):
        source[row, 0] = row
        for col in rows[row]:
            masks[row, col >> 6] ^= one << np.uint64(col % 64)
    for row in range(len(rows)):
        for skip in range(width):
            atom = row * width + skip
            for second in range(2):
                offset = len(rows) + atom * 2 + second
                other = neighbors[row, skip, second]
                source[offset, 0] = row
                source[offset, 1] = other
                for block in range(WORDS):
                    masks[offset, block] = masks[row, block] ^ masks[other, block]
            for code in range(min(cap, stride)):
                offset = len(rows) + 2 * atoms + atom * stride + code
                pattern = (code * 29) & (stride - 1)
                if code & 1:
                    pattern = ((code - 1) * 29) ^ (stride - 1)
                source[offset, 0] = row
                index = 1
                for pos in range(width):
                    if pos != skip:
                        source[offset, index] = neighbors[row, pos, pattern & 1]
                        index += 1
                        pattern >>= 1
                for other in source[offset]:
                    for block in range(WORDS):
                        masks[offset, block] ^= masks[other, block]
    return source, masks


@njit(cache=True, inline="always")
def flip(col, cols, positions, free, live):
    live[col >> 6] ^= one << np.uint64(col % 64)
    for index in range(3):
        free[cols[col, index]] ^= positions[col, index]


@njit(cache=True, inline="always")
def overlap(masks, term, blocked):
    joint = np.uint64(0)
    for block in range(WORDS):
        joint |= masks[term, block] & blocked[block]
    return joint != 0


@register_jitable(cache=True, no_cfunc_wrapper=True)
def rescue(gap, active, count, free, rows, cols, tables, library, live, work, options, stat, memory):
    neighbors, relation, positions, near, cross, paths = tables
    masks, limit = library
    loads, occupied, once, extra, candidates, pack, bad = work
    shifts, union, partners, which, donation, amount, used, dual, payments, weights = memory
    partners.fill(-1)
    width = rows.shape[1]
    stride = 1 << (width - 1)
    base = len(rows) + len(rows) * width * 2
    for idx in range(count):
        row = active[idx]
        mask = free[row]
        while mask:
            pos = low(mask)
            mask &= mask - 1
            col = rows[row, pos]
            partners[col] = -1
            if pack[idx] != row:
                continue
            bits = 0
            for slot in range(2):
                donor = neighbors[row, pos, slot]
                if (
                    loads[donor] > 1 + int(options[27] > 0)
                    or not limit[len(rows) * width + 2 * (row * width + pos) + slot]
                ):
                    continue
                occupied[col >> 6] ^= one << np.uint64(col % 64)
                fail = overlap(masks, donor, occupied)
                occupied[col >> 6] ^= one << np.uint64(col % 64)
                if not fail or (options[27] and loads[donor] == 2):
                    bits |= 1 << slot
            if bits:
                partners[col] = (idx << 6) | (pos << 2) | bits
    if gap and options[21] == 1:
        for idx in range(count):
            if pack[idx] >= len(rows):
                return 0
    possible = 0
    for idx in range(count):
        row = active[idx]
        skip = ((1 << width) - 1) ^ free[row]
        reject = 0
        for pos in range(width):
            if loads[neighbors[row, pos, 0]] >= 64 or loads[neighbors[row, pos, 1]] >= 64:
                reject |= 1 << pos
        if reject:
            if reject & (reject - 1) or not skip & reject:
                continue
            skip = reject
        while skip:
            pos = low(skip)
            skip &= skip - 1
            atom = row * width + pos
            start = base + atom * stride
            for candidate in range(start, start + limit[atom]):
                size = 0
                for word in range(WORDS):
                    present = masks[candidate, word] & live[word]
                    union[possible, word] = present
                    joint = occupied[word] & present
                    while joint:
                        spot = word * 64 + low(joint)
                        if partners[spot] < 0 or size >= options[20]:
                            size = -1
                            break
                        shifts[possible, size] = partners[spot]
                        size += 1
                        joint &= joint - one
                    if size < 0:
                        break
                if size < 0:
                    continue
                flags = np.uint64(0)
                slot = 0
                while slot < size:
                    info = shifts[possible, slot]
                    other = info >> 6
                    if flags & (one << np.uint64(other)):
                        break
                    flags |= one << np.uint64(other)
                    place = (info >> 2) & 15
                    vertex = rows[active[other], place]
                    union[possible, vertex >> 6] ^= one << np.uint64(vertex % 64)
                    choices = info & 3
                    chain = -1
                    while choices:
                        index = low(choices)
                        donor = neighbors[active[other], place, index]
                        if not overlap(masks, donor, union[possible]):
                            if loads[donor] == 1:
                                break
                            if size < options[27] and size < 6:
                                for added in rows[donor]:
                                    if added != vertex and partners[added] >= 0:
                                        chain = partners[added]
                                        backup = index
                                        break
                        choices &= choices - 1
                    if not choices:
                        if chain < 0:
                            break
                        index = backup
                        donor = neighbors[active[other], place, index]
                        shifts[possible, size] = chain
                        size += 1
                    for block in range(WORDS):
                        union[possible, block] |= masks[donor, block] & live[block]
                    union[possible, vertex >> 6] ^= one << np.uint64(vertex % 64)
                    which[possible, slot] = other
                    donation[possible, slot] = len(rows) + 2 * (active[other] * width + place) + index
                    slot += 1
                else:
                    if options[27] and overlap(union, possible, occupied):
                        continue
                    if not gap:
                        for slot in range(size):
                            pack[which[possible, slot]] = donation[possible, slot]
                        pack[count] = candidate
                        return 1
                    candidates[possible] = candidate
                    amount[possible] = size
                    dual[possible] = flags
                    possible += 1
    if possible <= gap:
        return 0
    split = -1
    for trial in range(options[22] + options[23] + options[30]):
        scale = 1 + int(trial >= options[22]) + int(trial >= options[22] + options[23])
        used.fill(0)
        once.fill(np.uint64(0))
        extra.fill(np.uint64(0))
        rejected = np.uint64(0)
        moved = np.uint64(0)
        middle = np.uint64(0)
        if scale == 3:
            bad[:WORDS].fill(0)
        taken = 0
        start = (trial * 17) % possible
        for tier in range(1 + int(options[24] > 0)):
            index = start
            for offset in range(possible):
                current = index
                index += 1
                if index == possible:
                    index = 0
                if options[24] and tier != int(amount[current] >= options[24]):
                    continue
                flags = dual[current]
                if rejected & flags:
                    continue
                if overlap(union, current, extra):
                    if options[29] and split < 0 and taken == gap * scale and scale >= options[29]:
                        collisions = 0
                        point = -1
                        for word in range(WORDS):
                            touch = union[current, word] & extra[word]
                            if touch:
                                point = word * 64 + low(touch)
                                collisions += pop(touch)
                        if collisions == 1:
                            split = point
                    continue
                for block in range(WORDS):
                    new = union[current, block]
                    if scale == 1:
                        extra[block] |= new
                    elif scale == 2:
                        extra[block] |= new & once[block]
                        once[block] |= new
                    else:
                        extra[block] |= new & bad[block]
                        bad[block] |= new & once[block]
                        once[block] |= new
                if scale == 1:
                    rejected |= flags
                elif scale == 2:
                    rejected |= flags & moved
                    moved |= flags
                else:
                    rejected |= flags & middle
                    middle |= flags & moved
                    moved |= flags
                for slot in range(amount[current]):
                    other = which[current, slot]
                    payments[other, used[other]] = donation[current, slot]
                    used[other] += 1
                pack[count + taken] = candidates[current]
                taken += 1
                if taken > gap * scale:
                    length = count + taken
                    if scale == 3:
                        for idx in range(count, length):
                            weights[idx] = 1
                        for idx in range(count):
                            weights[idx] = 3 - used[idx]
                            label = length
                            for slot in range(used[idx]):
                                term = payments[idx, slot]
                                if not weights[idx]:
                                    weights[idx] = 1
                                    pack[idx] = term
                                    continue
                                if pack[idx] == term:
                                    weights[idx] += 1
                                    continue
                                for prev in range(label, length):
                                    if term == pack[prev]:
                                        weights[prev] += 1
                                        break
                                else:
                                    weights[length] = 1
                                    pack[length] = term
                                    length += 1
                        return length + 102
                    for idx in range(count):
                        weights[idx] = scale
                        if used[idx]:
                            term = payments[idx, 0]
                            if scale == 1 or (used[idx] == 2 and term == payments[idx, 1]):
                                pack[idx] = term
                            else:
                                weights[idx] = 1
                                pack[length] = term
                                length += 1
                                if used[idx] == 2:
                                    pack[idx] = payments[idx, 1]
                    for idx in range(count, length):
                        weights[idx] = 1
                    return 1 if scale == 1 else length + 2
    return -split - 2 if split >= 0 else 0


@register_jitable(cache=True, no_cfunc_wrapper=True)
def fill_pack(gap, active, count, free, rows, cols, tables, library, live, work, options, stat, memory):
    neighbors, relation, positions, near, cross, paths = tables
    masks, limit = library
    loads, occupied, once, extra, candidates, pack, bad = work
    width = rows.shape[1]
    stride = 1 << (width - 1)
    base = len(rows) + len(rows) * width * 2
    loads.fill(0)
    occupied.fill(np.uint64(0))
    hit = -1
    length = 0
    for idx in range(count):
        row = active[idx]
        conflicts = 0
        for prev in range(idx):
            conflicts |= cross[row, active[prev]]
        conflicts &= free[row]
        if conflicts:
            hit = rows[row, low(conflicts)]
            length += pop(np.uint64(conflicts))
        loads[row] = 64
        mask = free[row]
        while mask:
            pos = low(mask)
            mask &= mask - 1
            loads[neighbors[row, pos, 0]] += 1
            loads[neighbors[row, pos, 1]] += 1
        for block in range(WORDS):
            occupied[block] |= masks[row, block] & live[block]
        pack[idx] = row
    if length and gap > 0 and not options[21]:
        return -1
    if gap < 0:
        budget = count + gap
        if length < -gap:
            used = 0
            for idx in range(count):
                row = active[idx]
                for prev in range(used):
                    if free[row] & cross[row, pack[prev]]:
                        break
                else:
                    pack[used] = row
                    used += 1
                    if used > budget:
                        return 1
    if length:
        if options[0]:
            failures = 0
            for idx in range(count):
                row = active[idx]
                joint = 0
                for prev in range(idx):
                    joint |= cross[row, active[prev]]
                joint &= free[row]
                while joint:
                    pos = low(joint)
                    joint &= joint - 1
                    left = neighbors[row, pos, 0]
                    right = neighbors[row, pos, 1]
                    donor = right if loads[left] >= 64 else left
                    if loads[donor] != 2 or loads[row] >= 128:
                        failures += 1
                        continue
                    term = len(rows) + 2 * (row * width + pos) + int(donor == right)
                    if not limit[len(rows) * width + term - len(rows)]:
                        failures += 1
                        continue
                    col = rows[row, pos]
                    block = col >> 6
                    bit = one << np.uint64(col % 64)
                    occupied[block] ^= bit
                    fail = overlap(masks, donor, occupied)
                    occupied[block] ^= bit
                    if fail:
                        failures += 1
                        continue
                    for word in range(WORDS):
                        occupied[word] |= masks[donor, word] & live[word]
                    pack[idx] = term
                    loads[row] = 128
            if failures:
                return -hit - 2 if gap <= options[25] else -1
        else:
            return -hit - 2 if gap <= options[25] else -1
    if gap < 0:
        return 1
    possible = 0
    for idx in range(count):
        row = active[idx]
        skip = ((1 << width) - 1) ^ free[row]
        reject = 0
        for pos in range(width):
            if loads[neighbors[row, pos, 0]] >= 64 or loads[neighbors[row, pos, 1]] >= 64:
                reject |= 1 << pos
        if reject:
            if reject & (reject - 1) or not skip & reject:
                continue
            skip = reject
        while skip:
            pos = low(skip)
            skip &= skip - 1
            atom = row * width + pos
            start = base + atom * stride
            for candidate in range(start, start + limit[atom]):
                if overlap(masks, candidate, occupied):
                    continue
                if not gap:
                    pack[count] = candidate
                    return 1
                candidates[possible] = candidate
                possible += 1
    if gap and possible > gap:
        stat[8] += 1
        for trial in range(options[1] + options[2]):
            scale = 1 + int(trial >= options[1])
            taken = 0
            extra.fill(np.uint64(0))
            once.fill(np.uint64(0))
            index = (trial * 13) % possible
            for offset in range(possible):
                candidate = candidates[index]
                index += 1
                if index == possible:
                    index = 0
                if not overlap(masks, candidate, extra):
                    pack[count + taken] = candidate
                    taken += 1
                    if taken > gap * scale:
                        return scale
                    for block in range(WORDS):
                        new = masks[candidate, block] & live[block]
                        if scale == 1:
                            extra[block] |= new
                        else:
                            extra[block] |= new & once[block]
                            once[block] |= new
    if options[20] and gap <= options[26]:
        stat[5] += 1
        result = rescue(gap, active, count, free, rows, cols, tables, library, live, work, options, stat, memory)
        if result < 0:
            stat[9] += 1
            return result
        if result:
            stat[6 + int(result > 1)] += 1
            return result
    return -hit - 2 if hit >= 0 and gap <= options[25] else -1


@register_jitable(cache=True, no_cfunc_wrapper=True)
def future(active, count, free, rows, tables, options, library, live, work, gap):
    neighbors, relation, positions, near, cross, paths = tables
    masks, limit = library
    loads, occupied, once, extra, candidates, pack, bad = work
    width = rows.shape[1]
    stride = 1 << (width - 1)
    base = len(rows) + len(rows) * width * 2
    best = 1 << 30
    pick = -1
    for block in range(WORDS):
        occupied[block] = 0
    for idx in range(count):
        row = active[idx]
        for block in range(WORDS):
            occupied[block] |= masks[row, block] & live[block]
    for idx in range(count):
        row = active[idx]
        mask = free[row]
        price = options[7] * idx
        direct = 0
        for prev in range(count):
            direct |= cross[row, active[prev]]
        for block in range(WORDS):
            once[block] = occupied[block] & ~masks[row, block]
        possible = 0
        for other in range(count):
            if idx == other:
                continue
            center = active[other]
            skip = ((1 << width) - 1) ^ free[center]
            while skip:
                pos = low(skip)
                skip &= skip - 1
                atom = center * width + pos
                start = base + atom * stride
                for candidate in range(start, start + limit[atom]):
                    if not overlap(masks, candidate, once):
                        candidates[possible] = candidate
                        possible += 1
        while mask:
            pos = low(mask)
            mask &= mask - 1
            price += options[3]
            if (direct >> pos) & 1:
                price += options[4]
                continue
            col = rows[row, pos]
            left = neighbors[row, pos, 0]
            right = neighbors[row, pos, 1]
            collisions = 0
            for block in range(WORDS):
                new = (masks[left, block] | masks[right, block]) & live[block]
                collisions += pop(once[block] & new)
                extra[block] = new
            extra[col >> 6] ^= one << np.uint64(col % 64)
            price += options[5] * int(collisions > 0) + options[6] * collisions
            survivors = 0
            for which in range(possible):
                if not overlap(masks, candidates[which], extra):
                    survivors += 1
                    if survivors >= options[10]:
                        break
            if options[18]:
                for center in (left, right):
                    start = base + center * width * stride
                    for slot in range(width):
                        if rows[center, slot] == col:
                            atom = center * width + slot
                            for candidate in range(start + slot * stride, start + slot * stride + limit[atom]):
                                if not overlap(masks, candidate, once) and not overlap(masks, candidate, extra):
                                    survivors += 1
            price += options[9] * max(0, options[10] - survivors) + options[17] * int(survivors == 0)
        if price < best:
            best = price
            pick = row
    return pick


@register_jitable(cache=True, no_cfunc_wrapper=True)
def choose(active, count, free, rows, tables, options, limit):
    neighbors, relation, positions, near, cross, paths = tables
    best = 1 << 30
    pick = -1
    for idx in range(count):
        row = active[idx]
        close = 0
        direct = 0
        multi = 0
        for prev in range(count):
            other = active[prev]
            close |= near[row, other]
            direct |= cross[row, other]
            multi += paths[row, other]
        mask = free[row]
        price = (
            options[3] * pop(np.uint64(mask))
            + options[4] * pop(np.uint64(mask & direct))
            + options[5] * pop(np.uint64(mask & close))
            + options[7] * idx
        )
        if options[9]:
            cold = ((1 << rows.shape[1]) - 1) ^ mask
            capacity = 0
            while cold:
                pos = low(cold)
                cold &= cold - 1
                capacity = max(capacity, limit[row * rows.shape[1] + pos])
            price += options[9] * min(capacity, options[10])
        while mask:
            pos = low(mask)
            mask &= mask - 1
            price += options[6] * ((multi >> (6 * pos)) & 63)
        if price < best:
            pick = row
            best = price
    return pick


@register_jitable(cache=True, no_cfunc_wrapper=True)
def verify(pack, total, count, result, path, weight, live, work, masks, weights, budget):
    marked, once, twice = work[1:4]
    marked.fill(np.uint64(0))
    once.fill(np.uint64(0))
    twice.fill(np.uint64(0))
    third = work[-1]
    third[:WORDS].fill(0)
    for idx in range(weight):
        col = path[idx]
        marked[col >> 6] |= one << np.uint64(col % 64)
    overall = 0
    for idx in range(total):
        term = pack[idx]
        parity = np.uint64(0)
        size = weights[idx] if result > 2 else 1 + int(result == 2 and idx < count)
        overall += size
        for other in range(idx):
            if pack[other] == term:
                return False
        for block in range(WORDS):
            mask = masks[term, block]
            parity ^= mask & marked[block]
            free = mask & live[block]
            if result > 100:
                for step in range(size):
                    if free & third[block]:
                        return False
                    third[block] |= twice[block] & free
                    twice[block] |= once[block] & free
                    once[block] |= free
                continue
            elif result == 1 or size == 2:
                if free & once[block]:
                    return False
                twice[block] |= free
            else:
                if free & twice[block]:
                    return False
                twice[block] |= once[block] & free
            once[block] |= free
        if not pop(parity) & 1:
            return False
    return overall > budget * (1 + int(result > 1) + int(result > 100))


@njit(cache=True, _nrt=False, nogil=True, no_cfunc_wrapper=True)
def run(target, trace, root, rows, cols, tables, library, options, work, stack, stats, memory):
    active, degree, branch, step, path, free, live, conflict, chain, amount = stack
    positions = tables[2]
    relation = tables[1]
    ptr = 0
    level = degree[-1]
    if not level:
        branch[0] = -1
        step[0] = 1
    pack = work[5]
    while ptr < len(trace) - 256:
        mode = branch[level]
        if not step[level]:
            if not level:
                return ptr
            if mode == -2:
                branch[level] = -3
                count = degree[level]
                child = level
            else:
                mask = conflict[level]
                while mask:
                    flip(rows[mode, low(mask)], cols, positions, free, live)
                    mask &= mask - 1
                for idx in range(amount[level]):
                    flip(chain[level, idx], cols, positions, free, live)
                level -= 1
                continue
        else:
            if mode < 0:
                col = root if not level else chain[level, amount[level] - 1]
                step[level] = 0
            else:
                pos = low(step[level])
                step[level] &= step[level] - 1
                col = rows[mode, pos]
            flip(col, cols, positions, free, live)
            path[level] = col
            child = level + 1
            count = 0
            incoming = 7
            for idx in range(degree[level]):
                row = active[level, idx]
                bit = relation[col, row]
                active[child, count] = row
                count += bit == 0
                incoming ^= bit
            while incoming:
                active[child, count] = cols[col, low(incoming)]
                count += 1
                incoming &= incoming - 1
            if not count:
                return -child
            if child == target:
                continue
            degree[child] = count
            level = child
            amount[level] = 0
        budget = target - child
        gap = budget - count
        stat = stats[gap // 2 + 16]
        stat[0] += 1
        result = -1
        if gap <= options[8]:
            result = fill_pack(
                gap, active[child], count, free, rows, cols, tables, library, live, work, options, stat, memory
            )
        if result > 0:
            stat[min(2, result)] += 1
            trace[ptr] = 32 if result == 1 else 33 if result == 2 else 34 + int(result > 100)
            total = budget + 1 if result == 1 else count + result * gap + 1
            if result > 2:
                total = result - 2 - 100 * int(result > 100)
            stat[10] += int(result > 100)
            if options[28] and not verify(
                pack, total, count, result, path, child, live, work, library[0], memory[-1], budget
            ):
                return -3000
            trace[ptr + 1] = total
            ptr += 2
            for idx in range(total):
                trace[ptr] = pack[idx]
                ptr += 1
            if result == 2:
                trace[ptr] = count
                ptr += 1
            if result > 2:
                for idx in range(total):
                    trace[ptr] = memory[-1][idx]
                    ptr += 1
            for idx in range(amount[child]):
                flip(chain[child, idx], cols, positions, free, live)
            level -= 1
            continue
        if result < -1:
            stat[3] += 1
            branch[child] = -2
            chain[child, amount[child]] = -result - 2
            amount[child] += 1
            step[child] = 1
            trace[ptr] = 18
            trace[ptr + 1] = -result - 2
        else:
            stat[4] += 1
            if options[16] and options[16] <= gap <= options[19]:
                selected = future(active[child], count, free, rows, tables, options, library, live, work, gap)
            else:
                selected = choose(active[child], count, free, rows, tables, options, library[1])
            trace[ptr] = 16
            trace[ptr + 1] = selected
            branch[child] = selected
            step[child] = free[selected]
            conflict[child] = free[selected]
        ptr += 2
    degree[-1] = level
    return ptr + len(trace)


def buffers(rows, cols, tables, target, excluded):
    depth = target + 2
    height, width = rows.shape
    scratch = np.empty((3, WORDS), np.uint64)
    work = (
        np.zeros(height, np.int32),
        *scratch,
        np.empty(depth * 3 * width * 128, np.int32),
        np.empty(depth * 4, np.int32),
        np.empty(depth * 4, np.uint64),
    )
    free = np.full(height, (1 << width) - 1, np.int32)
    live = np.full(WORDS, np.uint64(-1 & ((1 << 64) - 1)), np.uint64)
    for col in excluded:
        free[cols[col]] ^= tables[2][col]
        live[col >> 6] ^= one << np.uint64(col % 64)
    active = np.zeros((depth, 3 * depth), np.int32)
    state = np.zeros((6, depth), np.int32)
    stack = (active, *state[:4], free, live, state[4], np.empty((depth, len(cols)), np.int32), state[5])
    nbuf = depth * 3 * width * 64
    terms = np.empty((3, nbuf, 6), np.int32)
    memory = (
        terms[0],
        np.empty((nbuf, WORDS), np.uint64),
        np.empty(len(cols), np.int32),
        terms[1],
        terms[2],
        np.empty(nbuf, np.int32),
        np.empty(depth * 3, np.int32),
        np.empty(nbuf, np.uint64),
        np.empty((depth * 3, 3), np.int32),
        np.empty(depth * 4, np.int32),
    )
    return work, stack, memory


def allocate(rows, cols, local, orbit, params, cap):
    height, width = rows.shape
    atoms = height * width
    limit = np.ones(3 * atoms, np.int32)
    limit[:atoms] = cap
    if params[11] > 0:
        weight = np.zeros(len(cols), np.float64)
        weight[local] = np.power(params[12] * 0.01, np.arange(len(local)))
        initial = weight.copy()
        for idx in range(params[13]):
            signal = weight[rows].sum(1)
            weight = initial + (params[14] * 0.01 / (3 * width)) * signal[cols].sum(1)
        score = np.maximum(1e-16, weight[rows].ravel()) ** (params[15] * 0.01)
        ranks = np.ravel(score[:, None] / (np.arange(cap) + 0.8))
        choice = np.argsort(-ranks)[: params[11]]
        limit[:atoms] = np.bincount(choice // cap, minlength=atoms)
    return limit
