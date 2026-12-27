"""Shell checks for codes whose rows all have the same weight and whose qubits lie on three rows, used by packing,
packing_deg53 and general_tree. A shell for a row and one of its qubits is the sum of the row and, for each of its other
qubits, one further row through that qubit. build() picks `width` light shells for every row and qubit, copies them
along the symmetries and tabulates which qubits of each row a shell meets, so that extend() can add shells that are odd
at a node and disjoint from a packing; canopy() picks shells at random, and encode() writes a layout-3 header with the
shells (and optionally pair rows) as extra checks."""

import numpy as np
from numba import njit
from .front.header_fast import body
from .front.sparse.kernels import leading_zeros
from .popcount import popcount


def empty():
    return (
        np.empty((0, 6), np.int32),
        np.empty((0, 0), np.uint32),
        np.empty((0, 32), np.int32),
        np.empty(0, np.uint8),
        0,
    )


@njit(cache=True)
def canopy(rlist, clist, width):
    rows = len(rlist)
    size = rlist[0, 0]
    count = rows * width
    refs = np.zeros((count, size + 1), np.int32)
    bodies = np.zeros((count, size * size + size + 1), np.int32)
    pattern = np.zeros(len(clist), np.int8)
    np.random.seed(615)
    for center in range(rows):
        for slot in range(width):
            index = width * center + slot
            refs[index, 0] = center
            for pos in range(1, size + 1):
                bit = rlist[center, pos]
                if slot & 1:
                    neighbor = refs[index - 1, pos]
                    for location in range(1, 4):
                        other = clist[bit, location]
                        if other != center and other != neighbor:
                            refs[index, pos] = other
                else:
                    choice = np.random.randint(2)
                    for location in range(1, 4):
                        other = clist[bit, location]
                        if other != center:
                            if not choice:
                                refs[index, pos] = other
                                break
                            choice -= 1
            for row in refs[index]:
                for pos in range(1, size + 1):
                    pattern[rlist[row, pos]] ^= 1
            for row in refs[index]:
                for pos in range(1, size + 1):
                    bit = rlist[row, pos]
                    if pattern[bit]:
                        bodies[index, 0] += 1
                        bodies[index, bodies[index, 0]] = bit
                        pattern[bit] = 0
    words = np.zeros((count, (len(clist) + 63) // 64), np.uint64)
    for tag in range(count):
        for pos in range(1, bodies[tag, 0] + 1):
            bit = bodies[tag, pos]
            words[tag, bit >> 6] |= np.uint64(1) << np.uint64(bit & 63)
    return refs, words.view(np.uint32), bodies, np.empty(0, np.uint8), -width


@njit(cache=True)
def actions(rows, qubits, columns, checks, perms):
    result = np.empty((len(perms), len(rows) - 1), np.int32)
    assigned = np.full(len(rows) - 1, -1, np.int32)
    marks = np.empty(len(columns), np.int32)
    for index in range(len(perms)):
        marks[:] = -1
        for row in range(len(rows) - 1):
            for pos in range(rows[row], rows[row + 1]):
                marks[perms[index, qubits[pos]]] = row
            first = perms[index, qubits[rows[row]]]
            matched = -1
            for offset in range(columns[first], columns[first + 1]):
                other = checks[offset]
                if assigned[other] == index:
                    continue
                matched = other
                for pos in range(rows[other], rows[other + 1]):
                    if marks[qubits[pos]] != row:
                        matched = -1
                        break
                if matched >= 0:
                    break
            if matched < 0:
                return result[:index]
            assigned[matched] = index
            result[index, row] = matched
    return result


@njit(cache=True)
def spread(site, width, rows, qubits, perms, mappings, refs, supports, enabled, queue):
    queue[0] = site
    end = 1
    head = 0
    length = rows[1]
    while head < end:
        source = queue[head]
        head += 1
        for idx in range(len(mappings)):
            origin = mappings[idx, source // length]
            bit = perms[idx, qubits[source]]
            dest = rows[origin]
            while qubits[dest] != bit:
                dest += 1
            if enabled[dest]:
                continue
            enabled[dest] = enabled[source]
            queue[end] = dest
            end += 1
            for repeat in range(width):
                old = source * width + repeat
                new = dest * width + repeat
                for pos in range(length):
                    refs[new, pos] = mappings[idx, refs[old, pos]]
                supports[new, 0] = supports[old, 0]
                for pos in range(1, supports[old, 0] + 1):
                    supports[new, pos] = perms[idx, supports[old, pos]]


@njit(cache=True)
def build(rows, qubits, columns, checks, width, perms):
    sites = len(qubits)
    length_row = rows[1]
    combos = 1 << (length_row - 1)
    refs = np.zeros((sites * width, length_row), np.int32)
    blocked = np.zeros((sites, len(rows) - 1), np.uint32)
    flags = np.zeros(len(checks), np.uint32)
    for slot in range(sites):
        bit = qubits[slot]
        for pos in range(columns[bit], columns[bit + 1]):
            if checks[pos] == slot // length_row:
                flags[pos] = 1 << (slot % length_row)
    supports = np.zeros((sites * width, 64), np.int32)
    enabled = np.zeros(sites, np.uint8)
    location = np.full(len(columns), -1, np.int32)
    original = np.empty(128, np.int32)
    candidates = np.empty((combos, 2), np.uint64)
    sources = np.empty(2 * length_row + 1, np.int32)
    local = np.empty((len(sources), 2), np.uint64)
    swap = np.empty((length_row - 1, 2), np.uint64)
    penalties = np.empty(combos, np.int32)
    flip = np.zeros(combos, np.int32)
    for step in range(1, combos):
        flip[step] = 63 - leading_zeros(np.uint64(step & -step))
    mappings = actions(rows, qubits, columns, checks, perms)
    queue = np.empty(sites, np.int32)
    for site in range(sites):
        if enabled[site]:
            continue
        origin = site // length_row
        hole = qubits[site]
        sources[0] = origin
        index = 1
        for slot in range(rows[origin], rows[origin + 1]):
            if slot == site:
                continue
            bit = qubits[slot]
            stop = index + 2
            for pos in range(columns[bit], columns[bit + 1]):
                if checks[pos] != origin:
                    sources[index] = checks[pos]
                    index += 1
                    if index == stop:
                        break
        for pos in range(columns[hole], columns[hole + 1]):
            if checks[pos] != origin:
                sources[index] = checks[pos]
                index += 1
                if index == len(sources):
                    break
        count = 0
        local[:, :] = 0
        for index in range(len(sources)):
            source = sources[index]
            for idx in range(rows[source], rows[source + 1]):
                bit = qubits[idx]
                if bit == hole:
                    continue
                if location[bit] < 0:
                    location[bit] = count
                    original[count] = bit
                    count += 1
                local[index, location[bit] // 64] |= np.uint64(1) << np.uint64(location[bit] % 64)
        for idx in range(count):
            location[original[idx]] = -1
        penalties[:] = 0
        for word in range(2):
            value = local[0, word]
            avoid = value | local[-1, word] | local[-2, word]
            for idx in range(length_row - 1):
                value ^= local[2 * idx + 1, word]
                swap[idx, word] = local[2 * idx + 1, word] ^ local[2 * idx + 2, word]
            for step in range(combos):
                if step:
                    value ^= swap[flip[step], word]
                code = step ^ (step >> 1)
                candidates[code, word] = value
                penalties[code] += popcount(value) + 9 * popcount(value & avoid)
        seen0, seen1 = np.uint64(0), np.uint64(0)
        for repeat in range(width):
            best = 10000
            chosen = -1
            for code in range(combos):
                cost = penalties[code]
                if cost >= best:
                    continue
                if repeat:
                    cost += 2 * (popcount(candidates[code, 0] & seen0) + popcount(candidates[code, 1] & seen1))
                if cost >= best:
                    continue
                valid = True
                for idx in range(length_row - 1):
                    value = sources[2 * idx + 1 + ((code >> idx) & 1)]
                    for prev in range(idx):
                        if value == sources[2 * prev + 1 + ((code >> prev) & 1)]:
                            valid = False
                if valid:
                    best, chosen = cost, code
            if chosen < 0:
                break
            penalties[chosen] = 10000
            enabled[site] |= 1 << repeat
            shell = site * width + repeat
            refs[shell, 0] = origin
            for idx in range(length_row - 1):
                refs[shell, idx + 1] = sources[2 * idx + 1 + ((chosen >> idx) & 1)]
            seen0 |= candidates[chosen, 0]
            seen1 |= candidates[chosen, 1]
            length = 0
            for word in range(2):
                bits = candidates[chosen, word]
                while bits:
                    offset = 63 - leading_zeros(bits)
                    bits ^= np.uint64(1) << np.uint64(offset)
                    length += 1
                    supports[shell, length] = original[64 * word + offset]
            supports[shell, 0] = length
        if enabled[site] != (1 << width) - 1:
            return refs, blocked, supports, enabled, 0
        spread(site, width, rows, qubits, perms, mappings, refs, supports, enabled, queue)
    for site in range(sites):
        for repeat in range(width):
            shell = site * width + repeat
            for pos in range(1, supports[shell, 0] + 1):
                bit = supports[shell, pos]
                for idx in range(columns[bit], columns[bit + 1]):
                    blocked[site, checks[idx]] |= flags[idx] << (8 * repeat)
    if not np.all(enabled == (1 << width) - 1):
        return refs, blocked, supports, enabled, 0
    return refs, blocked, supports, enabled, width


def encode(order, syms, count, refs, pair_rows=None):
    ptr = np.arange(len(refs) + 1, dtype=np.int64) * refs.shape[1]
    perms = np.array(syms, np.int64).reshape(len(syms), len(order))
    indices = refs.flatten()
    if pair_rows is not None:
        ptr = np.concatenate((ptr, ptr[-1] + np.arange(1, len(pair_rows) + 1, dtype=np.int64) * 2))
        indices = np.concatenate((indices, pair_rows.flatten()))
    payload = body(len(order), count, order, ptr, indices, perms).tobytes() + b"\x00"
    return b"FDLB\x03" + len(payload).to_bytes(4, "little") + payload


def warm():
    rows = np.arange(0, 19, 6)
    qubits = np.tile(np.arange(6), 3)
    columns = np.arange(0, 19, 3)
    checks = np.tile(np.arange(3), 6)
    refs = build(rows, qubits, columns, checks, 2, np.arange(6).reshape(1, 6))[0]
    encode(np.arange(6), [], 3, refs)


@njit(cache=True)
def extend(odd, size, budget, free, sigma, rings, extra, used, state):
    refs, blocked, supports, enabled, width = rings
    needed = budget - size + 1
    found = 0
    for idx in range(size):
        if size - idx + found < needed:
            break
        row = odd[idx]
        added = False
        for slot in range(refs.shape[1]):
            if free[row] & (1 << slot):
                continue
            site = row * refs.shape[1] + slot
            occupied = 0
            for other in range(size):
                neighbor = odd[other]
                occupied |= blocked[site, neighbor] & (free[neighbor] * 0x010101)
            for offset in range(width):
                if occupied & (255 << (8 * offset)):
                    continue
                shell = site * width + offset
                parity = 1
                for pos in range(1, refs.shape[1]):
                    parity ^= sigma[refs[shell, pos]]
                if not parity:
                    continue
                clash = False
                if found:
                    for pos in range(1, supports[shell, 0] + 1):
                        if used[supports[shell, pos]] and not state[supports[shell, pos]]:
                            clash = True
                            break
                if clash:
                    continue
                extra[found] = shell
                found += 1
                added = True
                if found < needed:
                    for pos in range(1, supports[shell, 0] + 1):
                        used[supports[shell, pos]] = 1
                break
            if added:
                break
        if found == needed:
            break
    for idx in range(min(found, needed - 1)):
        shell = extra[idx]
        for pos in range(1, supports[shell, 0] + 1):
            used[supports[shell, pos]] = 0
    return found == needed
