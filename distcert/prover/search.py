"""Numba kernels of the packing tree search (packing.run). advance() walks the tree of one level depth first, one
root child per orbit group, and writes the records into a byte buffer: nodes are closed by CLOSE_STAB, CLOSE_TAIL,
CLOSE_PACK or CLOSE_LP over odd checks, pairwise extra checks and shell checks, and are otherwise split by
SPLIT_QUBIT or SPLIT_CHECK. It returns when the level is done, when the buffer is nearly full (the state kept in mem
lets the call resume), or at a node with zero syndrome, which the caller tests against the stabilizer space."""

import numpy as np
from numba import njit
from ..common.bitops import trailing_zeros
from .conflict_graph import population
from .front.sparse.kernels import leading_zeros


@njit(cache=True, inline="always")
def put(buf, offset, value):
    number = np.int64(value)
    while number >= 128:
        buf[offset] = number | 128
        number >>= 7
        offset += 1
    buf[offset] = number
    return offset + 1


@njit(cache=True, inline="always")
def toggle(qubit, clist, syndrome, positions, active):
    for index in range(1, clist[qubit, 0] + 1):
        row = clist[qubit, index]
        slot = positions[row]
        if slot < 0:
            syndrome[active] = row
            positions[row] = active
            active += 1
        else:
            active -= 1
            last = syndrome[active]
            syndrome[slot] = last
            positions[last] = slot
            positions[row] = -1
    return active


@njit(cache=True, inline="always")
def tail(row, budget, rlist, free, lookup, fingerprints, value):
    mask = len(lookup) - 1
    for pos in range(1, rlist[row, 0] + 1):
        qubit = rlist[row, pos]
        if free[qubit]:
            other = value ^ fingerprints[qubit]
            if other == 0:
                return False
            if budget > 1:
                slot = np.int64(other) & mask
                while lookup[slot] != 0:
                    if lookup[slot] == other:
                        return False
                    slot = (slot + 1) & mask
    return True


@njit(cache=True)
def weights(rlist, clist, glist, params):
    costs = np.zeros((len(clist), 2), np.int32)
    blocked = np.zeros(len(clist), np.int32)
    totals = np.zeros(len(rlist), np.int32)
    if params[7]:
        for row in range(len(glist)):
            if glist[row, 0] == 1:
                blocked[glist[row, 1]] += 1
            if glist[row, 0] == 2:
                blocked[glist[row, 2]] += 1
    for bit in range(len(clist)):
        degree = clist[bit, 0]
        costs[bit, 0] = 960 // max(1, degree * degree)
        costs[bit, 1] = costs[bit, 0] * (100 - params[7]) // 100
        for pos in range(1, degree + 1):
            totals[clist[bit, pos]] += costs[bit, int(blocked[bit] > 0)]
    return totals, costs, blocked


@njit(cache=True, inline="always")
def adjust(bit, delta, clist, totals):
    for pos in range(1, clist[bit, 0] + 1):
        totals[clist[bit, pos]] += delta


@njit(cache=True)
def refresh(bit, direction, stabs, glist, counts, inside, free, clist, totals, costs, marked):
    for pos in range(1, stabs[bit, 0] + 1):
        row = stabs[bit, pos]
        length = glist[row, 0]
        lead = glist[row, 1]
        threshold = 2 * counts[row] + 2 - length - inside[lead]
        previous = threshold - direction * (2 - int(bit == lead))
        if min(previous, threshold) > 0 or max(previous, threshold) < 0:
            continue
        for index in range(1, length + 1):
            other = glist[row, index]
            if not free[other]:
                continue
            tie = int(other == lead)
            change = int(threshold >= tie) - int(previous >= tie)
            old = marked[other]
            marked[other] = old + change
            if (old > 0) != (old + change > 0):
                adjust(other, change * (costs[other, 1] - costs[other, 0]), clist, totals)


@njit(cache=True)
def choose(
    rlist, clist, free, syndrome, active, positions, paths, params, glist, stabs, counts, inside, totals, costs, pair
):
    best = -1
    least = 1 << 40
    for index in range(active):
        row = syndrome[index]
        score = totals[row] if params[10] else 0
        stop = 0 if params[10] and (not params[1] or params[10] > 1) else rlist[row, 0]
        for pos in range(1, stop + 1):
            qubit = rlist[row, pos]
            if free[qubit]:
                degree = clist[qubit, 0]
                price = 0 if params[10] else costs[qubit, 0]
                if params[7] and not params[10]:
                    for slot in range(1, stabs[qubit, 0] + 1):
                        stab = stabs[qubit, slot]
                        lead = glist[stab, 1]
                        if 2 * counts[stab] + 2 >= glist[stab, 0] + int(lead == qubit or inside[lead] != 0):
                            price = price * (100 - params[7]) // 100
                            break
                score += price
                if params[1]:
                    overlaps = -1
                    for check in range(1, degree + 1):
                        overlaps += positions[clist[qubit, check]] >= 0
                    score += params[1] * 20 * overlaps * overlaps
        if params[3] or (params[10] > 1 and params[1]):
            for other in range(active):
                if other != index:
                    col = syndrome[other]
                    score += params[3] * paths[row, col]
                    if params[10] > 1:
                        score += params[1] * 20 * free[pair[row, col]]
        if score < least:
            least = score
            best = row
            if not score and params[1] >= 0:
                break
    return best


@njit(cache=True)
def pack(syndrome, active, budget, pair, free, keep, rejected, hits):
    count = 0
    bridge = -1
    for index in range(active):
        row = syndrome[index]
        for prev in range(count):
            qubit = pair[row, keep[prev]]
            if free[qubit]:
                rejected[index - count] = row
                hits[index - count] = qubit
                if qubit < len(free) - 2:
                    bridge = qubit
                break
        else:
            keep[count] = row
            count += 1
            if count > budget:
                return -2, count
    return bridge, count


@njit(cache=True, inline="always")
def flip(qubit, clist, neighbors):
    for pos in range(1, clist[qubit, 0] + 1):
        row = clist[qubit, pos]
        bit = np.uint64(1) << np.uint64(row & 63)
        for prev in range(1, pos):
            other = clist[qubit, prev]
            neighbors[other, row >> 6] ^= bit
            neighbors[row, other >> 6] ^= np.uint64(1) << np.uint64(other & 63)


@njit(cache=True, inline="always")
def add_mask(row, neighbors, seen, bad):
    for word in range(neighbors.shape[1]):
        hits = neighbors[row, word]
        bad[word] |= seen[word] & hits
        seen[word] |= hits


@njit(cache=True, inline="always")
def blocked(row, bad):
    return (bad[row >> 6] >> np.uint64(row & 63)) & np.uint64(1)


@njit(cache=True)
def augment(
    clist, pair, labels, positions, free, keep, budget, rejected, hits, active, packed, changes, neighbors, seen, bad
):
    initial = packed
    for source in range(active - initial):
        if packed + active - initial - source < budget:
            break
        row = rejected[source]
        hit = hits[source]
        if hit >= len(clist):
            continue
        if len(neighbors) and blocked(row, bad):
            continue
        for index in range(1, clist[hit, 0] + 1):
            other = clist[hit, index]
            if positions[other] >= 0 or labels[row, other] < 0:
                continue
            if len(neighbors):
                if blocked(other, bad):
                    continue
                if neighbors.shape[1] == 4:
                    ambiguous = False
                    for loc in range(1, clist[hit, 0] + 1):
                        peer = clist[hit, loc]
                        if positions[peer] >= 0 and peer != row and pair[other, peer] > len(clist):
                            ambiguous = True
                            break
                    if ambiguous:
                        continue
                keep[packed] = row
                changes[packed] = other
                packed += 1
                if packed > budget:
                    return packed
                add_mask(row, neighbors, seen, bad)
                add_mask(other, neighbors, seen, bad)
                break
            for prev in range(packed):
                old = keep[prev]
                shared = pair[row, old]
                if free[shared] and shared != hit:
                    break
                adj = pair[other, old]
                if free[adj] and adj != hit:
                    break
                if prev >= initial:
                    mix = changes[prev]
                    if other == mix or free[pair[row, old]] or free[pair[row, mix]] or free[pair[other, mix]]:
                        break
            else:
                keep[packed] = row
                changes[packed] = other
                packed += 1
                if packed > budget:
                    return packed
                break
    return packed


@njit(cache=True, inline="always")
def switch(qubit, clist, switches, masks):
    for pos in range(1, clist[qubit, 0] + 1):
        masks[clist[qubit, pos]] ^= switches[qubit, pos]


@njit(cache=True)
def reinforce(masks, positions, free, keep, changes, original, packed, budget, shells, selected, used):
    refs, collisions, supports, flags, width = shells
    size = refs.shape[1]
    chosen = 0
    for idx in range(original):
        if packed + chosen + original - idx < budget:
            break
        row = keep[idx]
        found = False
        for slot in range(size):
            if masks[row] & (1 << slot):
                continue
            site = row * size + slot
            occupied = 0
            for prev in range(packed):
                other = keep[prev]
                occupied |= collisions[site, other] & masks[other]
            for prev in range(original, packed):
                other = changes[prev]
                occupied |= collisions[site, other] & masks[other]
            for index in range(width):
                if occupied & (255 << (8 * index)):
                    continue
                shell = site * width + index
                parity = 1
                for pos in range(1, size):
                    parity ^= int(positions[refs[shell, pos]] >= 0)
                if not parity:
                    continue
                if chosen:
                    conflict = False
                    for pos in range(1, supports[shell, 0] + 1):
                        bit = supports[shell, pos]
                        if used[bit] and free[bit]:
                            conflict = True
                            break
                    if conflict:
                        continue
                selected[chosen] = shell
                chosen += 1
                if packed + chosen <= budget:
                    for pos in range(1, supports[shell, 0] + 1):
                        used[supports[shell, pos]] = 1
                found = True
                break
            if found:
                break
        if packed + chosen > budget:
            break
    for index in range(min(chosen, budget - packed)):
        shell = selected[index]
        for pos in range(1, supports[shell, 0] + 1):
            used[supports[shell, pos]] = 0
    return chosen


@njit(cache=True)
def joint(clist, pair, labels, positions, free, keep, rejected, hits, active, initial, packed, changes):
    length = len(clist)
    for idx in range(active - initial):
        row = rejected[idx]
        hit = hits[idx]
        if hit >= length:
            continue
        for prev in range(initial, packed):
            if row == keep[prev] or free[pair[row, keep[prev]]] or free[pair[row, changes[prev]]]:
                break
        else:
            for pos in range(1, clist[hit, 0] + 1):
                alt = clist[hit, pos]
                if positions[alt] >= 0 or labels[row, alt] < 0:
                    continue
                block = -1
                site = length
                for prev in range(initial):
                    left = pair[row, keep[prev]]
                    right = pair[alt, keep[prev]]
                    if left != hit and free[left]:
                        if block >= 0 or left >= length:
                            break
                        block = prev
                        site = left
                    if right != hit and free[right]:
                        if block >= 0 or right >= length:
                            break
                        block = prev
                        site = right
                else:
                    if block < 0:
                        continue
                    for prev in range(initial, packed):
                        if alt == changes[prev] or free[pair[alt, keep[prev]]] or free[pair[alt, changes[prev]]]:
                            break
                    else:
                        for slot in range(1, clist[site, 0] + 1):
                            donor = clist[site, slot]
                            if positions[donor] >= 0 or donor == alt or labels[keep[block], donor] < 0:
                                continue
                            left = pair[row, donor]
                            right = pair[alt, donor]
                            if (free[left] and left != site) or (free[right] and right != site):
                                continue
                            for prev in range(packed):
                                if prev != block and free[pair[donor, keep[prev]]]:
                                    break
                                if prev >= initial and (changes[prev] == donor or free[pair[donor, changes[prev]]]):
                                    break
                            else:
                                keep[block], keep[initial - 1] = keep[initial - 1], keep[block]
                                changes[initial - 1] = donor
                                keep[packed] = row
                                changes[packed] = alt
                                return initial - 1, packed + 1
    return initial, packed


@njit(cache=True)
def chords(rlist, positions, free, keep, changes, original, packed, budget, shells, selected, occupied):
    refs, incident, bodies, _, negative = shells
    width = -negative - 100
    count = 0
    for idx in range(2 * packed - original):
        row = keep[idx] if idx < packed else changes[idx - packed + original]
        for slot in range(1, rlist[row, 0] + 1):
            bit = rlist[row, slot]
            occupied[count] = bit
            count += free[bit]
    size = 0
    for idx in range(packed):
        row = keep[idx]
        allowed = (1 << width) - 1
        if count:
            for pos in range(count, count + 3):
                occupied[pos] = occupied[0]
        for pos in range(0, count, 4):
            first = incident[row, occupied[pos]] | incident[row, occupied[pos + 1]]
            second = incident[row, occupied[pos + 2]] | incident[row, occupied[pos + 3]]
            allowed &= ~(first | second)
            if not allowed:
                break
        while allowed:
            slot = trailing_zeros(np.uint64(allowed))
            allowed &= allowed - 1
            tag = row * width + slot
            even = False
            for pos in range(1, refs.shape[1]):
                even ^= positions[refs[tag, pos]] >= 0
            if even:
                continue
            selected[size] = tag
            size += 1
            if packed + size > budget:
                return size
            for pos in range(1, bodies[tag, 0] + 1):
                bit = bodies[tag, pos]
                occupied[count] = bit
                count += free[bit]
            break
    return size


@njit(cache=True)
def lift_pack(
    rlist,
    clist,
    pair,
    labels,
    positions,
    free,
    keep,
    budget,
    chosen,
    buf,
    offset,
    original,
    changes,
    bad,
    shells,
    selected,
    added,
    base,
    masks,
):
    for center in range(original):
        row = keep[center]
        count = 0
        for pos in range(1, rlist[row, 0] + 1):
            qubit = rlist[row, pos]
            if not free[qubit]:
                continue
            for index in range(1, clist[qubit, 0] + 1):
                other = clist[qubit, index]
                label = labels[row, other]
                if label < 0 or positions[other] >= 0:
                    continue
                if len(bad) and blocked(other, bad):
                    continue
                blocked_shell = False
                for idx in range(added):
                    shell = selected[idx]
                    if shells[4] < -100:
                        width = -100 - shells[4]
                        for loc in range(1, rlist[other, 0] + 1):
                            bit = rlist[other, loc]
                            if free[bit] and shells[1][shell // width, bit] & (1 << (shell % width)):
                                blocked_shell = True
                                break
                    elif shells[1][shell // shells[4], other] & masks[other] & (255 << (8 * (shell % shells[4]))):
                        blocked_shell = True
                        break
                if blocked_shell:
                    continue
                if len(bad):
                    for old in range(count):
                        if chosen[old] == label:
                            break
                    else:
                        chosen[count] = label
                        count += 1
                    break
                for prev in range(budget - added):
                    if prev != center and free[pair[other, keep[prev]]]:
                        break
                    if prev >= original and (other == changes[prev] or free[pair[other, changes[prev]]]):
                        break
                else:
                    for idx in range(count):
                        if label == chosen[idx]:
                            break
                    else:
                        chosen[count] = label
                        count += 1
                    break
            else:
                break
        else:
            if not count:
                buf[offset] = 16
                return put(buf, offset + 1, row)
            buf[offset] = 33
            offset = put(buf, offset + 1, count)
            offset = put(buf, offset, budget + count)
            for prev in range(budget - added):
                label = keep[prev] if prev < original else labels[keep[prev], changes[prev]]
                offset = put(buf, offset, label)
                offset = put(buf, offset, 1 if prev == center else count)
            for idx in range(added):
                offset = put(buf, offset, base + selected[idx])
                offset = put(buf, offset, count)
            for pos in range(count):
                offset = put(buf, offset, chosen[pos])
                buf[offset] = 1
                offset += 1
            return offset
    return offset


@njit(cache=True)
def distribute(
    clist,
    pair,
    labels,
    positions,
    free,
    keep,
    budget,
    chosen,
    buf,
    offset,
    original,
    changes,
    bad,
    rejected,
    active,
    shifted,
):
    for index in range(active - original):
        candidate = rejected[index]
        for prev in range(original, budget):
            if candidate == keep[prev] or free[pair[candidate, keep[prev]]] or free[pair[candidate, changes[prev]]]:
                break
        else:
            count = 0
            for center in range(original):
                row = keep[center]
                hit = pair[row, candidate]
                shifted[center] = 0
                if not free[hit]:
                    continue
                if hit >= len(clist):
                    break
                for pos in range(1, clist[hit, 0] + 1):
                    other = clist[hit, pos]
                    label = labels[row, other]
                    if positions[other] >= 0 or label < 0:
                        continue
                    if len(bad):
                        if blocked(other, bad):
                            continue
                    else:
                        for prev in range(budget):
                            if prev != center and free[pair[other, keep[prev]]]:
                                break
                            if prev >= original and (other == changes[prev] or free[pair[other, changes[prev]]]):
                                break
                        else:
                            shifted[center] = 1
                        if not shifted[center]:
                            continue
                    shifted[center] = 1
                    chosen[count] = label
                    count += 1
                    break
                if not shifted[center]:
                    break
            else:
                if not count:
                    continue
                denominator = count + 1
                buf[offset] = 33
                offset = put(buf, offset + 1, denominator)
                offset = put(buf, offset, budget + denominator)
                for prev in range(budget):
                    if prev < original:
                        offset = put(buf, offset, keep[prev])
                        offset = put(buf, offset, denominator - shifted[prev])
                    else:
                        offset = put(buf, offset, labels[keep[prev], changes[prev]])
                        offset = put(buf, offset, denominator)
                chosen[count] = candidate
                for pos in range(denominator):
                    offset = put(buf, offset, chosen[pos])
                    buf[offset] = 1
                    offset += 1
                return offset
    return offset


@njit(cache=True)
def refine(syndrome, active, budget, pair, free, keep, graph, degree, fallback, mode):
    if active > 62:
        return fallback
    for index in range(active):
        links = 0
        count = 0
        row = syndrome[index]
        for other in range(index):
            qubit = pair[row, syndrome[other]]
            if free[qubit]:
                graph[other] |= 1 << index
                degree[other] += 1
                links |= 1 << other
                count += 1
        graph[index] = links
        degree[index] = count
    avail = (1 << active) - 1
    count = 0
    while avail and mode > 1:
        if count + population(np.uint64(avail)) <= budget:
            break
        scan = np.uint64(avail)
        best = active + 1
        chosen = -1
        while scan:
            index = trailing_zeros(scan)
            width = population(np.uint64(graph[index] & avail))
            if width < best:
                best = width
                chosen = index
                if width <= 1:
                    break
            scan &= scan - np.uint64(1)
        keep[count] = syndrome[chosen]
        count += 1
        if count > budget:
            return -2
        avail &= ~((1 << chosen) | graph[chosen])
    if mode == 3:
        return fallback
    while avail and mode == 1:
        smallest = active + 1
        chosen = -1
        for index in range(active):
            if avail & (1 << index):
                if degree[index] == 0 or not (graph[index] & avail):
                    keep[count] = syndrome[index]
                    count += 1
                    if count > budget:
                        return -2
                    avail ^= 1 << index
                elif degree[index] < smallest:
                    smallest = degree[index]
                    chosen = index
        if chosen == -1:
            break
        avail &= ~((1 << chosen) | graph[chosen])
        keep[count] = syndrome[chosen]
        count += 1
        if count > budget:
            return -2
    bridge = fallback
    best = 2 * active
    for index in range(active):
        if not graph[index] or degree[index] + 1 >= best:
            continue
        for other in range(index):
            if graph[index] & (1 << other):
                qubit = pair[syndrome[index], syndrome[other]]
                score = degree[index] + degree[other]
                if score < best and qubit < len(free) - 2:
                    best = score
                    bridge = qubit
                    if score == 2:
                        return bridge
    return bridge


@njit(cache=True, inline="always")
def tick(site):
    return np.uint64(1) << np.uint64(site & 63)


@njit(cache=True)
def gather(full, bits, tag, free, sites, centers, used, original, reach):
    clashes = 0
    for word in range(len(full)):
        hits = full[word] & bits[tag, word]
        while hits:
            local = 63 - leading_zeros(hits)
            bit = word * 64 + local
            hits ^= tick(bit)
            if not free[bit]:
                continue
            owner = -1 - used[bit]
            if owner < 0 or owner >= original or clashes >= reach:
                return -1
            sites[clashes] = bit
            centers[clashes] = owner
            clashes += 1
    return clashes


@njit(cache=True)
def spread(
    rlist,
    positions,
    free,
    keep,
    changes,
    original,
    packed,
    budget,
    shells,
    selected,
    used,
    buf,
    offset,
    base,
    capacity,
    labels,
    clist,
    scratch,
    planes,
    reach,
):
    refs, words, bodies, _, negative = shells
    bits = words.view(np.uint64)
    planes.fill(0)
    seen, twice, full = planes
    width = -negative
    need = (budget - packed) * capacity + 1
    if budget == packed:
        capacity = 1
    weights, shifts, sources, sites, centers = scratch
    for idx in range(2 * packed - original):
        weights[idx] = capacity
        row = keep[idx] if idx < packed else changes[idx - packed + original]
        for pos in range(1, rlist[row, 0] + 1):
            bit = rlist[row, pos]
            used[bit] = -1 - idx
            if free[bit]:
                full[bit >> 6] |= tick(bit)
    count = 0
    moved = 0
    for wave in range(width):
        for center in range(packed):
            tag = width * keep[center] + wave
            parity = 0
            for idx in range(1, refs.shape[1]):
                parity ^= int(positions[refs[tag, idx]] >= 0)
            if parity:
                continue
            clashes = gather(full, bits, tag, free, sites, centers, used, original, reach)
            if clashes >= 0:
                if clashes:
                    start = moved
                    for trial in range(clashes):
                        bit = sites[trial]
                        owner = centers[trial]
                        if not weights[owner]:
                            break
                        for loc in range(1, clist[bit, 0] + 1):
                            other = clist[bit, loc]
                            if positions[other] >= 0 or labels[keep[owner], other] < 0:
                                continue
                            match = False
                            for prev in range(moved):
                                if shifts[prev] == other and sources[prev] == owner:
                                    match = True
                            if match:
                                continue
                            for pos in range(1, rlist[other, 0] + 1):
                                site = rlist[other, pos]
                                if free[site] and site != bit:
                                    word = site >> 6
                                    mask = tick(site)
                                    if full[word] & mask:
                                        break
                                    if bits[tag, word] & mask and (
                                        capacity == 1 or (seen[word] if capacity == 2 else twice[word]) & mask
                                    ):
                                        break
                            else:
                                weights[owner] -= 1
                                shifts[moved] = other
                                sources[moved] = owner
                                moved += 1
                                for pos in range(1, rlist[other, 0] + 1):
                                    site = rlist[other, pos]
                                    if free[site] and site != bit:
                                        word = site >> 6
                                        mask = tick(site)
                                        if capacity == 1:
                                            full[word] |= mask
                                        elif capacity == 2:
                                            full[word] |= seen[word] & mask
                                        else:
                                            full[word] |= twice[word] & mask
                                            twice[word] |= seen[word] & mask
                                        seen[word] |= mask
                                break
                        else:
                            break
                    if moved != start + clashes:
                        while moved > start:
                            moved -= 1
                            other = shifts[moved]
                            weights[sources[moved]] += 1
                            for pos in range(1, rlist[other, 0] + 1):
                                site = rlist[other, pos]
                                if free[site] and used[site] >= 0:
                                    word = site >> 6
                                    mask = tick(site)
                                    if full[word] & mask:
                                        full[word] ^= mask
                                    elif twice[word] & mask:
                                        twice[word] ^= mask
                                    else:
                                        seen[word] ^= mask
                        continue
                selected[count] = tag
                count += 1
                if count == need:
                    break
                for word in range(len(full)):
                    mask = bits[tag, word]
                    if capacity == 1:
                        full[word] |= mask
                    elif capacity == 2:
                        full[word] |= seen[word] & mask
                    else:
                        full[word] |= twice[word] & mask
                        twice[word] |= seen[word] & mask
                    seen[word] |= mask
        if count == need:
            break
    for idx in range(2 * packed - original):
        row = keep[idx] if idx < packed else changes[idx - packed + original]
        for pos in range(1, rlist[row, 0] + 1):
            used[rlist[row, pos]] = 0
    if count < need:
        return offset
    if capacity > 1:
        buf[offset] = 33
        offset = put(buf, offset + 1, capacity)
    else:
        buf[offset] = 32
        offset += 1
    terms = moved + count
    for idx in range(packed):
        terms += int(weights[idx] > 0)
    offset = put(buf, offset, terms)
    for idx in range(packed):
        if not weights[idx]:
            continue
        term = keep[idx] if idx < original else labels[keep[idx], changes[idx]]
        offset = put(buf, offset, term)
        if capacity > 1:
            offset = put(buf, offset, weights[idx])
    for idx in range(moved):
        offset = put(buf, offset, labels[keep[sources[idx]], shifts[idx]])
        if capacity > 1:
            offset = put(buf, offset, 1)
    for idx in range(count):
        offset = put(buf, offset, base + selected[idx])
        if capacity > 1:
            offset = put(buf, offset, 1)
    return offset


@njit(cache=True, inline="always")
def clean(bit, clist, bad, positions):
    result = -1
    for slot in range(4, 0, -1):
        other = clist[bit, slot]
        if (positions[other] < 0) & (blocked(other, bad) == 0):
            result = other
    return result


@njit(cache=True)
def link(bit, clist, center, keep, original, free, positions, bad, forbidden, pair):
    for slot in range(1, 5):
        candidate = clist[bit, slot]
        if (positions[candidate] >= 0) | (blocked(candidate, forbidden) != 0):
            continue
        for owner in range(original):
            hit = pair[candidate, keep[owner]]
            if (owner != center) & (free[hit] != 0):
                other = clean(hit, clist, bad, positions)
                if other >= 0:
                    return candidate, owner, other
                break
    return -1, -1, -1


@njit(cache=True)
def exchange(
    original,
    packed,
    active,
    keep,
    changes,
    rejected,
    hits,
    pair,
    positions,
    clist,
    free,
    neighbors,
    seen,
    bad,
    forbidden,
):
    for idx in range(active - original):
        row = rejected[idx]
        if blocked(row, forbidden):
            continue
        hit = hits[idx]
        for coord in range(1, 5):
            alt = clist[hit, coord]
            if positions[alt] >= 0 or blocked(alt, forbidden) or blocked(row, bad) == blocked(alt, bad):
                continue
            source = row if blocked(row, bad) else alt
            for owner in range(original):
                site = pair[source, keep[owner]]
                if free[site] and site != hit:
                    break
            else:
                continue
            for pos in range(1, 5):
                other = clist[site, pos]
                if positions[other] >= 0 or blocked(other, bad) or other == alt:
                    continue
                first = pair[row, other]
                second = pair[alt, other]
                if free[first] and first != site:
                    continue
                if free[second] and second != site:
                    continue
                keep[original - 1], keep[owner] = keep[owner], keep[original - 1]
                changes[original - 1] = other
                keep[packed] = row
                changes[packed] = alt
                add_mask(other, neighbors, seen, bad)
                add_mask(row, neighbors, seen, bad)
                add_mask(alt, neighbors, seen, bad)
                return original - 1, packed + 1
    return original, packed


@njit(cache=True)
def pack_fast(syndrome, active, budget, pair, free, keep, rejected, hits, neighbors, seen, bad, forbidden):
    count = 0
    bridge = -1
    for word in range(8):
        seen[word] = 0
        bad[word] = 0
        forbidden[word] = 0
    for index in range(active):
        row = syndrome[index]
        if blocked(row, seen):
            for prev in range(count):
                bit = pair[row, keep[prev]]
                if free[bit]:
                    bridge = bit
                    break
            rejected[index - count] = row
            hits[index - count] = bridge
        else:
            keep[count] = row
            count += 1
            if count > budget:
                return -2, count
            for word in range(8):
                hit = neighbors[row, word]
                forbidden[word] |= bad[word] & hit
                bad[word] |= seen[word] & hit
                seen[word] |= hit
    return bridge, count


@njit(cache=True)
def protect(original, packed, keep, changes, neighbors, forbidden):
    for prev in range(original, packed):
        row = keep[prev]
        alt = changes[prev]
        for word in range(8):
            forbidden[word] |= neighbors[row, word] | neighbors[alt, word]


@njit(cache=True)
def transfer(
    rlist,
    clist,
    pair,
    labels,
    positions,
    free,
    keep,
    budget,
    buf,
    offset,
    original,
    changes,
    bad,
    memory,
    forbidden,
    rejected,
    rejects,
):
    sources, moves, amounts, remaining = memory
    if rejects:
        for idx in range(rejects):
            row = rejected[idx]
            for prev in range(original, budget):
                if row == keep[prev] or free[pair[row, keep[prev]]] or free[pair[row, changes[prev]]]:
                    break
            else:
                count = 0
                for center in range(original):
                    bit = pair[keep[center], row]
                    if not free[bit]:
                        continue
                    other = clean(bit, clist, bad, positions)
                    if other < 0:
                        other, owner, extra = link(
                            bit, clist, center, keep, original, free, positions, bad, forbidden, pair
                        )
                        if other < 0:
                            break
                        sources[count] = owner
                        moves[count] = labels[keep[owner], extra]
                        count += 1
                    sources[count] = center
                    moves[count] = labels[keep[center], other]
                    count += 1
                else:
                    return write_moves(memory, count, -1, budget, keep, original, labels, changes, buf, offset, row)
    for center in range(original):
        row = keep[center]
        count = 0
        for pos in range(1, rlist[row, 0] + 1):
            bit = rlist[row, pos]
            if not free[bit]:
                continue
            other = clean(bit, clist, bad, positions)
            if other < 0:
                other, owner, extra = link(bit, clist, center, keep, original, free, positions, bad, forbidden, pair)
                if other < 0:
                    break
                sources[count] = owner
                moves[count] = labels[keep[owner], extra]
                count += 1
            sources[count] = center
            moves[count] = labels[row, other]
            count += 1
        else:
            if not count:
                buf[offset] = 16
                return put(buf, offset + 1, row)
            return write_moves(memory, count, center, budget, keep, original, labels, changes, buf, offset)
    return offset


@njit(cache=True)
def write_moves(memory, count, center, budget, keep, original, labels, changes, buf, offset, new=-1):
    sources, moves, amounts, remaining = memory
    factor = count + 1
    for prev in range(budget):
        remaining[prev] = factor
    if center >= 0:
        remaining[center] += 1
    size = 0
    for idx in range(count):
        remaining[sources[idx]] -= 1
        for prev in range(size):
            if moves[prev] == moves[idx]:
                amounts[prev] += 1
                break
        else:
            moves[size] = moves[idx]
            amounts[size] = 1
            size += 1
    buf[offset] = 33
    offset = put(buf, offset + 1, factor)
    offset = put(buf, offset, budget + size + int(new >= 0))
    if new >= 0:
        offset = put(buf, offset, new)
        offset = put(buf, offset, 1)
    for prev in range(budget):
        label = keep[prev] if prev < original else labels[keep[prev], changes[prev]]
        offset = put(buf, offset, label)
        offset = put(buf, offset, remaining[prev])
    for prev in range(size):
        offset = put(buf, offset, moves[prev])
        offset = put(buf, offset, amounts[prev])
    return offset


@njit(cache=True)
def crossing(clist, pair, free):
    length = len(clist)
    width = clist.shape[1]
    incident = np.zeros((length, width * width, 3), np.int32)
    counts = np.zeros(length, np.int32)
    total = 0
    indices = np.full_like(pair, -1)
    for bit in range(length):
        for pos in range(1, clist[bit, 0] + 1):
            row = clist[bit, pos]
            for prev in range(1, pos):
                other = clist[bit, prev]
                if pair[row, other] == length + 1:
                    if indices[row, other] < 0:
                        indices[row, other] = indices[other, row] = total
                        total += 1
                    slot = counts[bit]
                    incident[bit, slot, 0] = row
                    incident[bit, slot, 1] = other
                    incident[bit, slot, 2] = indices[row, other]
                    counts[bit] += 1
    values = np.zeros((total, 2), np.int32)
    state = counts, incident, values
    empty = np.empty((0, 0), np.uint64)
    for bit in range(length):
        if free[bit]:
            change(state, pair, bit, 1, empty)
        else:
            for slot in range(counts[bit]):
                row, other, idx = incident[bit, slot]
                if not values[idx, 0]:
                    pair[row, other] = pair[other, row] = length
    return state


@njit(cache=True, inline="always")
def change(state, pair, bit, delta, neighbors):
    counts, incident, values = state
    for slot in range(counts[bit]):
        row = incident[bit, slot, 0]
        other = incident[bit, slot, 1]
        idx = incident[bit, slot, 2]
        values[idx, 0] += delta
        values[idx, 1] ^= bit
        count = values[idx, 0]
        if len(neighbors) and count > (delta + 1) // 2:
            neighbors[other, row >> 6] ^= np.uint64(1) << np.uint64(row & 63)
            neighbors[row, other >> 6] ^= np.uint64(1) << np.uint64(other & 63)
        pair[row, other] = pair[other, row] = values[idx, 1] if count == 1 else len(counts) + int(count > 1)


@njit(cache=True)
def advance(groups, target, fixed, mem, buf, offset, params):
    starts, members = groups
    rlist, clist, glist, stabs, pair, lookup, fingerprints, paths, labels, extra, shells = fixed
    use_shells = shells[4] > 0 and params[5] >= 0
    base = len(rlist) + len(extra)
    selected = np.empty(4 * target + 1, np.int32)
    occupied = np.empty((target * 2 + 16) * rlist.shape[1], np.int32)
    used = np.zeros(len(clist), np.int8)
    flags = np.zeros((3, (len(clist) + 63) // 64), np.uint64)
    scratch = np.empty((5, 4 * target + 1), np.int32)
    memory = np.empty((4, max(target + 1, 2 * rlist.shape[1])), np.int32)
    forbidden = np.empty(8, np.uint64)
    stack, children, free, inside, counts, syndrome, positions, state, value, neighbors, switches, masks, prices = mem
    totals, costs, marked = prices
    incremental = params[10] != 0
    discount = incremental and params[7] != 0
    fast = len(neighbors) != 0
    precise = params[6] >= 3
    if precise:
        pair = pair.copy()
        state_cross = crossing(clist, pair, free)
    else:
        state_cross = (np.empty(0, np.int32), np.empty((0, 0, 0), np.int32), np.empty((0, 0), np.int32))
    four = fast and params[6] == 2
    span = max(8, neighbors.shape[1])
    seen = np.empty(span, np.uint64)
    bad = np.empty(span if fast else 0, np.uint64)
    keep = np.empty(len(rlist) + target + 1, np.int32)
    hits = np.empty(len(rlist), np.int32)
    rejected = np.empty(len(rlist), np.int32)
    chosen = np.empty(rlist.shape[1], np.int32)
    shifted = np.empty(target + 1, np.int32)
    changes = np.empty(len(rlist), np.int32)
    graph = np.empty(64, np.int64)
    degree = np.empty(64, np.int32)
    depth, weight, active, pending = state[0], state[1], state[2], state[3]
    if not pending:
        if fast:
            neighbors.fill(0)
            for row in range(len(rlist)):
                neighbors[row, row >> 6] |= np.uint64(1) << np.uint64(row & 63)
            for qubit in range(len(clist)):
                if free[qubit]:
                    flip(qubit, clist, neighbors)
            if precise:
                for row in range(len(rlist)):
                    for other in range(row):
                        if free[pair[row, other]]:
                            neighbors[other, row >> 6] |= tick(row)
                            neighbors[row, other >> 6] |= tick(other)
        stack[0, 0] = 1
        stack[0, 1] = 0
        stack[0, 2] = 0
        children[0, 0] = members[0]
    limit = len(buf) - 2048
    while True:
        if pending == 1:
            depth -= 1
            index = stack[depth, 1] - 1
            qubit = children[depth, index]
            if qubit >= 0:
                active = toggle(qubit, clist, syndrome, positions, active)
                value[0] ^= fingerprints[qubit]
                inside[qubit] = 0
                weight -= 1
                for pos in range(1, stabs[qubit, 0] + 1):
                    counts[stabs[qubit, pos]] -= 1
                if discount:
                    refresh(qubit, -1, stabs, glist, counts, inside, free, clist, totals, costs, marked)
            if stack[depth, 1] == stack[depth, 0]:
                if not depth:
                    group = state[6]
                    for loc in range(starts[group] + 1, starts[group + 1]):
                        bit = members[loc]
                        free[bit] = 0
                        if precise:
                            change(state_cross, pair, bit, -1, neighbors)
                        if incremental:
                            adjust(bit, -costs[bit, int(marked[bit] > 0)], clist, totals)
                        if use_shells:
                            switch(bit, clist, switches, masks)
                        if fast:
                            flip(bit, clist, neighbors)
                    group += 1
                    state[6] = group
                    if group + 1 == len(starts):
                        return 0, offset
                    children[0, 0] = members[starts[group]]
                    stack[0, 1] = 0
                    pending = 0
                    continue
                for pos in range(stack[depth, 0] - stack[depth, 2]):
                    free[children[depth, pos]] = 1
                    if precise:
                        change(state_cross, pair, children[depth, pos], 1, neighbors)
                    if incremental:
                        bit = children[depth, pos]
                        adjust(bit, costs[bit, int(marked[bit] > 0)], clist, totals)
                    if use_shells:
                        switch(children[depth, pos], clist, switches, masks)
                    if fast:
                        flip(children[depth, pos], clist, neighbors)
                continue
        index = stack[depth, 1]
        qubit = children[depth, index]
        stack[depth, 1] = index + 1
        depth += 1
        pending = 1
        state[4] += 1
        stab = -1
        if qubit >= 0:
            weight += 1
            inside[qubit] = 1
            free[qubit] = 0
            if precise:
                change(state_cross, pair, qubit, -1, neighbors)
            if incremental:
                adjust(qubit, -costs[qubit, int(marked[qubit] > 0)], clist, totals)
            if use_shells:
                switch(qubit, clist, switches, masks)
            if fast:
                flip(qubit, clist, neighbors)
            active = toggle(qubit, clist, syndrome, positions, active)
            value[0] ^= fingerprints[qubit]
            for pos in range(1, stabs[qubit, 0] + 1):
                row = stabs[qubit, pos]
                counts[row] += 1
                if 2 * counts[row] >= glist[row, 0] + inside[glist[row, 1]]:
                    stab = row
            if discount:
                refresh(qubit, 1, stabs, glist, counts, inside, free, clist, totals, costs, marked)
        if not active:
            status = 2
            break
        budget = target - weight
        if not budget:
            continue
        if stab >= 0:
            buf[offset] = 36
            buf[offset + 1] = 1
            offset = put(buf, offset + 2, stab)
        elif budget <= 2 and tail(syndrome[0], budget, rlist, free, lookup, fingerprints, value[0]):
            buf[offset] = 38
            offset = put(buf, offset + 1, syndrome[0])
        else:
            bridge = -1
            closed = False
            if active + params[8] >= budget or (shells[4] != 0 and active + params[5] >= budget):
                if four:
                    bridge, packed = pack_fast(
                        syndrome, active, budget, pair, free, keep, rejected, hits, neighbors, seen, bad, forbidden
                    )
                else:
                    bridge, packed = pack(syndrome, active, budget, pair, free, keep, rejected, hits)
                original = packed
                initial = original
                if fast and packed <= budget and not four:
                    for word in range(span):
                        seen[word] = 0
                        bad[word] = 0
                    for prev in range(packed):
                        add_mask(keep[prev], neighbors, seen, bad)
                record_capacity = 11 + 10 * (budget + rlist.shape[1])
                if params[4] >= 2 and packed <= budget and packed < active:
                    floor = budget - params[5] if shells[4] < 0 and active < budget else budget
                    packed = augment(
                        clist,
                        pair,
                        labels,
                        positions,
                        free,
                        keep,
                        floor,
                        rejected,
                        hits,
                        active,
                        packed,
                        changes,
                        neighbors,
                        seen,
                        bad,
                    )
                    if params[9] >= 4 and budget - 1 <= packed <= budget and active > packed:
                        original, packed = joint(
                            clist, pair, labels, positions, free, keep, rejected, hits, active, initial, packed, changes
                        )
                        if fast and original != initial:
                            add_mask(changes[original], neighbors, seen, bad)
                            add_mask(keep[packed - 1], neighbors, seen, bad)
                            add_mask(changes[packed - 1], neighbors, seen, bad)
                    if four and active >= budget and budget - 1 <= packed <= budget:
                        protect(original, packed, keep, changes, neighbors, forbidden)
                        if active > packed:
                            original, packed = exchange(
                                original,
                                packed,
                                active,
                                keep,
                                changes,
                                rejected,
                                hits,
                                pair,
                                positions,
                                clist,
                                free,
                                neighbors,
                                seen,
                                bad,
                                forbidden,
                            )
                            if original != initial and packed == budget:
                                protect(original, packed, keep, changes, neighbors, forbidden)
                added = 0
                if use_shells and packed <= budget and packed + params[5] >= budget:
                    added = reinforce(
                        masks, positions, free, keep, changes, original, packed, budget, shells, selected, used
                    )
                if shells[4] < -100 and 0 <= budget - packed <= params[5] <= 2:
                    if budget > packed or budget <= 7 or shells[0].shape[1] < 7 or not precise:
                        added = chords(
                            rlist, positions, free, keep, changes, original, packed, budget, shells, selected, occupied
                        )
                elif -100 < shells[4] < 0 and target <= 48 and 0 <= budget - packed <= 2:
                    final = spread(
                        rlist,
                        positions,
                        free,
                        keep,
                        changes,
                        original,
                        packed,
                        budget,
                        shells,
                        selected,
                        used,
                        buf,
                        offset,
                        base,
                        2,
                        labels,
                        clist,
                        scratch,
                        flags,
                        2 if budget > packed else 0,
                    )
                    closed = final != offset
                    offset = final
                if packed + added > budget:
                    bridge = -2
                    for prev in range(original, packed):
                        keep[prev] = labels[keep[prev], changes[prev]]
                    for idx in range(added):
                        keep[packed + idx] = base + selected[idx]
                elif (
                    not closed
                    and params[4]
                    and (not added or params[6])
                    and packed + added == budget
                    and offset + record_capacity <= len(buf)
                ):
                    end = offset
                    if params[9] == 1 and not added and active > budget:
                        end = distribute(
                            clist,
                            pair,
                            labels,
                            positions,
                            free,
                            keep,
                            budget,
                            chosen,
                            buf,
                            offset,
                            original,
                            changes,
                            bad,
                            rejected,
                            active,
                            shifted,
                        )
                    if four:
                        end = transfer(
                            rlist,
                            clist,
                            pair,
                            labels,
                            positions,
                            free,
                            keep,
                            budget,
                            buf,
                            offset,
                            original,
                            changes,
                            bad,
                            memory,
                            forbidden,
                            rejected,
                            active - initial,
                        )
                    elif end == offset:
                        end = lift_pack(
                            rlist,
                            clist,
                            pair,
                            labels,
                            positions,
                            free,
                            keep,
                            budget,
                            chosen,
                            buf,
                            offset,
                            original,
                            changes,
                            bad,
                            shells,
                            selected,
                            added,
                            base,
                            masks,
                        )
                    if end == offset and params[9] == 2 and not added and active > budget:
                        end = distribute(
                            clist,
                            pair,
                            labels,
                            positions,
                            free,
                            keep,
                            budget,
                            chosen,
                            buf,
                            offset,
                            original,
                            changes,
                            bad,
                            rejected,
                            active,
                            shifted,
                        )
                    closed = end != offset
                    offset = end
                if active + params[8] < budget:
                    if bridge != -2:
                        bridge = -1
                if not closed and bridge != -2 and params[2] and active > budget + 1:
                    bridge = refine(syndrome, active, budget, pair, free, keep, graph, degree, bridge, params[2])
            if closed:
                state[5] += 1
            elif bridge == -2:
                buf[offset] = 32
                offset = put(buf, offset + 1, budget + 1)
                for pos in range(budget + 1):
                    offset = put(buf, offset, keep[pos])
            elif bridge >= 0 and params[0]:
                buf[offset] = 18
                offset = put(buf, offset + 1, bridge)
                children[depth, 0] = bridge
                children[depth, 1] = -1
                stack[depth, 0] = 2
                stack[depth, 1] = 0
                stack[depth, 2] = 1
                pending = 0
            else:
                row = choose(
                    rlist,
                    clist,
                    free,
                    syndrome,
                    active,
                    positions,
                    paths,
                    params,
                    glist,
                    stabs,
                    counts,
                    inside,
                    totals,
                    costs,
                    pair,
                )
                buf[offset] = 16
                offset = put(buf, offset + 1, row)
                count = 0
                for pos in range(1, rlist[row, 0] + 1):
                    qubit = rlist[row, pos]
                    if free[qubit]:
                        children[depth, count] = qubit
                        count += 1
                if count:
                    stack[depth, 0] = count
                    stack[depth, 1] = 0
                    stack[depth, 2] = 0
                    pending = 0
        if offset >= limit:
            status = 1
            break
    state[0] = depth
    state[1] = weight
    state[2] = active
    state[3] = pending if pending else -1
    return status, offset
