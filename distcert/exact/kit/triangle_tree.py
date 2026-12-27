"""Layout and depth-first level search for two-dimensional triangular colour codes, used by triangle.

layout recognises a code whose checks are the faces of a triangular colour-code patch and gives the faces lattice
coordinates; it returns the qubits of one side of the triangle (an odd-weight vector of ker H). traverse writes the
subtree of every qubit of that side: it branches on odd faces with SPLIT_CHECK_ORD and closes nodes with CLOSE_STAB on
sums of faces found by stabilizer_moves.solve, or with CLOSE_LP from class_packing.quick. Closures found for one In are
cached under a key that does not change when In is moved along the side, and a cached closure is validated again before
it is reused.
"""

import numpy as np
from numba.extending import register_jitable
from numba import njit
from .classproof import array_form
from .encoding import put
from .paired_blocks.basis import pop
from . import stabilizer_moves, class_packing


@njit(cache=True, no_cfunc_wrapper=True)
def row_map(rows, stabs, incidence):
    """For each check row, the index of the stabilizer row with the same support; an empty array if some check has
    no such stabilizer or two checks share one."""
    mapping = np.empty(len(rows), np.int32)
    for index in range(len(rows)):
        first = rows[index, 0]
        if first < 0:
            return mapping[:0]
        found = -1
        for other in incidence[first]:
            if other < 0:
                break
            if np.array_equal(rows[index], stabs[other]):
                found = other
                break
        if found < 0:
            return mapping[:0]
        mapping[index] = found
    if len(np.unique(mapping)) != len(mapping):
        return mapping[:0]
    return mapping


@register_jitable(cache=True, no_cfunc_wrapper=True)
def third(rows, cols, left, right, excluded):
    """The third face, other than `excluded`, at a qubit of degree 3 that lies on the faces left and right; -1 if
    there is none."""
    for site in rows[left]:
        if site < 0:
            break
        if cols[site, 2] < 0 or right not in cols[site]:
            continue
        for face in cols[site]:
            if face != left and face != right and face != excluded:
                return face
    return -1


@njit(cache=True, no_cfunc_wrapper=True)
def lattice(rows, cols, degree):
    """Triangular-lattice coordinates of the faces, unfolded from a corner across the qubits of degree 3.

    Returns None if the faces do not form a consistent triangular patch. Otherwise returns the face coordinates
    (horizontal, vertical), qubit coordinates (along, height) computed from the coordinates of their faces, the
    qubits of the bottom side (an odd number of them, meeting every face in an even number), the face labels
    vertical * stride + horizontal, the inverse of the labelling and the stride.
    """
    corner = np.argmin(degree)
    first = cols[corner, 0]
    second = -1
    for site in rows[first]:
        if site >= 0 and degree[site] == 2:
            second = cols[site, 0] + cols[site, 1] - first
            break
    if second < 0:
        return None
    other = third(rows, cols, first, second, -1)
    if other < 0:
        return None
    if np.sum(rows[second] >= 0) < np.sum(rows[other] >= 0):
        second, other = other, second
    horizontal = np.full(len(rows), -1, np.int64)
    vertical = np.full(len(rows), -1, np.int64)
    horizontal[first], vertical[first] = 0, 0
    horizontal[second], vertical[second] = 1, 1
    horizontal[other], vertical[other] = 0, 2
    queue = np.empty(len(cols), np.int32)
    seen = np.zeros(len(cols), np.uint8)
    origin = -1
    for site in rows[first]:
        if site >= 0 and second in cols[site] and other in cols[site]:
            origin = site
            break
    if origin < 0:
        return None
    queue[0] = origin
    seen[origin] = 1
    count = 1
    begin = 0
    while begin < count:
        site = queue[begin]
        for slot in range(3):
            left = cols[site, (slot + 1) % 3]
            right = cols[site, (slot + 2) % 3]
            across = cols[site, slot]
            for point in rows[left]:
                if point < 0 or seen[point] or degree[point] != 3 or right not in cols[point]:
                    continue
                face = cols[point].sum() - left - right
                along_new = horizontal[left] + horizontal[right] - horizontal[across]
                up_new = vertical[left] + vertical[right] - vertical[across]
                if along_new < 0 or up_new < 0:
                    return None
                if horizontal[face] >= 0 and (horizontal[face] != along_new or vertical[face] != up_new):
                    return None
                horizontal[face], vertical[face] = along_new, up_new
                seen[point] = 1
                queue[count] = point
                count += 1
        begin += 1
    if horizontal.min() < 0 or (vertical.max() + 1) * (horizontal.max() + 1) > 16 * len(rows):
        return None
    stride = horizontal.max() + 1
    labels = vertical * stride + horizontal
    inverse = np.full(stride * (vertical.max() + 1), -1, np.int32)
    for face in range(len(rows)):
        label = labels[face]
        if inverse[label] >= 0:
            return None
        inverse[label] = face
    along = np.empty(len(cols), np.int64)
    height = np.empty(len(cols), np.int64)
    side = np.empty(len(cols), np.int64)
    length = 0
    for site in range(len(cols)):
        left, right, extra = cols[site]
        if extra >= 0:
            along[site] = horizontal[left] + horizontal[right] + horizontal[extra]
            height[site] = vertical[left] + vertical[right] + vertical[extra]
        elif right >= 0:
            extra = third(rows, cols, left, right, -1)
            if extra < 0:
                return None
            along[site] = 2 * (horizontal[left] + horizontal[right]) - horizontal[extra]
            height[site] = 2 * (vertical[left] + vertical[right]) - vertical[extra]
        else:
            along[site] = 3 * horizontal[left]
            height[site] = 3 * vertical[left]
        if (degree[site] == 2 and height[site] == 0) or (degree[site] == 1 and vertical[left] <= 1):
            side[length] = site
            length += 1
    if length < 3 or length % 2 == 0:
        return None
    parity = np.zeros(len(rows), np.uint8)
    for site in side[:length]:
        for face in cols[site]:
            if face >= 0:
                parity[face] ^= 1
    if parity.any():
        return None
    return horizontal, vertical, along, height, side[:length], labels, inverse, stride


def layout(check, stab):
    """Recognise a triangular colour-code patch, or return None.

    check and stab are the incidence tuples of the check and stabilizer matrices. The qubits must have degree 1 to
    3, the checks at most 6 qubits, and every check must have a stabilizer row with the same support. Returns (side
    sorted along the boundary, priority order, data for traverse, geometry for replay).
    """
    if len(check[0]) != len(stab[0]) or len(check[1]) != len(stab[1]):
        return None
    degree = np.diff(check[2])
    if degree.min() != 1 or degree.max() != 3 or check[4].max() > 6 or np.diff(stab[2]).max() > 3:
        return None
    rows, cols = array_form(*check[:2]), array_form(*check[2:4])
    stabs = array_form(*stab[:2])
    if stabs.shape != rows.shape:
        return None
    mapping = row_map(rows, stabs, array_form(*stab[2:4]))
    if not len(mapping):
        return None
    result = lattice(rows, cols, degree)
    if result is None:
        return None
    horizontal, vertical, along, height, side, labels, inverse, stride = result
    order = side[along[side].argsort()]
    priority = np.lexsort((along, -height, -degree))
    coords = np.stack(
        (
            vertical,
            173 * horizontal + 3 * vertical,
            100 * vertical + 3 * horizontal,
            87 * horizontal + 86 * vertical,
            87 * horizontal - 86 * vertical,
        )
    )
    return order, priority, (rows, cols, priority.argsort(), coords), (mapping, along, height, labels, inverse, stride)


@njit(cache=True, no_cfunc_wrapper=True)
def packed_faces(rows, rank):
    width = (len(rank) + 63) // 64
    masks = np.zeros((len(rows), width), np.uint64)
    for face in range(len(rows)):
        for point in rows[face]:
            if point < 0:
                break
            bit = rank[point]
            masks[face, bit >> 6] |= np.uint64(1) << np.uint64(bit & 63)
    return masks, np.empty(width, np.uint64)


@njit(cache=True, inline="always", no_cfunc_wrapper=True)
def toggle(selected, bit):
    selected[bit >> 6] ^= np.uint64(1) << np.uint64(bit & 63)


@register_jitable(cache=True, no_cfunc_wrapper=True)
def validate(rank, selected, site, indices, used, masks, total):
    """Whether the sum g of the faces indices[:used] closes the node In + site (site < 0: In) with CLOSE_STAB.

    selected holds In as bits indexed by priority rank. The test is 2|In ∩ g| > |g|, or equality with the
    highest-priority qubit of g outside In.
    """
    total.fill(0)
    for index in range(used):
        face = indices[index]
        for word in range(len(total)):
            total[word] ^= masks[face, word]
    if site >= 0:
        toggle(selected, rank[site])
    gain = 0
    for word in range(len(total)):
        gain += 2 * pop(total[word] & selected[word]) - pop(total[word])
    positive = False
    if gain == 0:
        for word in range(len(total)):
            if total[word]:
                highest = total[word] & (np.uint64(0) - total[word])
                positive = (selected[word] & highest) == 0
                break
    if site >= 0:
        toggle(selected, rank[site])
    return gain > 0 or (gain == 0 and positive)


def work(data, capacity=2048):
    """Workspace of traverse: the tables of stabilizer_moves.solve, a closure cache with `capacity` slots and the faces
    as bit masks."""
    rows, cols, rank, coords = data
    cache = (np.zeros(capacity, np.uint64), np.empty((capacity, 4), np.int32), np.empty((capacity, 7, 66), np.int32))
    scratch = packed_faces(rows, rank)
    return stabilizer_moves.workspace((rows, cols), rank, coords), cache, scratch


@register_jitable(cache=True, no_cfunc_wrapper=True)
def signature(along, height, points):
    """Cache key of In = points: the positions of its qubits relative to the first one, and the position of the first
    one modulo 6 (exactly, near the corner). For more than 7 qubits a middle stretch is left out, so that In sets
    that differ only in the length of that stretch share a key. The top bit is set, so a key is never 0."""
    origin = along[points[0]]
    key = np.uint64(1 + origin % 6 + (6 + origin if origin < 5 else 0))
    stretch = max(0, (len(points) - 7) // 2)
    for index, site in enumerate(points):
        coord = height[site] * 65536 + along[site] - origin
        if stretch and index >= 3:
            if index < 3 + stretch * 2:
                continue
            coord -= stretch * (9 * 65536 + 3)
        key = (key ^ np.uint64(coord)) * np.uint64(1099511628211)
    return (key ^ (key >> np.uint64(32))) | (np.uint64(1) << np.uint64(63))


@register_jitable(cache=True, no_cfunc_wrapper=True)
def replay(data, geometry, scratch, entry, pattern, origin, odd, selected, blocked, plans, stretch):
    """Move a cached decision to the current In (translated to `origin` and stretched by `stretch`) and validate it.

    Returns the face to branch on, with the closures of its children in plans; -2 if a CLOSE_STAB in plans[0]
    closes the node; -1 if the cached decision does not carry over.
    """
    rows, cols, rank, coords = data
    mapping, along, height, labels, inverse, stride = geometry
    shift = along[origin] - along[entry[0]]
    if shift % 3:
        return -1
    shift //= 3
    rise = 3 * stride + 1
    check = entry[1]
    if check >= 0:
        code = labels[check] + shift + rise * stretch
        if code < 0 or code >= len(inverse):
            return -1
        check = inverse[code]
        if check < 0 or not odd[check]:
            return -1
    for index in range(7):
        if check < 0:
            site = -1
        else:
            if index >= rows.shape[1]:
                break
            site = rows[check, index]
            if site < 0:
                break
            if blocked[site]:
                continue
        slot = 0
        if site >= 0:
            while slot < entry[2]:
                ref = pattern[slot, 0]
                if along[ref] + shift * 3 + 3 * stretch == along[site] and height[ref] + 9 * stretch == height[site]:
                    break
                slot += 1
            if slot == entry[2]:
                return -1
        used = 0
        plans[index, 0] = site
        for offset in range(pattern[slot, 1]):
            label = labels[pattern[slot, 2 + offset]]
            start = 0
            stop = 1
            if stretch > 0:
                if label >= 6 * stride:
                    stop += stretch
                if label >= 9 * stride:
                    start = stretch
            elif stretch < 0 and label >= 6 * stride:
                if label < (6 - 3 * stretch) * stride:
                    continue
                start = stretch
                stop = stretch + 1
            for moved in range(start, stop):
                code = label + shift + moved * rise
                if (
                    not 0 <= label % stride + shift + moved < stride
                    or code < 0
                    or code >= len(inverse)
                    or inverse[code] < 0
                    or used == 64
                ):
                    return -1
                plans[index, used + 2] = inverse[code]
                used += 1
        plans[index, 1] = used
        if pattern[slot, 1] and not used:
            return -1
        if used and not validate(rank, selected, site, plans[index, 2:], used, *scratch):
            return -1
        if check < 0:
            return -2
    return check


@register_jitable(cache=True, no_cfunc_wrapper=True)
def unpack(plan, site, low, high, support):
    """Store in plan the faces of `support` selected by the 128-bit mask (low, high); returns their number, or 0 if
    there are more than 64."""
    plan[0] = site
    used = 0
    for index in range(len(support)):
        if index < 64:
            active = low & (np.uint64(1) << np.uint64(index))
        else:
            active = high & (np.uint64(1) << np.uint64(index - 64))
        if active:
            if used == 64:
                plan[1] = 0
                return 0
            plan[2 + used] = support[index]
            used += 1
    plan[1] = used
    return used


@register_jitable(cache=True, no_cfunc_wrapper=True)
def choose(data, geometry, workspace, points, odd, selected, blocked, plans, stats):
    """Decision at the node In = points: a cached one if it replays, otherwise the result of fresh, which is then
    cached. Returns are as for replay."""
    rows, cols, rank, coords = data
    lookup, cache, scratch = workspace
    keys, entries, patterns = cache
    key = signature(geometry[1], geometry[2], points)
    idx = np.int64(key & np.uint64(len(keys) - 1))
    depth = len(points)
    for offset in range(8):
        slot = (idx + offset) & (len(keys) - 1)
        if keys[slot] == key or not keys[slot]:
            idx = slot
            break
    if keys[idx] == key:
        stretch = (depth - entries[idx, 3]) // 2
        check = replay(
            data, geometry, scratch, entries[idx], patterns[idx], points[0], odd, selected, blocked, plans, stretch
        )
        if check != -1:
            stats[depth, 0] += 1
            stats[depth, 6] += stretch != 0
            return check
        stats[depth, 3] += 1
    check = fresh(data, lookup, scratch, points, odd, selected, blocked, plans, stats)
    if check == -1:
        return -1
    keys[idx] = key
    entries[idx, 0] = points[0]
    entries[idx, 1] = check
    entries[idx, 3] = depth
    count = 0
    for index in range(1 if check < 0 else rows.shape[1]):
        if check >= 0:
            site = rows[check, index]
            if site < 0:
                break
            if blocked[site]:
                continue
        for offset in range(plans[index, 1] + 2):
            patterns[idx, count, offset] = plans[index, offset]
        count += 1
    entries[idx, 2] = count
    return check


@register_jitable(cache=True, no_cfunc_wrapper=True)
def fresh(data, lookup, scratch, points, odd, selected, blocked, plans, stats):
    """Decision at the node In = points computed with stabilizer_moves.solve.

    Returns -2 if a sum of faces closes the node with CLOSE_STAB (stored in plans[0]). Otherwise returns the odd face
    on a qubit of In that has the fewest free qubits without a known closure (ties go to the face with the
    highest-priority qubit, then to the fewest free qubits), and stores in plans the CLOSE_STAB closures found for
    its children; -1 if stabilizer_moves.solve fails or there is no odd face.
    """
    rows, cols, rank, coords = data
    depth = len(points)
    stats[depth, 1] += 1
    support, cost, low, high = stabilizer_moves.solve(lookup, points, 2, 0)
    if cost < 0:
        support, cost, low, high = stabilizer_moves.solve(lookup, points, 0, 0)
    if cost < 0:
        return -1
    stats[depth, 2] += cost
    check = -1
    if low or high:
        used = unpack(plans[0], -1, low, high, support)
        if used and validate(rank, selected, -1, plans[0, 2:], used, *scratch):
            check = -2
    if check == -1:
        best = 100 * len(rank) + 100
        for point in points:
            for face in cols[point]:
                if face < 0:
                    break
                if not odd[face]:
                    continue
                live = 0
                top = len(rank)
                free = 0
                for site in rows[face]:
                    if site < 0:
                        break
                    top = min(top, rank[site])
                    if not blocked[site]:
                        free += 1
                        if not (lookup[-1][site] or lookup[-2][site]):
                            live += 1
                score = (live * len(rank) + top) * 8 + free
                if score < best:
                    check = face
                    best = score
        if check < 0:
            return -1
        for index, site in enumerate(rows[check]):
            if site < 0:
                break
            if not blocked[site]:
                used = unpack(plans[index], site, lookup[-1][site], lookup[-2][site], support)
                if used and not validate(rank, selected, site, plans[index, 2:], used, *scratch):
                    plans[index, 1] = 0
    return check


@register_jitable(cache=True, no_cfunc_wrapper=True)
def stabilize(buf, pos, plan, mapping):
    """Write CLOSE_STAB (0x24) on the stabilizer rows of the faces in plan."""
    buf[pos] = 36
    pos = put(buf, pos + 1, plan[1])
    for index in range(plan[1]):
        pos = put(buf, pos, mapping[plan[index + 2]])
    return pos


@register_jitable(cache=True, no_cfunc_wrapper=True)
def flip(cols, rank, selected, odd, site, nodd):
    """Toggle qubit site in In and update the odd faces; returns the new number of odd faces."""
    toggle(selected, rank[site])
    for row in cols[site]:
        if row < 0:
            break
        odd[row] ^= 1
        nodd += 1 if odd[row] else -1
    return nodd


@register_jitable(cache=True, no_cfunc_wrapper=True)
def finish_split(rows, cols, points, depth, odd, blocked, plans):
    """An odd face on the most recently added qubit of In that has one, with no closures planned for its children;
    -1 if there is none."""
    for index in range(depth - 1, -1, -1):
        for face in cols[points[index]]:
            if face >= 0 and odd[face]:
                for slot, site in enumerate(rows[face]):
                    if site < 0:
                        break
                    if not blocked[site]:
                        plans[slot, 0] = site
                        plans[slot, 1] = 0
                return face
    return -1


@njit(cache=True, no_cfunc_wrapper=True)
def traverse(data, geometry, workspace, order, limit, stats, buf, bank, start):
    """Write into buf the subtrees of level W = limit for the children (the qubits of `order`) of the root split.

    CLOSE_LP closures from class_packing.quick with the terms `bank` are tried at depths from `start` on. When start >
    limit, there are none, the last two levels branch with finish_split, and the search gives up after a fixed amount of
    work in stabilizer_moves. Returns the end position in buf, or -1 if the search gives up (full buffer, an odd-weight
    In with zero syndrome, or a node without a decision).
    """
    rows, cols, rank, coords = data
    mapping = geometry[0]
    points = np.empty(limit + 1, np.int64)
    odd = np.zeros(len(rows), np.uint8)
    blocked = np.zeros(len(cols), np.uint8)
    selected = np.zeros((len(cols) + 63) // 64, np.uint64)
    plans = np.empty((limit + 1, 7, 66), np.int32)
    choices = np.empty((limit + 1, 7), np.int32)
    sizes = np.empty(limit + 1, np.int32)
    next_slot = np.empty(limit + 1, np.int32)
    pos = 0
    nodd = 0
    effort = 0
    for root in order:
        depth = 1
        points[0] = root
        blocked[root] = 1
        nodd = flip(cols, rank, selected, odd, root, nodd)
        entering = True
        while depth:
            if entering:
                entering = False
                sizes[depth] = 0
                next_slot[depth] = 0
                if pos + 4096 > len(buf) or (not nodd and depth % 2):
                    return -1
                if depth < limit and nodd:
                    if depth >= start:
                        after = class_packing.quick(bank, points[:depth], blocked, odd, limit - depth, buf, pos, stats)
                        if after > pos:
                            pos = after
                            continue
                    if start > limit and depth + 2 >= limit:
                        check = finish_split(rows, cols, points, depth, odd, blocked, plans[depth])
                    else:
                        before = stats[depth, 2]
                        check = choose(
                            data, geometry, workspace, points[:depth], odd, selected, blocked, plans[depth], stats
                        )
                        effort += stats[depth, 2] - before
                        if start > limit and effort > 800000:
                            return -1
                    if check == -1:
                        return -1
                    if check == -2:
                        pos = stabilize(buf, pos, plans[depth, 0], mapping)
                        continue
                    count = 0
                    for index, site in enumerate(rows[check]):
                        if site < 0:
                            break
                        if blocked[site]:
                            continue
                        value = rank[site] + len(cols) * (plans[depth, index, 1] > 0)
                        slot = count
                        while slot:
                            prev = choices[depth, slot - 1]
                            prior = rank[rows[check, prev]] + len(cols) * (plans[depth, prev, 1] > 0)
                            if prior > value:
                                break
                            choices[depth, slot] = prev
                            slot -= 1
                        choices[depth, slot] = index
                        count += 1
                    sizes[depth] = count
                    buf[pos] = 17
                    pos = put(buf, pos + 1, check)
                    pos = put(buf, pos, count)
                    for slot in range(count):
                        pos = put(buf, pos, plans[depth, choices[depth, slot], 0])
            slot = next_slot[depth]
            if slot == sizes[depth]:
                for index in range(slot):
                    blocked[plans[depth, choices[depth, index], 0]] = 0
                depth -= 1
                nodd = flip(cols, rank, selected, odd, points[depth], nodd)
                continue
            choice = choices[depth, slot]
            next_slot[depth] = slot + 1
            point = plans[depth, choice, 0]
            points[depth] = point
            blocked[point] = 1
            nodd = flip(cols, rank, selected, odd, point, nodd)
            if plans[depth, choice, 1] and nodd and depth + 1 < limit:
                if pos + 512 > len(buf):
                    return -1
                pos = stabilize(buf, pos, plans[depth, choice], mapping)
                nodd = flip(cols, rank, selected, odd, point, nodd)
            else:
                depth += 1
                entering = True
    return pos
