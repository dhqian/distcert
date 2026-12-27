"""Search tree of the triangular colour code prover (triangle). layout() checks that H and G have the same rows and
recovers the lattice coordinates of the faces and qubits and the qubits on one boundary. traverse() writes the tree
below the split on that boundary, with SPLIT_CHECK_ORD on odd checks, CLOSE_STAB when a sum of faces found by
stabilizer_moves makes the selected qubits lighter, and CLOSE_LP over class terms from weight; plans are cached under a
signature of the selected qubits that is invariant under lattice translations."""

import numpy as np
from numba import njit
from .classproof import array_form
from .front.header_fast import put
from . import stabilizer_moves
from . import class_packing


@njit(cache=True)
def row_map(rows, stabs, incidence):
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


@njit(cache=True)
def third(rows, cols, left, right, excluded):
    for site in rows[left]:
        if site < 0:
            break
        if cols[site, 2] < 0 or right not in cols[site]:
            continue
        for face in cols[site]:
            if face != left and face != right and face != excluded:
                return face
    return -1


@njit(cache=True)
def lattice(rows, cols, degree):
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


@njit(cache=True)
def validate(rows, rank, selected, site, indices, used, toggled, touched):
    size = 0
    for index in range(used):
        for point in rows[indices[index]]:
            if point < 0:
                break
            toggled[point] ^= 1
            touched[size] = point
            size += 1
    gain = 0
    highest = len(rank)
    positive = False
    for index in range(size):
        point = touched[index]
        if toggled[point]:
            toggled[point] = 0
            removed = selected[point] or point == site
            gain += 1 if removed else -1
            if rank[point] < highest:
                highest = rank[point]
                positive = not removed
    return gain > 0 or (gain == 0 and positive)


def work(data, capacity=2048):
    rows, cols, rank, coords = data
    cache = (np.zeros(capacity, np.uint64), np.empty((capacity, 4), np.int32), np.empty((capacity, 7, 66), np.int32))
    scratch = (np.zeros(len(cols), np.uint8), np.empty(64 * rows.shape[1], np.int32))
    return stabilizer_moves.workspace((rows, cols), rank, coords), cache, scratch


@njit(cache=True)
def signature(along, height, points):
    origin = along[points[0]]
    key = np.uint64(1 + origin % 6)
    stretch = max(0, (len(points) - 12) // 2)
    for index, site in enumerate(points):
        coord = height[site] * 65536 + along[site] - origin
        if stretch and index >= 3:
            if index < 3 + stretch * 2:
                continue
            coord -= stretch * (9 * 65536 + 3)
        key = (key ^ np.uint64(coord)) * np.uint64(1099511628211)
    return (key ^ (key >> np.uint64(32))) | (np.uint64(1) << np.uint64(63))


@njit(cache=True)
def replay(data, geometry, scratch, entry, pattern, origin, odd, selected, blocked, plans, stretch):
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
        if used and not validate(rows, rank, selected, site, plans[index, 2:], used, *scratch):
            return -1
        if check < 0:
            return -2
    return check


@njit(cache=True)
def unpack(plan, site, low, high, support):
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


@njit(cache=True)
def choose(data, geometry, workspace, points, odd, selected, blocked, plans, stats):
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


@njit(cache=True)
def fresh(data, lookup, scratch, points, odd, selected, blocked, plans, stats):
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
        if used and validate(rows, rank, selected, -1, plans[0, 2:], used, *scratch):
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
                if used and not validate(rows, rank, selected, site, plans[index, 2:], used, *scratch):
                    plans[index, 1] = 0
    return check


@njit(cache=True)
def stabilize(buf, pos, plan, mapping):
    buf[pos] = 36
    pos = put(buf, pos + 1, plan[1])
    for index in range(plan[1]):
        pos = put(buf, pos, mapping[plan[index + 2]])
    return pos


@njit(cache=True)
def flip(cols, selected, odd, site, nodd):
    selected[site] ^= 1
    for row in cols[site]:
        if row < 0:
            break
        odd[row] ^= 1
        nodd += 1 if odd[row] else -1
    return nodd


@njit(cache=True)
def traverse(data, geometry, workspace, order, limit, stats, buf, bank, start):
    rows, cols, rank, coords = data
    mapping = geometry[0]
    points = np.empty(limit + 1, np.int64)
    odd = np.zeros(len(rows), np.uint8)
    blocked = np.zeros(len(cols), np.uint8)
    selected = np.zeros(len(cols), np.uint8)
    plans = np.empty((limit + 1, 7, 66), np.int32)
    choices = np.empty((limit + 1, 7), np.int32)
    sizes = np.empty(limit + 1, np.int32)
    next_slot = np.empty(limit + 1, np.int32)
    pos = 0
    nodd = 0
    for root in order:
        depth = 1
        points[0] = root
        blocked[root] = 1
        nodd = flip(cols, selected, odd, root, nodd)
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
                    check = choose(
                        data, geometry, workspace, points[:depth], odd, selected, blocked, plans[depth], stats
                    )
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
                nodd = flip(cols, selected, odd, points[depth], nodd)
                continue
            choice = choices[depth, slot]
            next_slot[depth] = slot + 1
            point = plans[depth, choice, 0]
            points[depth] = point
            blocked[point] = 1
            nodd = flip(cols, selected, odd, point, nodd)
            if plans[depth, choice, 1] and nodd and depth + 1 < limit:
                if pos + 512 > len(buf):
                    return -1
                pos = stabilize(buf, pos, plans[depth, choice], mapping)
                nodd = flip(cols, selected, odd, point, nodd)
            else:
                depth += 1
                entering = True
    return pos
