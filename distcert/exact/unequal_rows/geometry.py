"""Tables, qubit orders, regions and headers of the unequal_rows search.

coordinates computes a kernel basis with random class hashes, orbit_order orders the qubits orbit by orbit, and build
makes the incidence tables. partitions finds families of disjoint regions, sets of qubits whose complement supports
no nontrivial logical operator (expand), and contacts records which regions each qubit belongs to. header writes a
layout-5 header with extra checks, symmetries and regions.
"""

import numpy as np
from numba.extending import register_jitable
from numba import njit
from ..binary import varint


@njit(cache=True, inline="always")
def count(word):
    word = np.uint64(word)
    word -= (word >> np.uint64(1)) & np.uint64(0x5555555555555555)
    word = (word & np.uint64(0x3333333333333333)) + ((word >> np.uint64(2)) & np.uint64(0x3333333333333333))
    word = (word + (word >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return np.int32((word * np.uint64(0x0101010101010101)) >> np.uint64(56))


@njit(cache=True, inline="always")
def first(word):
    return count((np.uint64(word) & (np.uint64(0) - np.uint64(word))) - np.uint64(1))


@register_jitable(cache=True, no_cfunc_wrapper=True)
def systematic(checks, order, tag):
    size = len(order)
    blocks = (size + 63) // 64
    pos = np.empty(size, np.int32)
    for idx in range(size):
        pos[order[idx]] = idx
    rows = np.zeros((len(checks), blocks), np.uint64)
    pivot = np.full(size, -1, np.int32)
    for row in range(len(checks)):
        for idx in range(1, checks[row, 0] + 1):
            bit = pos[checks[row, idx]]
            rows[row, bit >> 6] |= np.uint64(1) << np.uint64(bit & 63)
        for block in range(blocks):
            while rows[row, block]:
                bit = 64 * block + first(rows[row, block])
                source = pivot[bit]
                if source < 0:
                    pivot[bit] = row
                    break
                for dest in range(block, blocks):
                    rows[row, dest] ^= rows[source, dest]
            if rows[row, block]:
                break
    depth = (min(len(checks), size) + 63) // 64
    vectors = np.zeros((size, depth), np.uint64)
    labels = tag.copy()
    free = np.empty(size, np.uint16)
    core = np.empty(size, np.uint16)
    rank = 0
    dim = 0
    for idx in range(size):
        col = order[idx]
        row = pivot[idx]
        if row < 0:
            free[dim] = col
            dim += 1
            continue
        core[rank] = col
        vectors[col, rank >> 6] |= np.uint64(1) << np.uint64(rank & 63)
        rank += 1
        rows[row, idx >> 6] ^= np.uint64(1) << np.uint64(idx & 63)
        for block in range(idx >> 6, blocks):
            word = rows[row, block]
            while word:
                end = order[64 * block + first(word)]
                labels[end] ^= labels[col]
                for jj in range((rank + 63) >> 6):
                    vectors[end, jj] ^= vectors[col, jj]
                word &= word - np.uint64(1)
    return free[:dim], core[:rank], vectors, labels


@njit(cache=True, no_cfunc_wrapper=True)
def coordinates(checks, random):
    size = len(random)
    free, core, vectors, _ = systematic(checks, np.arange(size, dtype=np.int64), random)
    parity = True
    basis = np.zeros((size, (len(free) + 63) // 64), np.uint64)
    tags = np.zeros(size, np.uint64)
    for idx, col in enumerate(free):
        bit = np.uint64(1) << np.uint64(idx & 63)
        basis[col, idx >> 6] = bit
        tags[col] = random[col]
        weight = 1
        for block in range(vectors.shape[1]):
            word = vectors[col, block]
            weight += count(word)
            while word:
                dest = core[block * 64 + first(word)]
                basis[dest, idx >> 6] |= bit
                tags[dest] ^= random[col]
                word &= word - np.uint64(1)
        if weight & 1:
            parity = False
    return basis, tags, parity, len(core)


def header(ncol, nrow, order, symmetries, extra, areas):
    body = varint(ncol) + varint(nrow) + b"\1"
    for col in order:
        body += varint(col)
    body += varint(len(extra))
    for sources in extra:
        body += varint(len(sources))
        for row in sources:
            body += varint(row)
    body += varint(len(symmetries))
    for perm in symmetries:
        for col in perm:
            body += varint(col)
    body += b"\0" + varint(len(areas))
    for area in areas:
        body += varint(len(area))
        for col in area:
            body += varint(col)
    body += bytes(4)
    return b"FDLB\5" + len(body).to_bytes(4, "little") + body


@njit(cache=True, no_cfunc_wrapper=True)
def adjacency(nrow, ncol, rows, cols, width, degree):
    checks = np.zeros((nrow, width + 1), np.uint16)
    qubits = np.zeros((ncol, degree + 1), np.uint16)
    for idx in range(len(rows)):
        row = rows[idx]
        col = cols[idx]
        checks[row, 0] += 1
        checks[row, checks[row, 0]] = col
        qubits[col, 0] += 1
        qubits[col, qubits[col, 0]] = row
    return checks, qubits


def sparse(matrix):
    rows, cols = np.nonzero(matrix)
    width = int(np.bincount(rows).max(initial=0))
    degree = int(np.bincount(cols).max(initial=0))
    return adjacency(*matrix.shape, rows.copy(), cols.copy(), width, degree)


@register_jitable(cache=True, no_cfunc_wrapper=True)
def share(value, expo):
    if expo == 0.5:
        return np.sqrt(value)
    return value if expo == 1 else value**expo


@njit(cache=True, no_cfunc_wrapper=True)
def orbit_order(checks, qubits, other, group, params):
    size = len(qubits)
    count = group.max() + 1
    order = np.empty(size, np.uint16)
    offsets = np.empty(count + 1, np.int32)
    weights = np.empty(size, np.float64)
    total = np.zeros(len(checks), np.float64)
    value = np.zeros(count, np.float64)
    remain = np.ones(size, np.bool_)
    power, expo, degree_price, other_price = params[:4]
    for col in range(size):
        weights[col] = 2.0 ** (-power * qubits[col, 0])
        for idx in range(1, qubits[col, 0] + 1):
            total[qubits[col, idx]] += weights[col]
    for col in range(size):
        price = degree_price * qubits[col, 0] + other_price * other[col, 0]
        for idx in range(1, qubits[col, 0] + 1):
            price += share(weights[col] / total[qubits[col, idx]], expo)
        value[group[col]] += price
    start = 0
    for step in range(count):
        best = np.argmax(value)
        offsets[step] = start
        value[best] = -1e20
        for col in range(size):
            if group[col] != best:
                continue
            order[start] = col
            start += 1
            remain[col] = False
            for idx in range(1, qubits[col, 0] + 1):
                row = qubits[col, idx]
                before = total[row]
                total[row] -= weights[col]
                for pos in range(1, checks[row, 0] + 1):
                    dest = checks[row, pos]
                    if remain[dest]:
                        value[group[dest]] += share(weights[dest] / total[row], expo) - share(
                            weights[dest] / before, expo
                        )
    offsets[count] = size
    return order, offsets


def parameters(qubits, group):
    if qubits[:, 0].min() <= 1 and group.max() + 1 == len(qubits):
        return np.array([1.25, 0.5, 0.30, 0.0, 0.85, 0.10, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    return np.array([1.0, 1.0, 0.16, 0.0, 1.0, 0.0, 0.0, -0.25, 0.375, 0.0, 0.0, 0.0, 0.0])


@njit(cache=True, no_cfunc_wrapper=True)
def build(checks, qubits, stabs, other, order, params):
    nrow, width = checks.shape
    ncol = len(order)
    ordered = np.zeros_like(checks)
    position = np.zeros_like(qubits, dtype=np.uint32)
    touch = np.zeros((ncol, nrow), np.uint16)
    free = np.zeros(nrow, np.uint32)
    joint = np.zeros((nrow, nrow), np.uint32)
    far = np.zeros((nrow, nrow), np.uint32)
    leaders = np.full(len(stabs), -1, np.int32)
    for col in order:
        for idx in range(1, other[col, 0] + 1):
            row = other[col, idx]
            if leaders[row] < 0:
                leaders[row] = col
        for idx in range(1, qubits[col, 0] + 1):
            row = qubits[col, idx]
            pos = ordered[row, 0]
            bit = 1 << pos
            position[col, idx] = bit
            touch[col, row] = 1 << (idx - 1)
            ordered[row, pos + 1] = col
            ordered[row, 0] += 1
            free[row] |= bit
            for dest in range(1, qubits[col, 0] + 1):
                near = qubits[col, dest]
                if near == row:
                    continue
                joint[row, near] |= bit
                if params[8] == 0:
                    continue
                for end in range(1, checks[near, 0] + 1):
                    hop = checks[near, end]
                    if hop != col:
                        for last in range(1, qubits[hop, 0] + 1):
                            target = qubits[hop, last]
                            if target != row and target != near:
                                far[row, target] |= bit
    price = np.empty(ncol)
    scale = 256.0
    for col in range(ncol):
        price[col] = 2.0 ** (params[4] * (4 - float(qubits[col, 0])) + params[5] * (other[col, 0] - 4.0))
    if params[6] != 0 and nrow:
        totals = np.zeros(nrow)
        for row in range(nrow):
            for idx in range(1, ordered[row, 0] + 1):
                totals[row] += price[ordered[row, idx]]
        mean = max(totals.mean(), 1.0e-10)
        for col in range(ncol):
            for idx in range(1, qubits[col, 0] + 1):
                price[col] *= (totals[qubits[col, idx]] / mean) ** params[6]
    limit = min(12, width - 1)
    cost = np.zeros((nrow, 1 << limit), np.int32)
    for row in range(nrow):
        for mask in range(1, 1 << min(limit, ordered[row, 0])):
            col = ordered[row, first(mask) + 1]
            cost[row, mask] = cost[row, mask & (mask - 1)] + max(1, min(1000000, round(scale * price[col])))
    tuning = np.array(
        [
            round(scale * params[7]),
            round(scale * params[8]),
            int(params[9]),
            round(scale * params[11]),
            int(params[12]),
        ],
        np.int32,
    )
    return (ordered, qubits, position, touch, joint, far, cost, tuning, stabs, other, leaders), free


def allocate(tables, free, limit, order, offsets):
    rows, qubits, position, touch, joint, far, cost, tuning, stabs, other, leaders = tables
    ncol = len(qubits)
    nrow = len(rows)
    depth = limit + 2
    maxodd = min((qubits.shape[1] - 1) * depth, nrow) + 2
    bans = np.zeros(nrow, np.uint32)
    blocked = np.zeros(ncol, np.uint16)
    for row in np.flatnonzero((stabs[:, 0] > 0) & (stabs[:, 0] <= 2)):
        for col in stabs[row, 1 : 1 + int(stabs[row, 0])]:
            if col != leaders[row] or stabs[row, 0] == 1:
                blocked[col] = row + 1
                for idx in range(1, int(qubits[col, 0]) + 1):
                    bans[qubits[col, idx]] |= position[col, idx]
    maxbranch = max(rows.shape[1], 64)
    return (
        np.zeros(5, np.int64),
        order,
        offsets,
        free.copy(),
        bans,
        blocked,
        stabs[:, 0].astype(np.int32),
        np.zeros((depth, maxodd), np.uint16),
        np.zeros(depth, np.int32),
        np.zeros(depth, np.uint16),
        np.zeros((depth, maxbranch), np.uint16),
        np.zeros(depth, np.int32),
        np.zeros(depth, np.int32),
        np.zeros((depth, 2 * depth), np.uint16),
        np.zeros(depth, np.int32),
        np.zeros(ncol + 1, np.uint16),
        np.zeros(depth, np.int32),
        np.zeros(len(offsets), np.int64),
        np.zeros((5, depth, maxodd), np.int64),
        np.zeros((4, max(64, maxodd)), np.int32),
        np.zeros(maxodd, np.int64),
    )


@njit(cache=True, no_cfunc_wrapper=True)
def expand(order, qubits, coords, nrow):
    ncol = len(order)
    pivot = np.full(nrow, -1, np.int32)
    blocks = (nrow + 63) // 64
    values = np.zeros((ncol, blocks + coords.shape[1]), np.uint64)
    selected = np.zeros(ncol, np.uint8)
    for col in order:
        for idx in range(1, qubits[col, 0] + 1):
            row = qubits[col, idx]
            values[col, row >> 6] |= np.uint64(1) << np.uint64(row & 63)
        for block in range(coords.shape[1]):
            values[col, blocks + block] = coords[col, block]
        for block in range(blocks):
            while values[col, block]:
                idx = 64 * block + first(values[col, block])
                src = pivot[idx]
                if src < 0:
                    pivot[idx] = col
                    break
                for pos in range(block, values.shape[1]):
                    values[col, pos] ^= values[src, pos]
            if values[col, block]:
                break
        else:
            for block in range(blocks, values.shape[1]):
                if values[col, block]:
                    selected[col] = 1
                    break
    return selected


@njit(cache=True, no_cfunc_wrapper=True)
def spread(checks, qubits, start, steps):
    state = np.zeros(len(qubits), np.float64)
    state[start] = 1.0
    for step in range(steps):
        result = np.zeros_like(state)
        for row in range(len(checks)):
            val = 0.0
            for idx in range(1, checks[row, 0] + 1):
                val += state[checks[row, idx]]
            if val:
                val /= checks[row, 0]
                for idx in range(1, checks[row, 0] + 1):
                    result[checks[row, idx]] += val
        for col in range(len(qubits)):
            result[col] /= max(1, qubits[col, 0])
        state = result
    return state


def partitions(here, away, trials, maximum):
    sets = []
    for trial in range(trials):
        start = here.order[trial * len(here.order) // trials]
        field = spread(here.checks, here.qubits, int(start), 25)
        taken = np.zeros(len(field), dtype=bool)
        areas = []
        for iteration in range(12):
            order = np.argsort(-field - 2.0 * taken)
            selected = expand(order, here.qubits, away.basis, len(here.checks)).astype(bool)
            if not selected.any() or (taken & selected).any():
                break
            taken |= selected
            areas.append(np.flatnonzero(selected))
        if len(areas) >= 2:
            sets.append(areas)
    sets.sort(key=lambda areas: (-len(areas), sum(map(len, areas))))
    best = []
    groups = []
    index = {}
    for areas in sets:
        if len(groups) >= maximum:
            break
        if len(best) + len(areas) > 63:
            continue
        mask = 0
        for area in sorted(areas, key=len):
            key = area.tobytes()
            if key not in index:
                index[key] = len(best)
                best.append(area)
            mask |= 1 << index[key]
        if mask not in groups:
            groups.append(mask)
    return best, groups


@njit(cache=True, no_cfunc_wrapper=True)
def exclusions(membership, order, narea):
    graph = np.zeros((1 if not narea else len(order), narea), np.int64)
    active = np.zeros(narea, np.int64)
    if narea:
        for idx in range(len(order) - 1, -1, -1):
            hits = membership[order[idx]]
            rest = hits
            while rest:
                active[first(rest)] |= hits
                rest &= rest - 1
            graph[idx] = active
    return graph


def contacts(areas, groups, checks, qubits, order):
    ncol = len(qubits)
    membership = np.zeros(ncol, np.int64)
    for idx, area in enumerate(areas):
        membership[area] |= 1 << idx
    touched = np.zeros(len(checks), np.int64)
    if areas:
        for row, values in enumerate(checks):
            touched[row] = np.bitwise_or.reduce(membership[values[1 : 1 + int(values[0])]])
    reach = np.zeros(ncol, np.int64)
    if areas:
        for col, values in enumerate(qubits):
            reach[col] = np.bitwise_or.reduce(touched[values[1 : 1 + int(values[0])]])
    return (
        membership,
        touched,
        (1 << len(areas)) - 1,
        np.array(groups, np.int64),
        reach,
        exclusions(membership, order, len(areas)),
    )
