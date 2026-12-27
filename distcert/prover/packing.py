"""Packing prover used by runner.solve for many sparse codes. run() orders the qubits by symmetry orbits, writes a
layout-5 header with this order, the symmetries and extra checks (sums of two rows that share a qubit, later also shell
checks from rings, shells_wide or shells6), and proves levels of increasing weight, each starting with SPLIT_SYM over
all symmetries and continuing with the tree search of search.advance. The module also provides helpers used by other
engines, such as the sparse row and column tables (sparse), the peeling order of orbits (peeled) and overlap_rate, which
measures how often two rows share more than one qubit."""

import numpy as np
from numba import njit

from .search import advance, switch, weights
from . import rings
from . import shells_wide
from . import shells6
from . import mixed_weight
from .front.header_fast import body
from .front.sparse.kernels import is_stab
from .bfs_orders.ordering import distances


def encoded(values):
    stream = bytearray()
    for value in values:
        value = int(value)
        while value > 127:
            stream.append(value & 127 | 128)
            value >>= 7
        stream.append(value)
    return bytes(stream)


@njit(cache=True)
def peeling(rlist, clist, members, starts, degree_bias):
    remaining = rlist[:, 0].copy()
    wide = (
        len(remaining) > 0
        and 9 <= remaining[0] <= 16
        and np.all(remaining == remaining[0])
        and np.all(clist[:, 0] == 3)
        and len(rlist) * len(clist) <= 50000000
    )
    sequence = np.arange(len(starts) - 1, dtype=np.int32)
    index = np.full(len(members), -1, np.int32)
    scores = np.zeros(len(sequence), np.int64)
    pending = sequence.copy()
    for number in range(len(sequence)):
        index[members[starts[number]]] = number
    count = len(sequence)
    for step in range(len(sequence)):
        for item in range(count):
            number = pending[item]
            representative = members[starts[number]]
            degree = clist[representative, 0]
            total = 0
            shortest = len(members) + 1
            for pos in range(1, degree + 1):
                width = remaining[clist[representative, pos]]
                total += width
                shortest = min(shortest, width)
            scores[number] = total if wide else (total + shortest * 3) * 1024 // (degree + 3) - degree_bias * degree
        pick = np.argmin(scores)
        sequence[step] = pick
        scores[pick] = 1 << 55
        index[members[starts[pick]]] = -1
        count = 0
        for offset in range(starts[pick], starts[pick + 1]):
            qubit = members[offset]
            for pos in range(1, clist[qubit, 0] + 1):
                row = clist[qubit, pos]
                remaining[row] -= 1
                for slot in range(1, rlist[row, 0] + 1):
                    neighbor = index[rlist[row, slot]]
                    if neighbor >= 0 and scores[neighbor] != 1 << 55:
                        pending[count] = neighbor
                        scores[neighbor] = 1 << 55
                        count += 1
    return sequence


@njit(cache=True)
def tables(rlist, clist, hashes, size):
    length = len(clist)
    pair = np.full((len(rlist), len(rlist)), length, np.int32)
    lookup = np.zeros(size, np.uint64)
    fingerprints = np.zeros(length, np.uint64)
    for qubit in range(length):
        value = np.uint64(0)
        for pos in range(1, clist[qubit, 0] + 1):
            row = clist[qubit, pos]
            value ^= hashes[row]
            for other in range(1, clist[qubit, 0] + 1):
                col = clist[qubit, other]
                pair[row, col] = qubit if pair[row, col] == length else length + 1
        fingerprints[qubit] = value
        slot = np.int64(value) & (size - 1)
        while lookup[slot]:
            slot = (slot + 1) & (size - 1)
        lookup[slot] = value
    return pair, lookup, fingerprints


@njit(cache=True)
def two_steps(rlist, clist):
    paths = np.zeros((len(rlist), len(rlist)), np.int16)
    for row in range(len(rlist)):
        for first in range(1, rlist[row, 0] + 1):
            qubit = rlist[row, first]
            for col in range(1, clist[qubit, 0] + 1):
                mid = clist[qubit, col]
                if mid == row:
                    continue
                for second in range(1, rlist[mid, 0] + 1):
                    dest = rlist[mid, second]
                    if dest != qubit:
                        for index in range(1, clist[dest, 0] + 1):
                            end = clist[dest, index]
                            if end != mid:
                                paths[row, end] += 1
    return paths


@njit(cache=True)
def combinations(clist, pair, multiple):
    rows = len(pair)
    extra = np.zeros((rows * 64, 3), np.int32)
    labels = np.full_like(pair, -1)
    count = 0
    for qubit in range(len(clist)):
        for pos in range(1, clist[qubit, 0] + 1):
            row = clist[qubit, pos]
            for prev in range(1, pos):
                other = clist[qubit, prev]
                first = labels[row, other] < 0 if multiple else pair[row, other] == qubit
                if first and count < len(extra):
                    labels[row, other] = rows + count
                    labels[other, row] = rows + count
                    extra[count, 0] = 2
                    extra[count, 1] = row
                    extra[count, 2] = other
                    count += 1
    return labels, extra[:count].copy()


@njit(cache=True)
def overlap_rate(rows, qubits, columns, checks):
    seen = np.full(len(rows), -1, np.int64)
    repeats = 0
    pairs = 0
    for row in range(len(rows) - 1):
        for pos in range(rows[row], rows[row + 1]):
            bit = qubits[pos]
            for index in range(columns[bit], columns[bit + 1]):
                other = checks[index]
                if other < row:
                    pairs += 1
                    repeats += seen[other] == row
                    seen[other] = row
    return repeats / max(1, pairs)


@njit(cache=True)
def sparse(columns, checks, weights, order):
    rlist = np.zeros((len(weights), weights.max() + 2), np.int32)
    clist = np.zeros((len(order), np.diff(columns).max() + 1), np.int32)
    for bit in order:
        clist[bit, 0] = columns[bit + 1] - columns[bit]
        for index in range(columns[bit], columns[bit + 1]):
            row = checks[index]
            clist[bit, index - columns[bit] + 1] = row
            rlist[row, 0] += 1
            rlist[row, rlist[row, 0]] = bit
    return rlist, clist


def peeled(orbits, bias, rlist, clist):
    starts = np.cumsum([0] + [len(group) for group in orbits])
    order = np.array([bit for group in orbits for bit in group], np.int64)
    seq = peeling(rlist, clist, order, starts, bias)
    orbits[:] = [orbits[idx] for idx in seq]
    return np.array([bit for group in orbits for bit in group], np.int64)


def arrange(check, stab, orbits, bias, rlist, clist):
    order = peeled(orbits, bias, rlist, clist)
    rlist, clist = sparse(*check[2:5], order)
    glist, stabs = sparse(*stab[2:5], order)
    return order, (rlist, clist, glist, stabs)


def prepare(check, stab, orbits, bias=0):
    rows, length = len(check[4]), len(check[2]) - 1
    order, arrays = arrange(check, stab, orbits, bias, *sparse(*check[2:5], np.arange(length)))
    rlist, clist, glist, stabs = arrays
    hashes = np.random.default_rng(762).bit_generator.random_raw(rows)
    pair, lookup, fingerprints = tables(rlist, clist, hashes, 1 << (4 * length).bit_length())
    labels, extra = combinations(clist, pair, bool(shells_wide.compact(rlist, clist)))
    paths = np.empty((0, 0), np.int16) if clist[:, 0].min() == 2 else two_steps(rlist, clist)
    fixed = (rlist, clist, glist, stabs, pair, lookup, fingerprints, paths, labels, extra, rings.empty())
    return order, fixed


def extend(check, fixed, syms=()):
    rows, length = len(check[4]), int(check[4][0])
    arity = shells_wide.compact(*fixed[:2])
    if arity:
        width = min(16, (128 * rows - 2 * len(fixed[9])) // (rows * arity))
        if width >= 2:
            chords = shells_wide.build(*fixed[:2], width, arity)
            if chords[-1]:
                return fixed[:-1] + (chords,)
    if (
        9 <= length <= 16
        and rows * len(fixed[1]) <= 50000000
        and np.all(check[4] == length)
        and np.all(fixed[1][:, 0] == 3)
        and not np.any(np.triu(fixed[4] == len(fixed[1]) + 1, 1))
    ):
        width = min(12, (128 * rows - 2 * len(fixed[9])) // (rows * (length + 1)), (64 * rows - len(fixed[9])) // rows)
        if width >= 2:
            return fixed[:-1] + (rings.canopy(fixed[0], fixed[1], width),)
    if (
        not 6 <= length <= 8
        or np.any(check[4] != length)
        or fixed[1][:, 0].min() != 3
        or rows * len(check[1]) > 24000000
    ):
        return fixed
    width = (128 * rows - 2 * len(fixed[9])) // (rows * length * length)
    if width <= 0:
        return fixed
    qubits = fixed[0][:, 1 : length + 1].flatten().astype(np.int64)
    perms = np.array(syms, np.int64).reshape(len(syms), len(fixed[1]))
    shells = rings.build(check[0], qubits, check[2], check[3], width, perms)
    return fixed[:-1] + (shells,) if shells[-1] else fixed


def header(order, rows, syms, extra, shells):
    refs = shells[0]
    ptr = np.arange(len(extra) + len(refs) + 1, dtype=np.int64) * 2
    ptr[len(extra) :] = 2 * len(extra) + np.arange(len(refs) + 1, dtype=np.int64) * refs.shape[1]
    perms = np.array(syms, np.int64).reshape(len(syms), len(order))
    indices = np.concatenate((extra[:, 1:].flatten(), refs.flatten()))
    payload = body(len(order), rows, order, ptr, indices, perms).tobytes() + bytes(6)
    return b"FDLB\x05" + len(payload).to_bytes(4, "little") + payload


@njit(cache=True)
def toggles(rlist, clist, enabled):
    switches = np.zeros_like(clist)
    masks = np.zeros(len(rlist), np.int32)
    if enabled:
        for bit in range(len(clist)):
            for pos in range(1, clist[bit, 0] + 1):
                row = clist[bit, pos]
                for slot in range(rlist[row, 0]):
                    if rlist[row, slot + 1] == bit:
                        switches[bit, pos] = 0x010101 << slot
        for bit in range(len(clist)):
            switch(bit, clist, switches, masks)
    return switches, masks


def flatten(orbits, order):
    return np.cumsum([0] + [len(group) for group in orbits]), order


def workspace(fixed):
    rlist, clist, glist = fixed[:3]
    rows, length = len(rlist), len(clist)
    stack = np.zeros((length + 2, 4), np.int32)
    children = np.zeros((length + 2, rlist.shape[1] + 1), np.int32)
    free = np.ones(length + 2, np.int8)
    free[length] = 0
    inside = np.zeros(length, np.int8)
    counts = np.zeros(len(glist), np.int32)
    syndrome = np.zeros(rows, np.int32)
    positions = np.full(rows, -1, np.int32)
    state = np.zeros(7, np.int64)
    value = np.zeros(1, np.uint64)
    pair = fixed[4]
    if rows <= 256 and shells_wide.compact(rlist, clist):
        neighbors = np.zeros((rows, 4), np.uint64)
    elif rows <= 8 * 64 and clist[:, 0].max() >= 4 and not np.any(np.triu(pair == length + 1, 1)):
        neighbors = np.zeros((rows, 8), np.uint64)
    elif (
        8 * 64 < rows <= 12 * 64
        and clist[:, 0].min() == 2
        and clist[:, 0].max() >= 4
        and not np.any(np.triu(pair == length + 1, 1))
    ):
        neighbors = np.zeros((rows, 12), np.uint64)
    else:
        neighbors = np.zeros((0, 8), np.uint64)
    return (
        stack,
        children,
        free,
        inside,
        counts,
        syndrome,
        positions,
        state,
        value,
        neighbors,
        *toggles(rlist, clist, fixed[-1][-1] > 0),
    )


def level(ctx, target, fixed, orbits, stabspace, buf, params, limit=None, finish=True):
    mem = workspace(fixed) + (weights(*fixed[:3], params),)
    inside = mem[3]
    if isinstance(orbits, list):
        orbits = flatten(orbits, np.concatenate(orbits).astype(np.int64))
    temp = np.empty(stabspace.shape[1], np.uint64)
    offset = 0
    volume = 0
    while True:
        status, offset = advance(orbits, target, fixed, mem, buf, offset, params)
        if limit is not None and mem[7][4] >= limit:
            return False, mem[7][4], volume + offset
        if status == 0:
            break
        if status == 1:
            volume += offset
            if ctx is not None:
                ctx.proof(buf[:offset].tobytes())
            offset = 0
            if ctx is not None and ctx.time_left() < 0:
                ctx.proof(b"\x03")
                return False, mem[7][4], volume
        elif status == 2:
            if not is_stab(inside, stabspace, temp):
                if ctx is not None:
                    ctx.proof(buf[:offset].tobytes() + b"\x03")
                return False, mem[7][4], volume + offset
    if ctx is not None:
        ctx.proof(buf[:offset].tobytes() + (b"\x02" if finish else b""))
    return True, mem[7][4], volume + offset


def parameters(fixed):
    degrees = fixed[1][:, 0]
    # empirical settings of the packing search, adjusted below to the column weights
    params = np.array([1, 0, 1, 0, 2, 3, 1, 0, 0, 0, 0], np.int32)
    if degrees.min() == degrees.max() == 3:
        params[3] = 20
        if fixed[0][:, 0].mean() * 64 < len(fixed[0]):
            params[1:4] = [10, 0, 8]
    elif degrees.min() >= 4:
        params[1:4] = [-5, 1, 6]
        params[9] = 1
        if fixed[2][:, 0].mean() > 7:
            params[2] = 0
            params[8] = 6
    elif degrees.min() == 3:
        params[3] = 5
    if fixed[2][:, 0].mean() <= 7:
        params[7] = 95
        if degrees.min() == 3:
            params[8] = 2
            if degrees.max() == 3:
                params[1], params[3] = -2, 0
        elif degrees.min() >= 4:
            params[1], params[3] = -2, 0
    if degrees.min() >= 4 or params[1] > 0:
        params[10] = 2
    elif degrees.min() == 3 and degrees.max() > 3:
        params[10] = 1
        if fixed[0][:, 0].min() >= 9:
            params[1:4] = [-7, 0, 5]
            params[8] = 6
            params[10] = 2
    if degrees.min() <= 2 or (degrees.min() >= 4 and params[7]):
        params[2] = 0
    elif params[2]:
        params[2] = 2
    if fixed[-1][-1] <= -100:
        params[5] = 1
    elif fixed[-1][-1] < 0:
        params[5] = 2
    arity = shells_wide.compact(*fixed[:2])
    if arity:
        if np.any(np.triu(fixed[4] == len(degrees) + 1, 1)):
            params[6] = 4
        params[9] = 4
        if arity == 7:
            params[3] = 2
            params[8] = int(params[6] == 4)
    if (
        degrees.min() == degrees.max() == 4
        and fixed[2][:, 0].mean() > 7
        and len(fixed[0]) <= 512
        and len(fixed[9]) == 6 * len(degrees)
        and not fixed[-1][-1]
    ):
        params[6] = 2
        params[9] = 0
    return params


def prefix_jump(history, broad, narrow, upper, now):
    current, count, cost = history[-1]
    if broad and current == 7 and now < 0.025 and 500 <= count <= 3400:
        budget = (0.097 - now) / (0.77e-6 if count >= 2000 else 0.96e-6)
        for jump, scale in ((5, 72), (4, 33), (3, 14)):
            if current + jump < upper and count * scale < budget:
                return jump
    if narrow and len(history) >= 2:
        prev, nodes, _ = history[-2]
        slope = (count / max(1, nodes)) ** (1 / (current - prev))
        if now < 0.032 and 1850 <= count <= 5000:
            for jump in (4, 3):
                if current + jump < upper and count * max(2.09, slope) ** jump * 1.32e-6 < 0.1 - now:
                    return jump
        if current - prev >= 3 and len(history) >= 3 and now < 0.15 and current + 3 < upper:
            old, base, _ = history[-3]
            prior = (nodes / max(1, base)) ** (1 / (prev - old))
            if 0.74 * slope < prior < 1.35 * slope and max(cost, count * 1.65e-6) * slope**3 < 0.88 * (1 - now):
                return 3
    return 0


def light_jump(history, upper, now):
    current, count, cost = history[-1]
    if len(history) < 2 or current + 4 >= upper or now >= 0.1 or count < 12000:
        return False
    prev, prior, _ = history[-2]
    growth = (count / max(1, prior)) ** (2 / (current - prev))
    estimate = max(cost, count * 1e-6) * growth**2 * 1.2
    return 3.5 < growth < 5.6 and estimate < 0.98 - now


def run(ctx, check, stab, groups, syms, basis, target, step, schedule=None, previous_header=None):
    list_groups = groups.copy()
    degrees = np.diff(check[2])
    uniform = not np.ptp(check[4])
    broad = step == 1 and uniform and degrees.min() == 3 and degrees.max() >= 6
    narrow = step == 1 and uniform and degrees.min() >= 4 and np.ptp(degrees) and len(groups) <= 8
    ragged = (
        step == 1
        and not uniform
        and degrees.min() == 1
        and degrees.max() >= 4
        and np.mean(degrees) >= 3
        and len(groups) == len(degrees)
    )
    light = (
        step == 1
        and not uniform
        and degrees.min() == 2
        and degrees.max() >= 4
        and len(groups) < len(degrees)
        and not overlap_rate(*check[:4])
    )
    biased = broad or narrow or ragged
    delay = step == 2 and uniform and check[4][0] == 8 and degrees.min() == 3
    order, fixed = prepare(check, stab, list_groups, 2048 if biased else 0)
    layout = flatten(list_groups, order)
    payload = header(order, len(fixed[0]), syms, *fixed[9:])
    params = parameters(fixed)
    buf = np.empty(1 << 19, np.uint8)
    if ctx is None:
        is_stab(np.zeros(len(order), np.int8), basis, np.empty(basis.shape[1], np.uint64))
        level(ctx, target, fixed, layout, basis, buf, params)
        return
    relay = (
        narrow
        and degrees.min() == 4
        and len(fixed[0]) <= 512
        and not fixed[-1][-1]
        and len(fixed[9]) == int(degrees.astype(np.int64) @ (degrees - 1)) // 2
    )
    if relay:
        for idx, group in enumerate(list_groups):
            depth = distances(int(group[0]), *check[:4], *stab[:4])
            list_groups[idx] = np.asarray(group)[np.argsort(depth[group], kind="stable")]
        order = np.concatenate(list_groups).astype(np.int64)
        fixed = (*sparse(*check[2:5], order), *sparse(*stab[2:5], order), *fixed[4:])
        layout = flatten(list_groups, order)
        payload = header(order, len(fixed[0]), syms, *fixed[9:])
        params[6], params[8], params[9] = 2, -2, 0
    if payload != previous_header:
        ctx.proof(payload)
    root = encoded((19, len(syms), *range(len(syms))))
    ctx.log("packing", len(groups), step, params, ctx.elapsed())
    history = []
    arity = shells_wide.compact(*fixed[:2])
    compete = not biased and not light and len(groups) > 8 and np.ptp(degrees) > 0
    if delay and degrees.max() == 5 and np.all((degrees == 3) | (degrees == 5)):
        compete = False
    threshold = 5400 if check[4][0] in (6, 7) else 42000
    if arity == 7:
        threshold = 780000
    if relay:
        target = max(target, min(10, ctx.upper_bound - 1))
    reset_visits = 0
    bridge = False
    preview = None
    while target < min(125, ctx.upper_bound) and ctx.time_left() > 0.01:
        start = ctx.elapsed()
        ctx.proof(encoded((1, target)) + root)
        active = params
        if preview is not None:
            active = params.copy()
            active[5], active[9] = 1, 0
        elif (narrow or light or ragged) and start < 0.08:
            active = params.copy()
            active[7] = 0
            if ragged:
                active[3], active[10] = 6, 2
        current = preview if preview is not None else fixed
        success, nodes, volume = level(ctx, target, current, layout, basis, buf, active)
        ctx.log("pack", target, nodes, volume, ctx.elapsed())
        if not success:
            return
        history.append((target, nodes, ctx.elapsed() - start))
        restore = preview is not None
        preview = None
        if bridge:
            bridge = False
            target += 1
            continue
        if reset_visits and len(history) == 1:
            estimate = max(nodes * 2.7e-6, ctx.elapsed() - start) * 14.6
            if target + 5 < ctx.upper_bound and nodes < reset_visits * 0.62 and ctx.elapsed() + estimate < 0.975:
                bridge = True
                target += 4
                continue
        if (
            broad
            and arity == 7
            and len(degrees) <= 12 * 64
            and (target >= 12 or (target == 10 and nodes * 12e-6 < 0.088 - ctx.elapsed() and ctx.upper_bound > 13))
            and target + 1 < ctx.upper_bound
            and not fixed[-1][-1]
            and np.all(check[4] == 9)
            and degrees.max() == 6
            and np.all((degrees == 3) | (degrees == 6))
        ):
            return mixed_weight.run(ctx, fixed, groups, syms, target, nodes)
        if compete and nodes >= 1800:
            compete = False
            candidates = groups.copy()
            proposal, arrays = arrange(check, stab, candidates, 2048, *fixed[:2])
            if not np.array_equal(order, proposal) and not fixed[-1][-1]:
                alternative = arrays + fixed[4:]
                alternate_layout = flatten(candidates, proposal)
                ok, visits, size = level(None, target, alternative, alternate_layout, basis, buf, params, nodes)
                ctx.log("orbit trial", nodes, visits, ok, ctx.elapsed())
                if ok and visits * 16 + size < 0.89 * (nodes * 16 + volume):
                    order, fixed, layout = proposal, alternative, alternate_layout
                    ctx.proof(header(order, len(fixed[0]), syms, *fixed[9:]))
                    history.clear()
        defer = delay and nodes < 200000 and ctx.elapsed() < 0.65
        if defer and len(groups) > 8 and history and light_jump(history, ctx.upper_bound, ctx.elapsed()):
            target += 4
            continue
        if (
            not defer
            and params[5] >= 0
            and not fixed[-1][-1]
            and nodes >= threshold
            and target + step < ctx.upper_bound
        ):
            if (
                delay
                and degrees.max() == 5
                and np.all((degrees == 3) | (degrees == 5))
                and len(groups) > 8
                and len(check[4]) * len(degrees) <= 8_000_000
                and not np.any(np.triu(fixed[4] == len(degrees) + 1, 1))
            ):
                from . import packing_deg53

                plan = packing_deg53.prepare(check, stab, groups, syms, fixed)
                if plan is not None:
                    resume = packing_deg53.run(ctx, plan, basis, target + step, buf, root, params)
                    if resume is None:
                        return
                    target = resume - step
                    ctx.proof(header(order, len(fixed[0]), syms, *fixed[9:]))
            fixed = extend(check, fixed, syms)
            if fixed[-1][-1]:
                if fixed[-1][-1] < 0:
                    params = parameters(fixed)
                ctx.proof(header(order, len(fixed[0]), syms, *fixed[9:]))
                restore = False
                ctx.log("shell", len(fixed[-1][0]), ctx.elapsed())
                if arity != 7:
                    if (
                        step == 1
                        and uniform
                        and np.ptp(degrees)
                        and not biased
                        and ctx.elapsed() < 0.18
                        and nodes > 20000
                    ):
                        reset_visits = nodes
                    history.clear()
            else:
                params[5] = -1
        if restore:
            ctx.proof(payload)
        if step == 1 and schedule and history:
            if (light or ragged or (broad and arity == 6)) and target < 7 < ctx.upper_bound:
                target = 7
                continue
            if target == 7 and ctx.elapsed() < 0.035:
                if light and target + 7 < ctx.upper_bound and 800 < nodes < 3000:
                    target += 7 if nodes * 31e-6 < 0.097 - ctx.elapsed() else 6
                    continue
                if (ragged or (broad and arity == 6)) and target + 5 < ctx.upper_bound and 1000 < nodes < 3000:
                    if (
                        broad
                        and arity == 6
                        and not fixed[-1][-1]
                        and nodes * 29e-6 < 0.099 - ctx.elapsed()
                        and 2 * len(fixed[9]) + 24 * len(fixed[0]) <= 128 * len(fixed[0])
                    ):
                        early_shells = shells6.sample(*fixed[:2], 4)
                        if early_shells is not None:
                            preview = fixed[:-1] + (early_shells,)
                            ctx.proof(header(order, len(fixed[0]), syms, *preview[9:]))
                            target += 5
                            continue
                    scale = 36e-6 if ragged else 34e-6
                    target += 5 if nodes * scale < 0.099 - ctx.elapsed() else 4
                    continue
            if light and target == 14 and target + 3 < ctx.upper_bound and ctx.elapsed() < 0.15:
                if 9.1 * max(nodes * 1.08e-6, history[-1][2]) < 0.97 - ctx.elapsed():
                    target += 3
                    continue
            if biased and ctx.elapsed() < 0.15:
                if (
                    relay
                    and 1800 <= nodes <= 5000
                    and target + 4 < ctx.upper_bound
                    and len(history) >= 2
                    and target - history[-2][0] == 2
                ):
                    growth = (nodes / max(1, history[-2][1])) ** 0.5
                    cost = max(nodes * 25e-6, nodes * max(2.0, growth) ** 4 * 1.5e-6)
                    if cost < 0.097 - ctx.elapsed():
                        target += 4
                        continue
                if (
                    relay
                    and len(history) >= 2
                    and target - history[-2][0] >= 3
                    and target + 3 < ctx.upper_bound
                    and nodes * 20e-6 < 0.96 - ctx.elapsed()
                    and history[-1][2] * 10 < 1 - ctx.elapsed()
                ):
                    target += 3
                    continue
                jump = prefix_jump(history, broad, narrow, ctx.upper_bound, ctx.elapsed())
                if jump:
                    target += jump
                    continue
            target = schedule(history, step, ctx.upper_bound, ctx)
            current, count, cost = history[-1]
            if relay and not fixed[-1][-1] and len(history) >= 2 and current + 3 == ctx.upper_bound:
                prev, prior, _ = history[-2]
                rate = (count / max(1, prior)) ** (1 / (current - prev))
                if 0.18 < ctx.elapsed() < 1 and max(cost, count * 1.77e-6) * rate**2 < 3.16 - ctx.elapsed():
                    target = current + 2
            if arity == 7 and not fixed[-1][-1] and current + 2 < ctx.upper_bound:
                if (
                    current % 2 == 0
                    and current + 3 < ctx.upper_bound
                    and ctx.elapsed() < 0.10
                    and 0.45 < count * 23e-6 < 0.96 - ctx.elapsed()
                ):
                    target = current + 3
                elif 0.045 < ctx.elapsed() < 0.16 and 40000 < count < 105000:
                    target = current + 2
                elif count > 200000:
                    target = current + 1
            if arity == 7 and fixed[-1][-1] < -100 and current + 2 < ctx.upper_bound:
                if current + 3 == ctx.upper_bound:
                    if ctx.elapsed() < 4 or max(count * 1.55e-6, cost) * 9.35 < 1.05 * ctx.time_left():
                        target = current + 2
                    else:
                        target = current + 1
                elif count < 1200000 and ctx.elapsed() < 1.85:
                    target = current + 2
                else:
                    target = current + 1
            elif (
                arity == 6
                and fixed[-1][-1] < -100
                and current + 4 < ctx.upper_bound
                and 1 < ctx.elapsed() < 2
                and max(cost, count * 1.5e-6) * 7 < 10 - ctx.elapsed()
            ):
                target = current + 2
            elif fixed[-1][-1] < -100 and len(history) >= 2 and current + 3 == ctx.upper_bound:
                current, count, cost = history[-1]
                previous, prior, _ = history[-2]
                growth = (count / max(1, prior)) ** (2 / (current - previous))
                for layer, earlier, _ in reversed(history[:-1]):
                    if current - layer == 2:
                        growth = count / max(1, earlier)
                        break
                estimate = max(cost, count * 1.8e-6) * growth
                if (
                    estimate * 1.34 < 0.95 * ctx.time_left()
                    and ctx.elapsed() + max(cost, count * 1.45e-6) * growth**0.5 < 30
                ):
                    target = current + 1
                elif estimate < 0.92 * ctx.time_left():
                    target = current + 2
                elif count > 200000:
                    target = current + 1
        else:
            target += step
