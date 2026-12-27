"""Lower-bound prover for codes whose H and G both have row weight 6 and column weight 3 and whose checks pairwise share
at most one qubit; the runner uses it when such a code has at most eight symmetry orbits. It writes layout-5 headers
whose extra checks come from expansion, starts every level with SPLIT_SYM over all symmetries and runs the compiled
level searches of compact or deg3_w6_extra (bitmasks) or lattice (index tables, for codes too large for bitmasks),
choosing the qubit order and the extra checks from the node counts of trial levels."""

import numpy as np
from numba import njit

from . import compact
from . import deg3_w6_extra
from . import lattice
from .expansion import shells, empty_shells, build_masks, WIDTHS, mask_width
from .expansion import candidates, paired_shells
from .front.header_fast import body


def var(value):
    value = int(value)
    if value < 128:
        return bytes((value,))
    return bytes(((value & 127) + 128,)) + var(value >> 7)


def seq(values):
    return b"".join(map(var, values))


def header(layout, order, syms, extras):
    points, terms, generators, rest = layout
    size = len(points) + len(rest)
    rows = size // 2
    order = np.concatenate((points[order], rest))
    perms = np.asarray(syms, np.int64).reshape(len(syms), size)
    if len(extras) == 3:
        refs, pairs, ranking = extras
        ptr = 2 * np.arange(len(refs) + len(pairs) + 1, dtype=np.int64)
        ptr[len(pairs) :] = pairs.size + 6 * np.arange(len(refs) + 1)
        indices = terms[np.concatenate((pairs.ravel(), refs[ranking].ravel()))]
    elif extras:
        refs, pairs = extras
        ptr = 6 * np.arange(len(refs) + len(pairs) + 1, dtype=np.int64)
        ptr[len(refs) :] = refs.size + 2 * np.arange(len(pairs) + 1)
        indices = terms[np.concatenate((refs.ravel(), pairs.ravel()))]
    else:
        ptr, indices = np.zeros(1, np.int64), np.empty(0, np.int32)
    data = body(size, rows, order, ptr, indices, perms).tobytes() + bytes(6)
    return b"FDLB\x05" + len(data).to_bytes(4, "little") + data


def basis(matrix):
    pivots = {}
    for block in np.packbits(matrix, axis=1, bitorder="little"):
        row = int.from_bytes(block, "little")
        while row:
            lead = row.bit_length()
            if lead not in pivots:
                pivots[lead] = row
                break
            row ^= pivots[lead]
    return pivots


def contains(pivots, target):
    while target:
        leader = pivots.get(target.bit_length())
        if leader is None:
            return False
        target ^= leader
    return True


@njit(cache=True)
def tables(columns, order):
    rtab = np.zeros((len(order) // 2, 7), np.int32)
    ctab = np.empty((len(order), 4), np.int32)
    bits = np.empty((len(order), 3), np.int64)
    for point in order:
        ctab[point, 0] = 3
        for index in range(3):
            row = columns[3 * point + index]
            count = rtab[row, 0]
            bits[point, index] = 1 << count
            ctab[point, index + 1] = row
            rtab[row, 0] = count + 1
            rtab[row, count + 1] = point
    return rtab, ctab, bits


@njit
def influence(hrows, hcols):
    height = len(hrows)
    score = np.zeros((height, height), np.int32)
    for row in range(height):
        for slot in range(1, hrows[row, 0] + 1):
            bit = hrows[row, slot]
            for idx in range(1, hcols[bit, 0] + 1):
                other = hcols[bit, idx]
                if other == row:
                    continue
                score[row, other] += 65536
                for loc in range(1, hrows[other, 0] + 1):
                    point = hrows[other, loc]
                    if point == bit:
                        continue
                    for edge in range(1, hcols[point, 0] + 1):
                        dest = hcols[point, edge]
                        if dest != other:
                            score[row, dest] += 1
    return score


@njit(cache=True)
def rank_cost(hrows, hcols, paths, root, active):
    rows = len(hrows)
    result = np.zeros((rows, rows + 2), np.int32)
    triangles = False
    for row in range(rows):
        for other in range(rows):
            if paths[row, other] >= 65536 and paths[row, other] & 65535:
                triangles = True
    result[0, -1] = int(not triangles)
    radial = distances(hrows, hcols, root)
    third = np.zeros((rows, rows), np.int32)
    for row in range(rows):
        if active:
            for slot in range(1, 7):
                result[row, -2] -= 2 * radial[hrows[row, slot]]
            for slot in range(1, 7):
                point = hrows[row, slot]
                for index in range(1, 4):
                    neighbor = hcols[point, index]
                    if neighbor != row:
                        for other in range(rows):
                            third[row, other] += paths[neighbor, other] & 65535
            for other in range(rows):
                third[row, other] -= 10 * (paths[row, other] >> 16) + (paths[row, other] & 65535)
    fourth = np.empty(rows, np.int32)
    for row in range(rows):
        if active:
            fourth.fill(0)
            for slot in range(1, 7):
                point = hrows[row, slot]
                for index in range(1, 4):
                    neighbor = hcols[point, index]
                    if neighbor != row:
                        for other in range(rows):
                            fourth[other] += third[neighbor, other]
        for other in range(rows):
            direct = paths[row, other] >> 16
            short = paths[row, other] & 65535
            cost = -32 * direct + 8 * short
            if active:
                if not triangles:
                    extra = fourth[other] - third[row, other] - 10 * short
                    cost = -8 * direct + 3 * short + 2 * third[row, other] + int(np.rint(0.3 * extra))
                    cost -= 5 * max(0, short - 1)
                else:
                    extra = fourth[other] - third[row, other] - 10 * short
                    cost = -4 * direct + 3 * short + int(np.rint(0.3 * extra))
                    if direct == 0 and short == 0:
                        cost += 2 * min(7, third[row, other])
            result[row, other] = cost
    return result


@njit(cache=True)
def neighbors(hrows, hcols):
    near = np.empty((len(hrows), 12), np.int32)
    for row in range(len(hrows)):
        offset = 0
        for slot in range(1, 7):
            bit = hrows[row, slot]
            for pos in range(1, 4):
                other = hcols[bit, pos]
                if other != row:
                    near[row, offset] = other
                    offset += 1
    return near


@njit(cache=True)
def no_triangle(near):
    seen = np.full(len(near), -1, np.int32)
    for row in range(len(near)):
        for slot in range(12):
            seen[near[row, slot]] = row
        for slot in range(12):
            other = near[row, slot]
            for pos in range(12):
                if seen[near[other, pos]] == row and near[other, pos] != near[row, slot ^ 1]:
                    return False
    return True


@njit(cache=True)
def advance(near, current, previous, scale):
    result = np.empty_like(current)
    for row in range(len(near)):
        for col in range(current.shape[1]):
            result[row, col] = -current[row, col] - scale * previous[row, col]
        for slot in range(12):
            other = np.uint32(near[row, slot])
            for col in range(current.shape[1]):
                result[row, col] += current[other, col]
    return result


@njit(cache=True)
def prices(hrows, hcols, root):
    rows = len(hrows)
    near = neighbors(hrows, hcols)
    opened = no_triangle(near)
    radial = distances(hrows, hcols, root)
    direct = np.zeros((rows, rows), np.int16)
    second = np.zeros_like(direct)
    for row in range(rows):
        for slot in range(12):
            other = near[row, slot]
            direct[row, other] = 1
            for pos in range(12):
                target = near[other, pos]
                if target != row and target != near[row, slot ^ 1]:
                    second[row, target] += 1
    third = advance(near, second, direct, 10)
    fourth = advance(near, third, second, 10)
    result = np.empty((rows, rows + 2), np.int32)
    for row in range(rows):
        offset = 0
        for slot in range(1, 7):
            offset -= 2 * radial[hrows[row, slot]]
        result[row, -2] = offset
        result[row, -1] = int(opened)
        for col in range(rows):
            amount = int(np.rint(0.3 * fourth[row, col])) + 3 * second[row, col]
            if opened:
                amount += -8 * direct[row, col] + 2 * third[row, col] - 5 * max(0, second[row, col] - 1)
            else:
                amount -= 4 * direct[row, col]
                amount += int(not (direct[row, col] or second[row, col])) * 2 * min(7, third[row, col])
            result[row, col] = amount
    return result


def prepare(check, stab, syms, groups, order, layout):
    rows, size = len(order) // 2, len(order)
    hrows, hcols, bits = tables(check, order)
    grow, gcol, _ = tables(stab, order)
    ranks = order.argsort()
    orbits = [sorted(group, key=ranks.__getitem__) for group in groups]
    orbits.sort(key=lambda group: ranks[group[0]])
    orbit = np.array([point for group in orbits for point in group], np.int32)
    roots = np.array([0] + list(map(len, orbits)), np.int32).cumsum(dtype=np.int32)
    rng = np.random.default_rng(92)
    key = rng.integers(0, 1 << 64, rows + 1, dtype=np.uint64)
    key[0] = 0
    cols = hcols[:, 1:] + 1
    cols[np.arange(cols.shape[1]) >= hcols[:, :1]] = 0
    hashes = np.bitwise_xor.reduce(key[cols], axis=1)
    filt = np.zeros(1 << 17, np.uint8)
    filt[hashes & (len(filt) - 1)] = 1
    words = mask_width(size)
    if words and len(groups) <= 4:
        paths = prices(hrows, hcols, int(orbit[0]))
    else:
        paths = influence(hrows, hcols) if rows * rows <= 20000000 else np.empty((0, 0), np.int32)
        if words:
            paths = rank_cost(hrows, hcols, paths, int(orbit[0]), False)
    graph = hrows, hcols, bits, grow, gcol, roots, orbit, hashes, filt, paths
    if mask_width(size):
        graph += (layout[:3],)
    prefix = seq([19, len(syms), *range(len(syms))])
    return graph, prefix, empty_shells()


def fresh(graph, limit, words, specialized=False):
    hrows, hcols, _, grow = graph[:4]
    size, rows = len(hcols), len(hrows)
    avail = (1 << hrows[:, 0].astype(np.int64)) - 1
    free = np.full(words, -1, np.int64) if words else np.ones(size, np.uint8)
    odd = np.empty(rows, np.int32)
    pos = np.full(rows, -1, np.int32)
    remaining = grow[:, 0].copy()
    ban = np.zeros(size, np.int32)
    stack = np.zeros((limit + 2, limit + 38 if words else 36), np.int64)
    support = np.empty(limit + 2, np.int32)
    info = np.zeros(3, np.int64)
    target = np.zeros(1, np.uint64)
    state = avail, free, odd, pos, remaining, ban, stack, support, info, target
    capacity = max((192 if words < 16 else 96) * limit if specialized else 6, rows)
    scratch = (
        np.empty(256, np.int32),
        np.zeros(size, np.int64),
        np.zeros(max(rows, limit), np.int32),
        np.empty((8, capacity), np.int64),
        np.zeros(words, np.int64),
    )
    if words:
        scratch += ((None,) * words,)
    return state, scratch


def specialize(graph, extras):
    points, terms, gens = graph[-1]
    codes = (
        (terms & 127)
        | ((terms >= 128) * 128)
        | ((terms >> 7 & 127) << 8)
        | ((terms >= 16384) * 32768)
        | ((terms >> 14) << 16)
    )
    codes |= (1 + (terms >= 128).astype(np.int32) + (terms >= 16384)) << 24
    graph = (*graph[:-1], (points, codes.astype(np.int32), gens))
    extras = (*extras[:5], cutouts(graph[1], extras[2], graph[0], extras[4]))
    return graph, extras


def level(ctx, stab, cache, setup, buf, limit, policy):
    graph, prefix, extras = setup
    words = mask_width(len(graph[1]))
    traverse = compact.traverse if words else lattice.traverse
    specific = words and len(extras[0]) and limit >= 20 and policy[16]
    if specific and words in (WIDTHS[0], WIDTHS[-1]):
        words = 24 if words == WIDTHS[-1] else WIDTHS[1]
        size = len(extras[2]) * words
        storage = np.zeros(size + 7, np.int64)
        offset = (-storage.__array_interface__["data"][0] // 8) & 7
        masks = storage[offset : offset + size].reshape(-1, words)
        masks[:, : extras[2].shape[1]] = extras[2]
        extras = (*extras[:2], masks, *extras[3:])
    state, scratch = fresh(graph, limit, words, specific)
    if specific:
        traverse = deg3_w6_extra.traverse
        graph, extras = specialize(graph, extras)
        if policy[16] == 2:
            partial, near = extras[5]
            masks = candidates(graph)[1]
            if masks.shape[1] < words:
                masks = np.pad(masks, ((0, 0), (0, words - masks.shape[1])))
            extras = (*extras[:5], (np.vstack((partial, masks)), near))
    block = b"\1" + var(limit) + prefix
    while True:
        end, reason = traverse(limit, graph, state, scratch, buf, policy, extras)
        data = block + buf[:end].tobytes()
        block = b""
        if reason == 2:
            if not cache:
                cache.append(basis(stab))
            support = state[-3][: state[-2][0]]
            if words:
                support = graph[-1][0][support]
            if not contains(cache[0], sum(1 << int(bit) for bit in support)):
                ctx.proof(data + b"\3")
                return -1
        if data:
            ctx.proof(data)
        if reason == 1:
            return int(state[-2][2]) + 1
        if ctx.time_left() < 0.005:
            ctx.proof(b"\3")
            return -1


@njit(cache=True)
def cutouts(cols, masks, rows, pairs):
    partial = np.empty((4 * len(cols) + 12 * len(rows), masks.shape[1]), np.int64)
    for bit in range(len(cols)):
        for slot in range(1, 4):
            row = cols[bit, slot]
            for word in range(masks.shape[1]):
                partial[bit * 4 + slot, word] = masks[row, word]
            partial[bit * 4 + slot, bit >> 6] ^= 1 << (bit & 63)
    near = np.zeros((len(rows) * 6, 4), np.int32)
    for row in range(len(rows)):
        for slot in range(6):
            key = row * 6 + slot
            bit = rows[row, slot + 1]
            side = 0
            for idx in range(1, 4):
                nbr = cols[bit, idx]
                if nbr != row:
                    near[key, side] = nbr
                    near[key, side + 2] = pairs[row, nbr]
                    partial[4 * len(cols) + 2 * key + side] = partial[4 * bit + idx]
                    side += 1
    return partial, near


@njit
def distances(hrows, hcols, root):
    queue = np.empty(len(hcols), np.int32)
    result = np.full(len(hcols), len(hcols), np.int32)
    result[root] = 0
    queue[0] = root
    head = 0
    tail = 1
    while head < tail:
        point = queue[head]
        head += 1
        for slot in range(1, hcols[point, 0] + 1):
            row = hcols[point, slot]
            for index in range(1, hrows[row, 0] + 1):
                other = hrows[row, index]
                if result[other] == len(hcols):
                    result[other] = result[point] + 1
                    queue[tail] = other
                    tail += 1
    return result


class Sample:
    def __init__(self, ctx):
        self.time_left = ctx.time_left

    def proof(self, data):
        pass


def choose(ctx, layout, stab, sources, syms, groups, setup, cache, buf, limit, policy):
    sample = Sample(ctx)
    best = level(sample, stab, cache, setup, buf, limit, policy) * 0.97
    chosen = setup
    head = None
    costs = np.zeros(len(layout[0]), np.int32)
    costs[groups[0]] = 1
    graph = setup[0]
    started = ctx.elapsed()
    for group in groups[:4]:
        root = group[0]
        for ascending in (True, False):
            if ctx.elapsed() - started > 1.6 or ctx.time_left() < 20:
                break
            if ascending:
                values = distances(graph[3], graph[4], root)
            else:
                values = -2 * distances(graph[0], graph[1], root) - costs
            values[root] = -3 * len(costs)
            order = values.argsort(kind="stable").astype(np.int32)
            test, prefix, blank = prepare(*sources, syms, groups, order, layout)
            prior = np.zeros_like(setup[2][5])
            policy[4] = 1
            count = level(sample, stab, cache, (test, prefix, (*blank[:5], prior)), buf, limit - 2, policy)
            policy[4] = 0
            if count < 0:
                break
            extra, table = shells(test, 2, prior, full_rows=len(stab))
            option = test, prefix, table
            count = level(sample, stab, cache, option, buf, limit, policy)
            if 0 < count < best:
                chosen = option
                head = order, extra
                best = count
    if head is not None:
        ctx.proof(header(layout, head[0], syms, head[1]))
    return chosen


def localize(sources, groups, size):
    points = np.arange(size, dtype=np.int32)
    rows = np.arange(size // 2, dtype=np.int32)
    terms = np.arange(len(rows) * 65, dtype=np.int32)
    entire = sources, groups, (points, terms, rows, points[:0])
    if mask_width(size):
        return entire
    nearby = distances(*tables(sources[0], points)[:2], 0) < size
    active = points[nearby]
    if not mask_width(len(active)):
        return entire
    inverse = np.full(size, -1, np.int32)
    inverse[active] = np.arange(len(active))
    local_groups = [inverse[group][nearby[group]].tolist() for group in groups]
    if not all(local_groups):
        return entire
    compacted = []
    names = []
    for indices in sources:
        selected = indices.reshape(-1, 3)[active].ravel()
        counts = np.bincount(selected, minlength=len(rows))
        selected_rows = np.flatnonzero(counts)
        if np.any(counts[selected_rows] != 6):
            return entire
        compacted.append((np.cumsum(counts > 0) - 1)[selected])
        names.append(selected_rows.astype(np.int32))
    local_rows = len(names[0])
    terms[:local_rows] = names[0]
    terms[local_rows:] += len(rows) - local_rows
    return compacted, local_groups, (active, terms, names[1], points[~nearby])


def warmup(ctx):
    check = np.tile(np.arange(3), 6)
    stab = check.copy()
    order = np.arange(6, dtype=np.int32)
    groups = [[int(bit)] for bit in order]
    layout = localize((check, stab), groups, len(order))[2]
    graph, _, blank = prepare(check, stab, [], groups, order, layout)
    pool, extras = shells(graph)
    header(layout, order, [], pool)
    build_masks(*graph[:3], extras[3], extras[0], extras[1])
    distances(graph[0], graph[1], 0)
    walk_counts(graph[0], graph[1], 0)
    prices(graph[0], graph[1], 0)
    no_triangle(neighbors(graph[0], graph[1]))
    specialized, packed = specialize(graph, extras)
    deg3_w6_extra.rank_coverage(np.ones(1, np.int64), np.ones(1, np.int64), np.arange(2, dtype=np.int64))
    for words in (0, *WIDTHS):
        traverse = compact.traverse if words else lattice.traverse
        state, scratch = fresh(graph, 4, words)
        traverse(
            4, graph if words else graph[:-1], state, scratch, np.empty(8192, np.uint8), np.zeros(16, np.int64), blank
        )
        if words in WIDTHS[1:]:
            if words == WIDTHS[-1]:
                state, scratch = fresh(graph, 4, 24, True)
            deg3_w6_extra.traverse(
                4, specialized, state, scratch, np.empty(0, np.uint8), np.zeros(19, np.int64), packed
            )


@njit(cache=True)
def walk_counts(rows, cols, root):
    counts = np.zeros(len(cols), np.float64)
    counts[root] = 1
    partial = np.empty(len(rows), np.float64)
    for step in range(5):
        for row in range(len(rows)):
            total = 0.0
            for slot in range(1, 7):
                total += counts[rows[row, slot]]
            partial[row] = total
        for bit in range(len(cols)):
            counts[bit] = partial[cols[bit, 1]] + partial[cols[bit, 2]] + partial[cols[bit, 3]] - 3 * counts[bit]
    return counts


def walk_score(rows, cols, root):
    return np.log(walk_counts(rows, cols, int(root)) + 1)


def broad_start(ctx, stab, cache, setup, buf, policy, layout, order, syms, radial):
    extra, table = shells(setup[0], 2, radial=radial)
    ctx.proof(header(layout, order, syms, extra))
    active = policy.copy()
    active[2:5] = -26, 1, 0
    active[8] = 1
    initial = setup[0], setup[1], table
    for limit in (16, 18):
        start = ctx.elapsed()
        count = level(ctx, stab, cache, initial, buf, limit, active)
        if count < 0 or ctx.time_left() <= 0:
            return None
    estimate = max(count * 18.7e-6, (ctx.elapsed() - start) * 18)
    sample = Sample(ctx)
    for limit in (6, 8, 10, 12):
        if level(sample, stab, cache, setup, buf, limit, policy) < 0:
            return None
    return estimate


def expand(ctx, setup, policy, layout, order, syms, radial, broad):
    rows = len(order) // 2
    full = len(layout[1]) // 65
    prior = setup[2][5]
    expanded = not broad and policy[15] and radial is None
    power = 0.6 if radial is not None or expanded else 0.4
    extra, table = shells(setup[0], 2, prior, power, full_rows=full, radial=radial, cap=14 if expanded else 0)
    if broad and radial is not None:
        policy[2] = -26
        refs, pairs = extra
        start, width = table[:2]
        visits = np.repeat(prior.ravel(), width.ravel())
        offset = np.arange(len(refs)) - np.repeat(start.ravel(), width.ravel())
        ranking = np.argsort(-(visits.astype(np.int64) + 1) * (2520 // (offset + 1)), kind="stable")
        layout[1][rows + ranking] = full + len(pairs) + np.arange(len(refs))
        layout[1][rows + len(refs) : rows + len(refs) + len(pairs)] = full + np.arange(len(pairs))
        extra = refs, pairs, ranking
    policy[4] = 0
    ctx.proof(header(layout, order, syms, extra))
    return setup[0], setup[1], table


def solve(check, stab, sources, syms, groups, ctx):
    sources, groups, layout = localize(sources, groups, check.shape[1])
    size = len(layout[0])
    rows = size // 2
    order = np.arange(size, dtype=np.int32)
    words = mask_width(size)
    radial_order = False
    radial = None
    compact_race = False
    broad = words == WIDTHS[-1]
    if words:
        root = 0
        if len(groups) == 2 or (words >= WIDTHS[1] and len(groups) <= 4):
            hrows, hcols = tables(sources[0], order)[:2]
            scales = [distances(hrows, hcols, group[0]) for group in groups]
            sizes = [np.count_nonzero(scale == 2) for scale in scales]
            if len(groups) == 2:
                sizes = [size2 * (size + 1) + np.count_nonzero(scale == 3) for size2, scale in zip(sizes, scales)]
            if max(sizes) > min(sizes):
                compact_race = words == WIDTHS[0]
                chosen = np.argmin(sizes) if compact_race else np.argmax(sizes)
                root = groups[chosen][0]
                radial_order = True
                if len(groups) == 2:
                    radial = scales[chosen]
        values = distances(*tables(sources[int(broad or radial_order)], order)[:2], root)
        if radial is not None:
            values *= 2
            values[groups[chosen]] -= 1
        if not broad and not radial_order:
            values *= -2
            values[groups[0]] -= 1
            values[0] = -3 * size
        order = values.argsort(kind="stable").astype(np.int32)
        if radial is not None:
            walks = walk_score(*tables(sources[1], order)[:2], root)
            support = tables(sources[0], order)[0][:, 1:]
            priority = walks[support].sum(axis=1)
            if not broad and not compact_race:
                priority *= -1
            links = sources[0].reshape(-1, 3)
            slots = np.argsort(priority[links], axis=1, kind="stable")
            sources = np.take_along_axis(links, slots, axis=1).ravel(), sources[1]
    open_neighborhood = False
    if words in WIDTHS[:-1] and len(groups) <= 4:
        initial = tables(sources[0], order)[:2]
        open_neighborhood = no_triangle(neighbors(*initial))
    if open_neighborhood:
        radial = None
        dual = tables(sources[1], order)[:2]
        if radial_order:
            values = walk_score(*initial, root) - 2 * walk_score(*dual, root)
            values[root] = -3 * size
        else:
            values = distances(*dual, groups[0][0])
        order = values.argsort(kind="stable").astype(np.int32)
    setup = prepare(*sources, syms, groups, order, layout)
    paths = setup[0][9]
    bound = ctx.upper_bound
    buf = np.empty(1 << 20, np.uint8)
    policy = np.zeros(19, np.int64)
    policy[:4] = (8, -32, 2, 5)
    policy[6:8] = (2, 2)
    policy[8:13] = (2, 7, 8, 0, 2)
    if open_neighborhood:
        policy[11] = -1
        policy[14] = -1
        policy[15] = 1
    if radial is not None:
        policy[2] = -8
        policy[11] = -1
        radial = (2 * (radial.max() - radial)).astype(np.int32)
    cache = []
    can_expand = True
    policy[4] = 1
    setup = setup[0], setup[1], (*setup[2][:5], np.zeros((rows, 6), np.int32))
    can_select = not radial_order and (len(groups) == 2 or (words and 2 < len(groups) <= 4))
    pilot = 0
    sprint = False
    quick = False
    middle = radial is not None and not broad and not compact_race
    limit = min(bound - 2, 6)
    if broad and radial is not None and bound > 22:
        estimate = broad_start(ctx, stab, cache, setup, buf, policy, layout, order, syms, radial)
        if estimate is None:
            return
        setup = expand(ctx, setup, policy, layout, order, syms, radial, broad)
        can_expand = False
        policy[15] = 1
        sprint = ctx.elapsed() < 0.18 and ctx.elapsed() + estimate < 0.99
        limit = 22 if sprint else 20
    else:
        ctx.proof(header(layout, order, syms, []))
    while limit > 0 and limit < min(bound, 126) and ctx.time_left() > 0:
        start = ctx.elapsed()
        policy[16] = int(limit >= 22 and (open_neighborhood or (broad and radial is not None)))
        policy[17] = int(broad and limit <= 24)
        policy[18] = (1 + int(limit >= 24)) if open_neighborhood else 0
        active = policy
        if open_neighborhood and radial_order and limit == 22 and bound > 24:
            active = np.zeros(20 + 34 * 6 * rows + (1 << 20), np.int64)
            active[:19] = policy
            active[16] = 2
        if quick:
            active = policy.copy()
            active[3] &= ~4
            active[15] = 0
            quick = False
        if sprint:
            active = policy.copy()
            active[3] &= ~4
            active[13:16] = 0
            sprint = False
        if middle and limit in (22, 24):
            active = policy.copy()
            active[2:4] = -16, 1
            active[12:16] = 3, 0, 0, 0
        count = level(ctx, stab, cache, setup, buf, limit, active)
        cost = ctx.elapsed() - start
        if count < 0:
            return
        if active[16] == 2:
            heat = active[19 : 19 + 6 * rows].reshape(rows, 6)
            if heat.any():
                training = active[19 + 6 * rows : 19 + 204 * rows].reshape(-1, 33)[:, 1:]
                mark = 19 + 204 * rows
                observed, counts = np.unique(active[mark + 1 : mark + 1 + active[mark]], return_counts=True)
                starts = np.searchsorted(observed >> 32, np.arange(6 * rows + 1))
                ranking = deg3_w6_extra.rank_coverage(counts, observed & 0xFFFFFFFF, starts)
                extra, table = paired_shells(setup[0], training, len(layout[1]) // 65, ranking)
                strength = ((heat.astype(float) + 1) ** 0.35).mean(axis=1)
                cols = setup[0][1][setup[0][0][:, 1:], 1:]
                outer = (strength[cols].sum(axis=2).mean(axis=1) - strength) / 2
                if outer.std() > 1e-5:
                    paths[:, -2] -= np.rint(5 * outer / outer.std()).astype(np.int32)
                ctx.proof(header(layout, order, syms, extra))
                setup = setup[0], setup[1], table
        if can_expand and (count > 15000 or (words and limit >= 12)):
            can_expand = False
            setup = expand(ctx, setup, policy, layout, order, syms, radial, broad)
        elif limit == 14 and bound > 18 and words in WIDTHS[:-1]:
            pilot = count
            if open_neighborhood and radial_order and bound > 22 and ctx.elapsed() + max(0.076, count * 70e-6) < 0.099:
                quick = True
                limit = 20
                continue
            predicted = count * (26e-6 if middle else 34e-6 if words == WIDTHS[0] else 32e-6)
            if ctx.elapsed() + predicted < 0.1:
                limit += 2
        if words and (limit >= 18 or open_neighborhood) and words < WIDTHS[-1]:
            policy[13] = 1
        if radial is not None and limit >= 18:
            if middle and limit == 18:
                paths[:, :-2] -= 2 * (influence(*setup[0][:2]) & 65535)
                if bound > 22 and ctx.elapsed() + count * 30e-6 < 0.96:
                    limit += 4
                    continue
            if middle and limit == 24:
                paths[:, :-2] += 2 * (influence(*setup[0][:2]) & 65535)
            if compact_race and limit == 22:
                paths[:, :-2] -= 2 * (influence(*setup[0][:2]) & 65535)
            policy[13] = int(not broad and (not compact_race or limit < 22))
            policy[15] = 1
            policy[14] = -int(not broad)
            if (
                compact_race
                and limit == 18
                and bound > 22
                and pilot
                and ctx.elapsed() < 0.095
                and ctx.elapsed() + count * 28e-6 < 0.985
            ):
                sprint = True
                limit += 4
                continue
        if limit == 18 and pilot and bound > 22 and open_neighborhood and policy[13]:
            factor = max(19.5, count / pilot * 1.2)
            projected = max(cost * 1.1, count * 1.9e-6) * factor
            if ctx.elapsed() + projected < 0.985:
                limit += 4
                continue
        ready = limit >= 20 if words in WIDTHS[1:-1] else count > 450000
        early_race = limit == 18 and len(groups) == 2 and policy[13] and ctx.elapsed() + 6 * cost < 0.60
        if can_select and (early_race or ready) and ctx.time_left() > 30:
            can_select = False
            race = 16 if early_race else min(16, limit - 4)
            setup = choose(ctx, layout, stab, sources, syms, groups, setup, cache, buf, race, policy)
        limit += 2
