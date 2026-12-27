"""Lower-bound prover for codes whose checks split into local check spaces on the vertices of a multigraph, every
qubit lying on two vertices (local_blocks), used by the runner. The layout-5 header declares the light words of the
local spaces that are sums of several rows as extra checks; each level is a SPLIT_SYM over all symmetries followed by
the tree of advance(), which keeps the odd local words of every vertex as bit masks and writes SPLIT_CHECK on a local
word, CLOSE_STAB, and CLOSE_PACK or CLOSE_LP from conflict_graph. solve() may hand the code to small_blocks.stages, and
it proves the first levels with the general tree passed by the runner."""

import struct
import time

import numpy as np
from numba import njit

from ..common.bitops import trailing_zeros as first
from .conflict_graph import augment, buffers, population
from .front.sparse.algebra import varint
from .front.header_fast import body
from .front.sparse.conversion import sparse_matrix
from .front.sparse.kernels import is_stab, put
from .local_blocks import blocks, compact_order, light_local, reference_offsets, tables
from .small_blocks import stages


ONE = np.uint64(1)


def flatten(rows):
    return (
        np.cumsum([0] + [len(row) for row in rows], dtype=np.int32),
        np.array([value for row in rows for value in row], np.int32),
    )


@njit(cache=True, inline="always")
def flip(bit, active, odd, endpoints):
    side, column, edge = endpoints
    for index in range(2):
        vertex = side[bit, index]
        before = odd[vertex]
        after = before ^ column[bit, index]
        if not before or not after:
            active ^= ONE << np.uint64(vertex)
        odd[vertex] = after
    return active


@njit(cache=True, inline="always")
def exclude(bit, free, endpoints):
    side, column, edge = endpoints
    for index in range(2):
        free[side[bit, index]] ^= edge[bit, index]


@njit(cache=True, _nrt=False)
def pack(budget, mode, active, odd, free, forbidden, selected, local):
    masks, ids, bits, other, remote = local
    remain = active
    while remain:
        forbidden[first(remain)] = 0
        remain &= remain - ONE
    count = 0
    while active:
        vertex = first(active)
        active &= active - ONE
        choices = odd[vertex] & ~forbidden[vertex]
        extras = choices & ~np.uint64(65535)
        choices &= np.uint64(65535)
        used = np.uint64(0)
        if choices and extras:
            best = first(choices)
            remain = choices
            while remain:
                row = first(remain)
                remain &= remain - ONE
                part = masks[vertex, row] & free[vertex]
                rest = remain
                while rest:
                    index = first(rest)
                    rest &= rest - ONE
                    if not masks[vertex, index] & part:
                        best = row
                        remain = np.uint64(0)
                        break
            used = masks[vertex, best] & free[vertex]
            choices ^= ONE << np.uint64(best)
            selected[count] = ids[vertex, best]
            count += 1
            if count > budget:
                return count
        while choices:
            row = first(choices)
            choices &= choices - ONE
            part = masks[vertex, row] & free[vertex]
            if used & part:
                continue
            selected[count] = ids[vertex, row]
            count += 1
            if count > budget:
                return count
            used |= part
        while extras:
            row = first(extras)
            extras &= extras - ONE
            part = masks[vertex, row] & free[vertex]
            if not (part & used):
                selected[count] = ids[vertex, row]
                count += 1
                if count > budget:
                    return count
                used |= part
        while used:
            pos = first(used)
            used &= used - ONE
            forbidden[other[vertex, pos]] |= remote[vertex, pos]
    return count


@njit(cache=True, _nrt=False)
def choose(mode, active, odd, free, local):
    masks, ids, bits, other, remote = local
    best_score = 1 << 30
    best_vertex, best_row = 0, 0
    while active:
        vertex = first(active)
        active &= active - ONE
        choices = odd[vertex]
        while choices:
            row = first(choices)
            choices &= choices - ONE
            part = masks[vertex, row] & free[vertex]
            score = 4 * population(part)
            if mode & 16:
                score -= population(odd[vertex] & np.uint64(65535))
            if score >= best_score:
                continue
            if mode & 15:
                while part:
                    pos = first(part)
                    part &= part - ONE
                    adjacent = odd[other[vertex, pos]]
                    if adjacent:
                        score += mode & 15
            if score < best_score:
                best_score = score
                best_vertex, best_row = vertex, row
    return best_vertex, best_row


@njit(cache=True)
def advance(weight, limit, mode, structure, scratch, output):
    endpoints, local, stabilizers, orbitptr, orbit, basis = structure
    temp = np.empty(basis.shape[1], np.uint64)
    masks, ids, bits, other, remote = local
    stabptr, stabrows, stabsize, top, proofptr, proofrows = stabilizers
    state, odd, free, forbidden, selected, hits, taken, children, counts, cursors, work, mult, stats = scratch
    depth = np.int64(state[0])
    active = state[1]
    pos = 0
    for step in range(limit):
        level = depth - 1
        bit = children[level, cursors[level]]
        exclude(bit, free, endpoints)
        active = flip(bit, active, odd, endpoints)
        taken[bit] = 1
        stab = -1
        for loc in range(stabptr[bit], stabptr[bit + 1]):
            row = stabrows[loc]
            hits[row] += 1
            delta = 2 * hits[row] - stabsize[row]
            if delta > 0 or (delta == 0 and not taken[top[row]]):
                stab = row
        stats[0] += 1
        budget = weight - depth
        if not active:
            if not is_stab(taken, basis, temp):
                return pos, 2
            stats[1] += 1
        elif not budget:
            stats[2] += 1
        elif stab >= 0:
            output[pos] = 0x24
            output[pos + 1] = proofptr[stab + 1] - proofptr[stab]
            pos += 2
            for loc in range(proofptr[stab], proofptr[stab + 1]):
                pos = put(output, pos, proofrows[loc])
            stats[3] += 1
        else:
            count = pack(budget, mode, active, odd, free, forbidden, selected, local)
            denominator = 0
            if mode & 192 and count <= budget and budget - count < 5 - ((mode >> 9) & 7):
                stats[8] += 1
                count, denominator = augment(budget, mode, active, odd, free, local, work, selected, mult)
                stats[6] += count > budget
            if denominator:
                output[pos] = 0x21
                output[pos + 1] = denominator
                pos = put(output, pos + 2, count)
                for index in range(count):
                    pos = put(output, pos, selected[index])
                    output[pos] = mult[index]
                    pos += 1
                stats[7] += 1
            elif count > budget:
                output[pos] = 0x20
                pos = put(output, pos + 1, count)
                for index in range(count):
                    pos = put(output, pos, selected[index])
                stats[4] += 1
            else:
                vertex, row = choose(mode, active, odd, free, local)
                output[pos] = 0x10
                pos = put(output, pos + 1, ids[vertex, row])
                stats[5] += 1
                part = masks[vertex, row] & free[vertex]
                if part:
                    total = 0
                    while part:
                        target = first(part)
                        part &= part - ONE
                        children[depth, total] = bits[vertex, target]
                        total += 1
                    counts[depth] = total
                    cursors[depth] = 0
                    depth += 1
                    continue
        while True:
            level = depth - 1
            cursor = cursors[level]
            bit = children[level, cursor]
            taken[bit] = 0
            active = flip(bit, active, odd, endpoints)
            for loc in range(stabptr[bit], stabptr[bit + 1]):
                hits[stabrows[loc]] -= 1
            if not level:
                for loc in range(orbitptr[cursor] + 1, orbitptr[cursor + 1]):
                    exclude(orbit[loc], free, endpoints)
            cursors[level] += 1
            if cursors[level] < counts[level]:
                break
            if not level:
                return pos, 1
            for index in range(counts[level]):
                exclude(children[level, index], free, endpoints)
            depth -= 1
    state[0] = depth
    state[1] = active
    return pos, 0


class Engine:
    def __init__(self, checks, stabs, priority, syms, groups, layout, incidence, basis, expand=False):
        self.length = length = checks.shape[1]
        rank = np.argsort(priority)
        if len(groups) == length:
            orbit_data = np.arange(length + 1, dtype=np.int32), priority.astype(np.int32)
        else:
            ordered = sorted(
                (sorted(group, key=rank.__getitem__) for group in groups), key=lambda group: rank[group[0]]
            )
            orbit_data = flatten(ordered)
        self.roots = orbit_data[1][orbit_data[0][:-1]]
        endpoints, local, self.available = tables(layout, incidence, priority)
        initial = len(stabs)
        refs = np.zeros((0, 11), np.int32)
        if expand:
            structure = blocks(stabs)
            dual = light_local(stabs, structure[0], False) if structure else None
            if dual:
                refs = dual[0]
                stabs = np.vstack((stabs, dual[2][dual[1] >= initial]))
        stabilizers = (*sparse_matrix(stabs, rank)[2:], *reference_offsets(refs, initial))
        self.structure = (endpoints, local, stabilizers, *orbit_data, basis)
        self.output = np.empty(1 << 22, dtype=np.uint8)
        extras = reference_offsets(layout[0], 0)
        perms = np.asarray(syms, np.int64).reshape(len(syms), length)
        payload = body(
            length,
            len(checks),
            priority.astype(np.int64),
            extras[0].astype(np.int64),
            extras[1].astype(np.int64),
            perms,
        ).tobytes() + bytes(6)
        self.head = b"FDLB\x05" + struct.pack("<I", len(payload)) + payload
        self.root = b"\x13" + varint(len(syms)) + b"".join(varint(idx) for idx in range(len(syms)))

    def start(self, weight):
        children = np.zeros((weight + 1, self.length), np.int32)
        children[0, : len(self.roots)] = self.roots
        counts = np.zeros(weight + 1, np.int32)
        counts[0] = len(self.roots)
        self.scratch = (
            np.array([1, 0], np.uint64),
            np.zeros_like(self.available),
            self.available.copy(),
            np.zeros_like(self.available),
            np.empty(max(64, weight + 1), np.int32),
            np.zeros(len(self.structure[2][2]), np.int32),
            np.zeros(self.length, np.uint8),
            children,
            counts,
            np.zeros_like(counts),
            buffers(self.length),
            np.empty(64, np.uint8),
            np.zeros(10, np.int64),
        )

    def level(self, weight, mode, ctx=None, maximum=10**10):
        self.start(weight)
        if ctx:
            ctx.proof(b"\x01" + varint(weight) + self.root)
        flag = size = 0
        elapsed = 0.0
        while not flag and self.scratch[-1][0] < maximum:
            tick = time.perf_counter()
            length, flag = advance(weight, 4096, mode, self.structure, self.scratch, self.output)
            elapsed += time.perf_counter() - tick
            size += length
            if ctx:
                ctx.proof(self.output[:length].tobytes())
                if ctx.time_left() < 0.04:
                    break
        if ctx:
            ctx.proof(b"\x02" if flag == 1 else b"\x03")
        return flag, self.scratch[-1][0], size, elapsed, self.scratch[-1]


def warmup(ctx):
    stages.warmup(ctx)
    checks, stabs = ctx.toy_codes()["steane"]
    light_local(checks, [np.arange(len(checks))])
    compact_order(*sparse_matrix(checks, np.arange(checks.shape[1]))[2:5])
    length = checks.shape[1]
    layout = (
        np.empty((0, 11), np.int32),
        np.arange(6, dtype=np.int32),
        np.vstack((checks, checks)),
        np.array([0, 3, 6]),
    )
    incidence = np.ones((2, length), bool)
    engine = Engine(
        np.vstack((checks, checks)),
        stabs,
        np.arange(length, dtype=np.int32),
        [],
        [[bit] for bit in range(length)],
        layout,
        incidence,
        np.zeros((length, 1), np.uint64),
    )
    engine.level(5, 194)


def next_level(weight, history, limit, ctx):
    if len(history) < 2 or weight + 2 >= limit:
        return weight + 1
    previous, latest = history[-2:]
    exponent = 1 / (latest[0] - previous[0])
    ratio = (latest[1] / max(0.0001, previous[1])) ** exponent
    tree = (latest[2] / max(1, previous[2])) ** exponent
    growth = np.clip(0.25 * ratio + 0.75 * tree * 1.08, 2.2, 3.4)
    pair = latest[1] * growth**2
    now = ctx.elapsed()
    if pair < ctx.time_left() * 0.945:
        for milestone in (0.1, 1.0, 3.0, 10.0, 30.0):
            if now < milestone <= ctx.time_limit:
                if pair < (milestone - now) * 0.90:
                    return weight + 2
                if latest[1] * growth < (milestone - now) * 1.12:
                    return weight + 1
        if latest[1] > 1 and pair * growth < ctx.time_left() * 0.98:
            return weight + 2 if pair * growth > ctx.time_left() * 0.61 else weight + 1
        if pair > ctx.time_left() * 0.4:
            return weight + 2
    return weight + 1


def solve(checks, stabs, ctx, syms, orbits, priority, basis, even, target, prefix, initial_mode, step):
    upper = int(ctx.upper_bound)
    if upper <= 12 or upper > 96 or ctx.time_left() < 0.3:
        return False
    if len(checks) > 64 * 10 or checks.shape[1] > 64 * 32:
        return False
    if checks.sum(1).max(initial=0) > 20 or not stabs.any(axis=1).all():
        return False
    structure = blocks(checks)
    if not structure:
        return False
    groups, incidence = structure
    if syms and stages.prove(checks, stabs, syms, orbits, target - 1, ctx, (basis, step)):
        return True
    while target < upper and ctx.elapsed() < 0.065:
        status, nodes, size = prefix.level(target, initial_mode, ctx, 24000)
        if status == 2:
            return True
        if status != 1:
            break
        if target + 1 >= upper or (even and target + 2 >= upper):
            return True
        target = min(upper - 1, target + 2)
        if nodes >= 1050:
            break
    layout = light_local(checks, groups)
    if not layout:
        return False
    if layout[0][:, 0].sum() > 128 * len(checks):
        return False
    if not syms:
        minimal = np.vstack([layout[2][start : min(start + 16, stop)] for start, stop in zip(layout[3], layout[3][1:])])
        priority = compact_order(*sparse_matrix(minimal, np.arange(checks.shape[1]))[2:5])
    mode = 1984 if even else 1234 if syms else 1219
    engine = Engine(checks, stabs, priority, syms, orbits, layout, incidence, basis, expand=True)
    ctx.proof(engine.head)
    ctx.log("vertices", len(groups), len(layout[0]), len(engine.roots), ctx.elapsed())
    weight = target
    light_levels = 0
    if not even and not syms and weight == 7 and len(orbits) == checks.shape[1] and weight + 5 < upper:
        light_levels = 2 if ctx.elapsed() < 0.040 else 1
        weight += 2 if light_levels == 2 else 4
    history = []
    try_active = not syms
    while weight < upper and ctx.time_left() > 0.04:
        expired = ctx.elapsed() >= (0.078 if len(orbits) > 2 * len(groups) else 0.064)
        if len(history) >= 2:
            prev, latest = history[-2:]
            growth = (latest[2] / max(1, prev[2])) ** ((weight - latest[0]) / (latest[0] - prev[0]))
            expired |= latest[1] * growth > (1.75 if even else 1.28) * (0.1 - ctx.elapsed())
        if light_levels:
            expired = len(history) >= light_levels
        if history and expired and try_active:
            last = history[-1][0]
            if stages.prove(checks, stabs, syms, orbits, last, ctx, (basis, step)):
                return True
            try_active = False
        start = ctx.elapsed()
        fast_mode = mode
        if not history or history[-1][2] < 100000:
            fast_mode = (mode & ~192) if even else ((mode & ~(7 << 9)) | (4 << 9))
        if len(history) < light_levels:
            fast_mode &= ~192
        flag, nodes, size, elapsed, stats = engine.level(weight, fast_mode, ctx)
        history.append((weight, ctx.elapsed() - start, nodes))
        ctx.log("vertex_layer", weight, flag, int(nodes), round(elapsed, 4), round(ctx.elapsed(), 4))
        if flag == 2:
            witness = np.flatnonzero(engine.scratch[6]).tolist()
            if len(witness) < upper:
                ctx.submit(witness)
        if flag != 1:
            break
        if len(history) < light_levels:
            estimate = max(nodes * 5.35e-6, elapsed * 9.1)
            weight += 3 if ctx.elapsed() + estimate < 0.096 else 2
        elif (
            not even
            and len(history) == 1
            and weight >= 10
            and weight + 3 < upper
            and 2000 <= nodes < 5200
            and ctx.elapsed() + max(elapsed * 14, nodes * 16e-6) < 0.098
        ):
            weight += 3
        elif even or (len(history) == 1 and nodes < 6800 and weight + 2 < upper):
            weight += 2
        else:
            weight = next_level(weight, history, upper, ctx)
    return True
