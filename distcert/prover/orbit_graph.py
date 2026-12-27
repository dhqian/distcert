"""Orbit-by-orbit lower-bound prover for codes with irregular column weights, used by the runner. Search writes a
layout-5 header with an ORDER that keeps every symmetry orbit contiguous, the sums of two checks that share a qubit
as extra checks, the symmetries and possibly a region (a prefix of ORDER whose complement supports no nontrivial
logical); each level is a SPLIT_SYM over all symmetries, or a SPLIT_CHECK on the region, followed by the tree of
orbit_tree. run() raises the level according to the measured node counts and times and may add extra checks from
learned_checks."""

import numpy as np
from numba import njit
from .packing import sparse, two_steps
from .prepare import pairs, header, varints
from .orbit_pack import bases
from .orbit_tree import allocate, run_chunk
from .orbit_pack_vec import diffuse
from . import learned_checks
from . import orbit_pack_vec


@njit(cache=True)
def peel(ids, starts, points, cols, rows):
    roots = np.empty(len(starts) - 1, np.int32)
    scores = np.empty(len(roots), np.float64)
    changed = np.ones(len(roots), np.int8)
    weighted = np.zeros(len(rows), np.float64)
    cost = np.empty(len(cols), np.float64)
    discount = 0.8 if cols[:, 0].min() >= 3 else 0.56
    if len(roots) == len(cols) and cols[:, 0].min() == 1:
        discount = 0.2
    for point in range(len(cols)):
        cost[point] = discount ** (cols[point, 0] - 4.0)
        for slot in range(1, cols[point, 0] + 1):
            weighted[cols[point, slot]] += cost[point]
    for step in range(len(roots)):
        best = 1e30
        chosen = -1
        for part in range(len(roots)):
            if changed[part] == -1:
                continue
            if changed[part]:
                point = points[starts[part]]
                deg = cols[point, 0]
                cheap = 1e6
                mass = 0.0
                for idx in range(1, deg + 1):
                    row = cols[point, idx]
                    mass += weighted[row] - cost[point]
                    cheap = min(cheap, weighted[row] - cost[point])
                scores[part] = (mass + 3 * cheap) / (deg + 3) - deg - 2 * (starts[part + 1] - starts[part])
                changed[part] = 0
            if scores[part] < best:
                best = scores[part]
                chosen = part
        roots[step] = chosen
        for off in range(starts[chosen], starts[chosen + 1]):
            point = points[off]
            for idx in range(1, cols[point, 0] + 1):
                row = cols[point, idx]
                weighted[row] -= cost[point]
                for slot in range(1, rows[row, 0] + 1):
                    part = ids[rows[row, slot]]
                    if changed[part] != -1:
                        changed[part] = 1
        changed[chosen] = -1
    return roots


@njit(cache=True)
def arrange(rows, order):
    rank = np.empty_like(order)
    for idx in range(len(order)):
        rank[order[idx]] = idx
    sorted_rows = rows.copy()
    for row in range(len(rows)):
        for idx in range(2, rows[row, 0] + 1):
            col = rows[row, idx]
            dest = idx
            while dest > 1 and rank[col] < rank[sorted_rows[row, dest - 1]]:
                sorted_rows[row, dest] = sorted_rows[row, dest - 1]
                dest -= 1
            sorted_rows[row, dest] = col
    return sorted_rows


def sequence(roots, ids, points):
    first = np.empty_like(roots)
    first[roots] = np.arange(len(roots), dtype=np.int32)
    return points[first[ids[points]].argsort(kind="stable")]


def rank_steps(columns, order):
    pivots = {}
    ranks = [0]
    for col in order.tolist():
        word = 0
        for slot in range(1, int(columns[col, 0]) + 1):
            word ^= 1 << int(columns[col, slot])
        while word:
            lead = word.bit_length()
            if lead not in pivots:
                pivots[lead] = word
                break
            word ^= pivots[lead]
        ranks.append(len(pivots))
    return np.asarray(ranks)


def clean_prefix(cols, dual, order):
    prefix = rank_steps(dual, order)
    suffix = rank_steps(cols, order[::-1])[::-1]
    logical = np.arange(len(order), -1, -1) - suffix - prefix[-1] + prefix
    return int(np.argmax(logical == 0))


class Search:
    def __init__(self, check, stab, groups, syms, basis):
        size = len(check[2]) - 1
        identity = np.arange(size)
        rows, cols = sparse(*check[2:5], identity)
        lines, self.dual = sparse(*stab[2:5], identity)
        starts = np.cumsum([0] + [len(group) for group in groups], dtype=np.int32)
        points = np.concatenate(groups, dtype=np.int32)
        ids = np.empty(size, np.int32)
        ids[points] = np.repeat(np.arange(len(groups)), np.diff(starts))
        roots = peel(ids, starts, points, cols, rows)
        order = sequence(roots, ids, points)
        labels, refs = pairs(cols, len(rows))
        self.minimum = int(cols[:, 0].min())
        self.delayed = self.minimum >= 3 and len(groups) < size // 8
        self.paths = np.empty((0, 0), np.int32)
        stop = clean_prefix(cols, self.dual, order) if self.minimum == 1 and len(groups) == size else 0
        self.region = 0 < stop < size
        if self.region:
            self.head = header(len(rows), order, refs, syms, region=order[:stop])
            self.split = varints([0x10, len(rows) + len(refs)])
            roots = roots[:stop]
        else:
            self.head = header(len(rows), order, refs, syms)
            self.split = varints([0x13, len(syms), *range(len(syms))])
        self.tables = arrange(rows, order), cols, labels, bases(rows, refs, size)
        self.boundary = self.region and self.tables[3].shape[1] == 16
        self.small = (
            self.minimum == 2
            and len(groups) < size
            and max(map(len, groups)) <= 6
            and self.tables[3].shape[1] == 16
            and rows[:, 0].max() <= 8
            and int((cols[:, 0] * (cols[:, 0] - 1)).sum()) == 2 * len(refs)
        )
        self.active = False
        self.rays = np.zeros((1, 16), np.uint64)
        self.samples = learned_checks.allocate()
        self.defs = np.empty((0, 1), np.int32)
        if self.minimum != 2 and not self.delayed:
            self.restore_paths()
        self.bypriority = arrange(lines, order)
        self.groups = starts, points, roots
        self.binary = self.minimum >= 2
        factor = 0.5 if self.minimum == 1 else 0.65
        self.cost = np.rint(100 * factor ** (cols[:, 0] - 4.0)).astype(np.int32)
        self.buf = np.empty(524288, np.uint8)
        self.state = np.zeros(size, np.int8)
        self.basis = basis
        self.temp = np.empty(basis.shape[1], np.uint64)

    def restore_paths(self):
        rows, cols, labels, base = self.tables
        self.paths = two_steps(rows, cols).astype(np.int32)
        if self.minimum == 1:
            self.paths *= 25
        else:
            self.paths *= 10
            self.paths[labels >= 0] += 30
        self.delayed = False

    def refresh(self, syms):
        starts, points, _ = self.groups
        rows, cols, labels, base = self.tables
        roots = diffuse(starts, points, rows, cols)
        if not self.small:
            learned_checks.generate(rows[:0], cols, base, 0, 0, self.samples)
            return
        ids = np.empty(len(cols), np.int32)
        ids[points] = np.repeat(np.arange(len(roots)), np.diff(starts))
        order = sequence(roots, ids, points)
        _, refs = pairs(cols, len(rows))
        self.head = header(len(rows), order, refs, syms)
        self.tables = arrange(rows, order), cols, labels, base
        self.order = order
        self.refs = refs
        self.bypriority = arrange(self.bypriority, order)
        self.groups = starts, points, roots
        self.active = True
        self.rays = orbit_pack_vec.rays(self.tables[0], cols, base)
        self.buf = np.empty(2097152, np.uint8)

    def shells(self, syms):
        rows, cols, labels, base = self.tables
        room = 64 * len(rows) - len(self.refs)
        quota = min(8, room // len(rows), 2 * room // (len(rows) * (1 + int(rows[:, 0].max()))))
        if quota > 0:
            masks, self.defs = learned_checks.generate(rows, cols, base, quota, 384, self.samples)
            self.tables = rows, cols, labels, masks
            extras = [item[1 : item[0] + 1] for item in self.defs]
            self.head = header(len(rows), self.order, self.refs, syms, extras=extras)
        self.samples = learned_checks.allocate()

    def level(self, limit, send, warm=False, direct=False):
        send(varints([1, limit]) + self.split)
        work, stable, frames = allocate(self.tables, self.bypriority, self.dual, self.cost)
        saved = None
        if self.active or direct:
            work = (
                work[:4]
                + (np.zeros(len(work[4]) + 64, np.int32), work[5], np.zeros(len(work[0]) + 128, np.int32))
                + work[7:]
            )
            saved = np.zeros((len(self.state) + 2, limit + 4), np.int32)
        elif (self.boundary and limit >= 17) or (warm and self.tables[3].shape[1] == 16):
            saved = np.zeros((len(self.state) + 2, limit + 4), np.int32)
        rating = np.zeros_like(self.tables[1]), np.zeros(len(self.tables[0]), np.int32), self.paths
        if self.active or direct:
            if direct:
                self.rays = orbit_pack_vec.rays(self.tables[0], self.tables[1], self.tables[3])
            rating += ((self.samples, self.defs, self.rays),)
        while True:
            size, status = run_chunk(
                self.buf,
                int(limit),
                self.tables,
                work,
                stable,
                self.groups,
                frames,
                self.binary,
                (self.state, self.basis, self.temp),
                rating,
                saved,
            )
            if size:
                send(self.buf[:size].tobytes())
            if status == 1:
                send(b"\x02")
                return int(frames[0][4])
            if status == 2:
                send(b"\x03")
                return -1


def run(ctx, check, stab, groups, syms, basis, target):
    last = min(124, int(ctx.upper_bound) - 1)
    engine = Search(check, stab, groups, syms, basis)
    ctx.proof(engine.head)
    level = max(target, min(last, 7))
    minimum = engine.minimum
    small_classes = minimum == 2 and any(len(group) > 1 for group in groups) and max(map(len, groups)) <= 6
    goal = 0
    if level == 7 and last >= 15 and (small_classes or engine.delayed):
        level = 11 if small_classes else 14
        goal = level + 7
    previous, visits = 0, 0
    bridge = False
    resume_pair = False
    while level <= last and ctx.time_left() > 0:
        if engine.small and level >= 16 and not engine.active:
            engine.refresh(syms)
            ctx.proof(engine.head)
        if engine.delayed and level > 18:
            engine.restore_paths()
        if (
            engine.active
            and last - level >= 5
            and not len(engine.defs)
            and (bridge or 0.25 < ctx.elapsed() < 2.5)
            and len(engine.tables[0]) <= 1024
            and engine.tables[0][:, 0].min() > 0
        ):
            engine.samples = learned_checks.allocate(len(engine.tables[0]))
        had_shells = bool(len(engine.defs))
        start = ctx.elapsed()
        nodes = engine.level(level, ctx.proof)
        if nodes < 0 or level == last:
            return
        arrived = ctx.elapsed()
        if len(engine.samples[0]):
            engine.shells(syms)
            ctx.proof(engine.head)
        now = ctx.elapsed()
        ctx.log("orbits", level, nodes, now - start, now)
        duration = max(now - start, 1.4e-6 * nodes)
        advance = min(2, last - level)
        if resume_pair:
            resume_pair = False
        elif bridge:
            advance = 1
            bridge = False
            if engine.active and arrived < 1.2 and last - level >= 4:
                span = arrived - start
                if len(engine.defs):
                    if now + 14.5 * span < 9.90 and now + 3.15 * span < 2.96:
                        advance = 2
                        resume_pair = True
                elif now + 11.1 * span < 9.90:
                    resume_pair = True
                else:
                    advance = 3 if now + 9.15 * span < 9.90 else 2
                    bridge = advance == 2 and last - level > 3
                ctx.log("prefix", span, advance, resume_pair)
        elif goal and not visits:
            factor = max(9.0, 0.57 * nodes / len(groups)) if small_classes else 13.0
            estimate = max(nodes * 1.05e-6, 0.94 * (now - start)) * factor
            jump = 4 if now + estimate < 0.095 else 3
            if engine.small and jump == 3:
                growth = min(factor, max(8.4, nodes / len(groups) - 9.0))
                cost = max(1.04e-6 * nodes, 0.90 * (now - start))
                if now + cost * growth < 0.098:
                    jump = 4
            if jump == 3 and now + estimate * 0.48 >= 0.098:
                jump = 2
            advance = min(jump, last - level)
        elif goal and previous == goal - 7 and now < 0.145 and nodes <= 75000:
            advance = min(goal - level, last - level)
            if level - previous == 4 and last - level >= 5:
                ratio = nodes / max(1, visits)
                factor = max(11.5, 1.42 * ratio) if small_classes else max(13.8, 1.08 * ratio)
                forecast = max(now - start, 1.19e-6 * nodes) * factor
                if engine.small:
                    forecast = min(forecast, max(12.4e-6 * nodes, 13 * (now - start)))
                if now + forecast < 0.968:
                    advance = 4
                    bridge = True
            goal = 0
        elif not visits and nodes < 4000 and now < 0.055:
            jump = 7
            if minimum == 1:
                jump = 5 if now + nodes * 31e-6 < 0.098 else 4
            if minimum >= 3 and nodes < 300:
                jump = 10
            advance = min(jump, last - level)
        elif visits and now < 0.135 and nodes <= 50000:
            jump = 3 if minimum == 1 and level % 2 == 0 else 4
            if minimum == 1 and jump == 3 and level - previous == 5 and last - level >= 5:
                factor = max(18.7, 1.8 * (nodes / visits) ** 0.8)
                if now + max(now - start, 1.18e-6 * nodes) * factor < 0.973:
                    jump = 4
                    bridge = True
            advance = min(jump, last - level)
        elif advance == 2 and visits > 0:
            growth = max(2.0, (nodes / visits) ** (1 / (level - previous)))
            projected = duration * growth * growth
            if (
                engine.active
                and now < 1
                and 4 <= last - level <= 5
                and not len(engine.defs)
                and now + (now - start) * growth**2 * (1.08 + 1.14 * growth**2) < 9.9
            ):
                advance = 2
                resume_pair = True
            elif engine.active and 1 <= arrived < 3 and last - level >= 3:
                ratio = 0.89 if had_shells else (0.76 if len(engine.defs) else 1.08)
                predicted = now + (arrived - start) * growth**3 * ratio
                advance = 3 if predicted < 9.90 else 2
                bridge = advance == 2 and last - level > 3
                ctx.log("estimate", predicted, advance)
            elif (
                engine.active
                and len(engine.defs)
                and 7 < now < 10
                and last - level >= 4
                and duration * (growth + growth**3) * 1.15 < 0.98 * ctx.time_left()
            ):
                advance = 1
                resume_pair = True
            elif engine.active and len(engine.defs) and 7 < now < 29.5 and projected * growth < 1.3 * ctx.time_left():
                advance = min(3, last - level)
            elif engine.active and now < 1 and now + projected > 2.15:
                advance = 1
            elif engine.active and 3 < now < 10 and last - level == 2 and now + projected < 33:
                advance = 2
            elif engine.active and 3 < now < 10 and now + projected > 23:
                advance = 1
            elif engine.boundary and 12 < now < 29.5 and projected < 1.16 * ctx.time_left():
                advance = 2
            elif projected >= (1.04 if minimum >= 3 else 0.94) * ctx.time_left():
                advance = 1
            elif engine.region and 1 <= now < 3 and now + max(now - start, 1.08e-6 * nodes) * growth**2 < 9.75:
                advance = 2
            elif minimum == 1 and any(
                now + duration * growth < end and now + projected > (0.996 if end == 3 else 0.88) * end
                for end in (3, 10, 30)
            ):
                advance = 1
            elif minimum == 2 and now < 1 and now + projected > 2.85:
                advance = 1
            elif minimum == 2 and now + projected > 27 and now + duration * growth < 28:
                advance = 1
            elif minimum >= 3 and now + projected > 8 and now + duration * growth < 9.5:
                advance = 1
            elif minimum >= 3 and now + projected > 29 and now + duration * growth < 26:
                advance = 1
        previous, visits = level, nodes
        level += advance
