"""Orbit-graph engine: certificates for one sector, given the orbits of its symmetry group on the qubits.

Search builds a layout-5 header with ORDER keeping each orbit contiguous, the sums of two checks that share a qubit
as extra checks, the symmetries, and possibly a region (the shortest prefix of ORDER whose complement supports no
nontrivial logical). Each level is LEVEL W, a root SPLIT_SYM over all symmetries (SPLIT_CHECK on the region if there
is one), the tree written by orbit_tree, and END, or ABORT after a counterexample, whose support is left in state.
"""

import numpy as np
from numba import njit
from .support import sparse, two_steps
from ..crowded import orbit_pairs as pairs, header, varints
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
