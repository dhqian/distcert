"""Orbit-by-orbit level search for codes with heavy or irregular columns, used by the runner. Each level starts with
SPLIT_SYM over all symmetry generators, and the subtree of every orbit representative is searched by multiwalk.walk on
the representative's connected component, optionally with short row sums from shorten as extra checks and with record
streams translated between isomorphic components (iso, heavy_columns.remap). run() writes the header and raises the
level according to the measured growth of the node counts."""

import numpy as np
from . import prepare as prep
from . import shorten
from . import iso
from .heavy_columns import remap
from .multiwalk import init_state, walk
from .packing import sparse
from .front.sparse.kernels import is_stab


class Prover:
    def __init__(self, check, stab, groups, gens, basis, maximum, enrich=True):
        identity = np.arange(len(check[2]) - 1)
        checks, columns = sparse(*check[2:5], identity)
        stabs, linked = sparse(*stab[2:5], identity)
        degree = columns[:, 0].astype(np.int64)
        pairs, refs = prep.pairs(columns, len(checks))
        overlap = int(degree @ (degree - 1)) / max(1, 2 * len(refs)) - 1
        self.heavy = bool(degree.min() >= 5 and overlap > 0.025)
        self.crowded = overlap > 0.18
        self.wide = bool(self.heavy and not self.crowded and degree.max() >= 8)
        metric = (2 if self.crowded else 1) if self.heavy else 0
        order, self.roots = prep.order_orbits(checks, columns, groups, metric)
        self.copies = {}
        if self.heavy and not self.wide and not self.crowded:
            self.copies = iso.align(checks, columns, order, self.roots, pairs)
        self.source = -1
        inverse = order.argsort().astype(np.int32)
        checks = prep.relabel(checks, inverse)
        stabs = prep.relabel(stabs, inverse)
        columns, linked = columns[order], linked[order]
        self.gbasis = basis
        self.original = np.empty(len(columns), np.int8)
        self.temp = np.empty((len(columns) + 63) // 64, np.uint64)
        self.order = order
        self.header = prep.header(len(checks), order, refs, gens)
        self.split = prep.varints([19, len(gens), *range(len(gens))])
        self.graph = checks, columns, stabs, linked, pairs, order
        self.stack, self.scratch = init_state(
            self.graph, maximum, len(checks) * 65 if enrich else len(checks) + len(refs)
        )
        self.parts = {}
        self.options = np.array([175, 12, 12], np.int64)
        self.stack += (self.options,)
        self.records = []
        self.extras = {}
        capacity = 128 * len(checks) - 2 * len(refs)
        first_extra = len(checks) + len(refs)
        pool = {}
        self.mixed = False
        first = columns[0, 0]
        for item in self.roots:
            root = int(item)
            if root == 0 or columns[root, 0] < first:
                first = -1 if root else first
                ids, local, rev, masks, paired = prep.components(checks, columns, root)
                if 3 < masks.shape[1] < 7:
                    masks = np.pad(masks, ((0, 0), (0, 7 - masks.shape[1])))
                if self.wide and masks.shape[1] == 7:
                    masks = np.pad(masks, ((0, 0), (0, 1)))
                    paired = np.pad(paired, ((0, 0), (0, 1)))
                if self.heavy and not self.crowded and 8 < masks.shape[1] < 16:
                    masks = np.pad(masks, ((0, 0), (0, 16 - masks.shape[1])))
                    paired = np.pad(paired, ((0, 0), (0, 16 - paired.shape[1])))
                layers = np.zeros((4, masks.shape[1]), np.uint64)
                free = np.empty(masks.shape[1], np.uint64)
                neighbors = np.zeros((0, 3), np.uint64)
                if len(free) == 3 and np.ptp(columns[root:, 0]):
                    self.mixed = self.heavy and not self.crowded and not self.wide
                    neighbors = np.zeros((len(columns), 3), np.uint64)
                    for slot in range(1, columns.shape[1]):
                        valid = columns[:, 0] >= slot
                        neighbors[valid] |= masks[columns[valid, slot]]
                    masks = np.pad(masks, ((0, 0), (0, 1)))
                    free = np.empty(4, np.uint64)
                    layers = np.zeros((6, 4), np.uint64)
                    if self.mixed and self.copies:
                        self.source = root
                    if self.mixed and enrich and capacity:
                        self.source = root
                        parts = np.unique(ids[root:])
                        source_rows = []  # rows of the first component, relabelled for the components isomorphic to it
                        for number, comp in enumerate(parts):
                            group = np.flatnonzero(ids == comp)
                            perms = []
                            for generator in gens:
                                target = inverse[np.asarray(generator)[order[group]]]
                                if np.all(ids[target] == comp):
                                    perms.append([1 << int(idx) for idx in local[target]])
                            mirror = self.copies.get(int(group[0]))
                            if mirror is None:
                                rows = shorten.synthesize(columns, group, masks, 9, 7, perms)
                            else:
                                rows = source_rows
                            limit = capacity // (len(parts) - number)
                            subset = []
                            for position, (support, witness, bits) in enumerate(rows):
                                if len(witness) > limit or len(self.records) + len(refs) >= 64 * len(checks):
                                    continue
                                if mirror is not None:
                                    witness = mirror[0][witness]
                                    if np.min(witness) < 0:
                                        break
                                    support = group[local[support]]
                                    mirror[0][pool[0][position][0]] = first_extra + len(self.records)
                                subset.append((first_extra + len(self.records), support, bits))
                                self.records.append(witness)
                                capacity -= len(witness)
                                limit -= len(witness)
                            pool[comp] = subset
                            if not number:
                                source_rows = [
                                    (support, self.records[label - first_extra], bits)
                                    for label, support, bits in subset
                                ]
            island = local, rev[ids[root]], masks, free
            subset = pool.get(ids[root], []) if len(neighbors) else []
            extra = np.zeros((len(subset), 4), np.uint64)
            for idx, (label, support, bits) in enumerate(subset):
                extra[idx, :3] = bits[:3]
                extra[idx, 3] = label
            self.extras[root] = extra
            self.parts[root] = island, (layers, *self.scratch, paired), neighbors
        if self.records:
            self.header = prep.header(len(checks), order, refs, gens, self.records)
            extended = np.zeros((first_extra + len(self.records), max(10, checks.shape[1])), np.int32)
            extended[: len(checks), : checks.shape[1]] = checks
            for entries in pool.values():
                for label, support, bits in entries:
                    extended[label, 0] = len(support)
                    extended[label, 1 : len(support) + 1] = support
            self.graph = extended, *self.graph[1:]
        self.stream = np.empty(1 << 19, np.uint8)
        self.translation = np.empty(len(self.stream) * 4, np.uint8)

    def level(self, limit, proof, trace=None):
        proof(prep.varints([1, limit]) + self.split)
        total = 1
        control = self.stack[0]
        pieces = []
        length = visits = 0
        for item in self.roots:
            root = int(item)
            if root in self.copies and pieces:
                mirror = self.copies[root]
                converted = []
                for chunk in pieces:
                    size = remap.translate(chunk, 0, len(chunk), self.translation, *mirror)
                    if size < 0:
                        break
                    converted.append(self.translation[:size].tobytes())
                else:
                    for piece in converted:
                        proof(piece)
                    total += visits
                    if trace is not None:
                        trace(root, int(self.graph[1][root, 0]), visits)
                    continue
            save = root == self.source and bool(self.copies)
            island, workspace, neighbors = self.parts[root]
            local, reverse, masks, free = island
            start = int(local[root])
            word = start >> 6
            free[:word] = 0
            free[word] = ((1 << 64) - 1) ^ ((1 << (start & 63)) - 1)
            free[word + 1 :] = np.uint64(0xFFFFFFFFFFFFFFFF)
            control.fill(0)
            control[4] = root
            div, cut, bias, grow = 1, 2, 0, 0
            if self.wide:
                bias, grow, cut = -4, 3, 3
            elif self.heavy:
                div, grow = 2, 2
                if self.crowded and len(free) > 3:
                    bias, cut, grow = -6, 12, 1
                elif not self.crowded:
                    bias = -1
                    if len(free) > 7:
                        cut = 3
            else:
                cut, bias = 7, 2
            if self.heavy and not self.crowded and len(free) == 16:
                div, cut = 2, 10
                bias = 0
                grow = 5 if self.copies else 3
            while True:
                used, reason = walk(
                    limit,
                    root,
                    self.graph,
                    self.stack,
                    island,
                    workspace,
                    self.stream,
                    div,
                    cut,
                    bias,
                    grow,
                    neighbors,
                    self.extras[root],
                )
                if used:
                    proof(self.stream[:used].tobytes())
                if save:
                    length += used
                    if reason == 2 or length > 96 * 1024 * 1024:
                        save = False
                        pieces.clear()
                    elif used:
                        pieces.append(self.stream[:used].copy())
                    visits = int(control[5])
                if reason == 0:
                    break
                if reason == 2:
                    if callable(self.gbasis):
                        self.gbasis = self.gbasis()
                    self.original[self.order] = self.stack[3]
                    if not is_stab(self.original, self.gbasis, self.temp):
                        proof(b"\x03")
                        return -1
            total += int(control[5])
            if trace is not None:
                trace(root, int(self.graph[1][root, 0]), int(control[5]))
        proof(b"\x02")
        return total


def run(ctx, check, stab, groups, gens, basis, limit, step, probe=None):
    maximum = min(124, int(ctx.upper_bound) - 1)
    prover = Prover(check, stab, groups, gens, basis, maximum, False)
    ctx.proof(prover.header)
    sparse_orbits = step == 1 and prover.heavy and len(groups) == len(check[2]) - 1
    if sparse_orbits:
        limit = max(limit, min(maximum, int(np.min(np.diff(check[2]))) + 3))
    if probe and prover.wide and limit + 2 * step <= maximum:
        limit += 2 * step
    history = []
    pending = bytearray()
    enriched = False
    mirror = step == 1 and prover.mixed and bool(prover.copies)
    if mirror:
        limit = max(limit, min(maximum, 11))

    def emit(chunk):
        if not pending and len(chunk) >= 262144:
            ctx.proof(chunk)
            return
        pending.extend(chunk)
        if len(pending) >= 262144 or chunk in (b"\x02", b"\x03"):
            ctx.proof(bytes(pending))
            pending.clear()

    while limit <= maximum:
        started = ctx.elapsed()
        nodes = prover.level(limit, emit if prover.heavy else ctx.proof)
        if nodes < 0:
            break
        elapsed = ctx.elapsed()
        duration = elapsed - started
        ctx.log("stepped", limit, nodes, duration, elapsed)
        history.append((limit, nodes))
        limit += step
        if probe and len(history) == 2 and limit <= maximum and probe(prover.header):
            return
        if mirror and not enriched and limit <= maximum and limit == 15 and elapsed < 0.067:
            continue
        if step == 1 and prover.mixed and not enriched and limit <= maximum and nodes >= 6000:
            enriched = True
            prover = Prover(check, stab, groups, gens, prover.gbasis, maximum)
            if prover.records:
                ctx.proof(prover.header)
                history.clear()
                limit = min(maximum, limit + 2 + int(bool(prover.copies) and not (mirror and limit == 16)))
                continue
        if prover.records:
            if prover.copies:
                continue
            if len(history) == 1 and limit < maximum and duration * 9.2 < 0.96 * (3 - elapsed):
                limit += 1
            elif len(history) >= 2 and limit < maximum and 5 < elapsed < 18:
                prev, count = history[-2]
                ratio = max(2.8, (nodes / count) ** (1 / (limit - 1 - prev)))
                if duration * ratio > 0.85 * (30 - elapsed) and duration * ratio**2 < 1.08 * ctx.time_left():
                    limit += 1
            continue
        if sparse_orbits and len(history) == 2 and limit < maximum:
            ratio = nodes / max(1, history[0][1])
            if max(duration, nodes * 2.4e-6) * ratio**2 < 0.95 * (1.0 - elapsed):
                limit += 1
        if mirror and not enriched and limit == 13 and limit < maximum:
            limit += 1
            continue
        if step == 1 and len(history) >= 3 and limit < maximum:
            prev, count = history[-3]
            ratio = max(1.8, (nodes / count) ** (1 / (limit - 1 - prev)))
            remaining = ctx.time_left()
            both = duration * ratio * (1 + ratio)
            direct = duration * ratio**2
            if prover.mixed and nodes > 700:
                cost = max(duration, nodes * 3.55e-6) * ratio**2
                if elapsed < 0.1 and cost < 0.91 * (0.1 - elapsed):
                    limit += 1
                elif elapsed < 1 and cost < 0.78 * (1 - elapsed):
                    limit += 1
                elif elapsed < 1 and nodes > 30000 and cost < 1.08 * (3 - elapsed):
                    limit += 1
                elif 2 < elapsed < 6 and cost < 1.09 * (30 - elapsed):
                    limit += 1
            elif elapsed < 1 and nodes > 700:
                deadline = 0.1 if elapsed < 0.1 else 1.0
                work = max(duration, nodes * (2.4e-6 if prover.heavy else 1.9e-6))
                if work * ratio**2 < 0.95 * (deadline - elapsed):
                    limit += 1
            elif prover.crowded and ratio > 3.5 and limit + 1 == maximum:
                if both > 0.94 * remaining and direct < remaining * 1.18:
                    limit = maximum
            elif not prover.heavy and direct < 1.04 * remaining and both > 0.70 * remaining:
                limit += 1
            elif prover.heavy and direct < 0.94 * remaining and both > 0.99 * remaining:
                limit += 1
