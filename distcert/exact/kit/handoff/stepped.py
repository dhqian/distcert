"""Level prover for one sector (Prover): each level opens with SPLIT_SYM over the symmetry generators, and the
subtree of every orbit representative is searched by multiwalk.walk.

The header declares sums of pairs of checks that share a qubit as extra checks and, for some codes, also sums of
checks whose restriction to one component of the later qubits has low weight (synthesize). For a component
isomorphic to the first one, the subtree of its first representative can be obtained by relabelling the records of
the first component (align and heavy_columns.translate).
"""

import numpy as np
from .. import crowded as prep
from .multiwalk import init_state, walk
import igraph as ig
from numba import njit
from ..multiwalk import population
from .support import sparse, is_stab
from .heavy_columns import translate


def local_graph(columns, positions):
    ranks = np.arange(columns.shape[1] - 1)
    valid = ranks < columns[positions, :1]
    entries = columns[positions, 1:][valid]
    rows, slots = np.unique(entries, return_inverse=True)
    matrix = np.zeros((len(rows), len(positions)), np.uint8)
    matrix[slots, np.nonzero(valid)[0]] = 1
    graph = ig.Graph.Biadjacency(matrix.tolist())
    colors = [0] * len(rows) + [2] + [1] * (len(positions) - 1)
    return graph, colors, rows, matrix


def align(checks, columns, order, roots, pairs):
    weights = columns[order, 0]
    cuts = roots[weights[roots] < weights[0]]
    if not len(cuts):
        return {}
    start = int(cuts[0])
    if not np.ptp(weights[start:]):
        return {}
    ids, _, _, masks, _ = prep.components(prep.relabel(checks, order.argsort().astype(np.int32)), columns[order], start)
    if masks.shape[1] != 3 or not 1 <= ids.max() <= 12:
        return {}
    owner = np.searchsorted(roots, np.arange(len(order)), side="right") - 1
    if np.any(ids != ids[roots[owner]]):
        return {}
    source = np.flatnonzero(ids == 0)
    ref, colors, rows, matrix = local_graph(columns, order[source])
    copies = {}
    for comp in range(1, ids.max() + 1):
        dest = np.flatnonzero(ids == comp)
        if len(dest) != len(source):
            continue
        graph, shade, active, other = local_graph(columns, order[dest])
        if len(active) != len(rows):
            continue
        ok, mapping, _ = ref.isomorphic_bliss(graph, color1=colors, color2=shade, return_mapping_12=True)
        if not ok:
            continue
        matched = np.asarray(mapping[: len(rows)])
        moved = np.asarray(mapping[len(rows) :]) - len(rows)
        if moved[0] != 0 or not np.array_equal(matrix, other[np.ix_(matched, moved)]):
            continue
        blocks = owner[dest[moved]]
        if not np.array_equal(blocks[:, None] == blocks[None, :], owner[dest, None] == owner[dest][None, :]):
            continue
        mapped = active[matched]
        old = pairs[np.ix_(rows, rows)]
        new = pairs[np.ix_(mapped, mapped)]
        valid = (old >= 0) & (new >= 0)
        tags = np.full(65 * len(checks), -1, np.int32)
        tags[rows] = mapped
        tags[old[valid]] = new[valid]
        order[dest] = order[dest[moved]]
        bitmap = np.full(len(order), -1, np.int32)
        bitmap[order[source]] = order[dest]
        copies[int(dest[0])] = (tags, bitmap)
    return copies


@njit(cache=True)
def eliminate(rows, size, order, keep, output, used):
    count = len(rows)
    words = rows.copy()
    for stage in range(count):
        for index in range(stage, size):
            pivot = order[index]
            mark = np.uint64(1) << (pivot & 63)
            found = -1
            for loc in range(stage, count):
                if words[loc, pivot >> 6] & mark:
                    found = loc
                    break
            if found >= 0:
                break
        if found < 0:
            return used
        order[stage], order[index] = order[index], order[stage]
        for part in range(3):
            words[stage, part], words[found, part] = words[found, part], words[stage, part]
        for loc in range(count):
            if loc != stage and words[loc, pivot >> 6] & mark:
                for part in range(3):
                    words[loc, part] ^= words[stage, part]
    for first in range(count):
        for second in range(first):
            bits0 = words[first, 0] ^ words[second, 0]
            bits1 = words[first, 1] ^ words[second, 1]
            bits2 = words[first, 2] ^ words[second, 2]
            for third in range(second + 1):
                left, mid, right = bits0, bits1, bits2
                if third < second:
                    left ^= words[third, 0]
                    mid ^= words[third, 1]
                    right ^= words[third, 2]
                weight = population(left) + population(mid) + population(right)
                if weight > keep:
                    continue
                known = False
                for index in range(used):
                    if left == output[index, 0] and mid == output[index, 1] and right == output[index, 2]:
                        known = True
                        break
                if not known:
                    output[used, 0], output[used, 1], output[used, 2] = left, mid, right
                    used += 1
                    if used == len(output):
                        return used
    return used


def synthesize(columns, group, masks, keep, passes, perms):
    rows = np.unique(np.concatenate([columns[col, 1 : columns[col, 0] + 1] for col in group]))
    if len(rows) >= len(group):
        return []
    table = masks[rows, :3].copy()
    output = np.empty((len(rows) * 8, 3), np.uint64)
    used = len(rows)
    output[:used] = table
    rng = np.random.default_rng(17)
    for repeat in range(passes):
        if used == len(output):
            break
        used = eliminate(table, len(group), rng.permutation(len(group)), keep, output, used)
    basis = {}
    for index, entry in enumerate(table):
        bits = int.from_bytes(entry.tobytes(), "little")
        choice = 1 << index
        while bits:
            lead = bits.bit_length()
            if lead not in basis:
                basis[lead] = bits, choice
                break
            raw, add = basis[lead]
            bits ^= raw
            choice ^= add
    records = []
    samples = sorted(
        (int.from_bytes(entry.tobytes(), "little") for entry in output[len(rows) : used]), key=int.bit_count
    )
    known = set(samples)
    for selected in samples:
        bits = selected
        indices = []
        while bits:
            indices.append((bits & -bits).bit_length() - 1)
            bits &= bits - 1
        for perm in perms:
            image = sum(perm[idx] for idx in indices)
            if image not in known and len(samples) < len(output):
                samples.append(image)
                known.add(image)
    for selected in sorted(known, key=int.bit_count)[: len(rows) * 3]:
        bits = selected
        choice = 0
        while bits:
            if bits.bit_length() not in basis:
                break
            raw, add = basis[bits.bit_length()]
            bits ^= raw
            choice ^= add
        if bits:
            continue
        support = [col for idx, col in enumerate(group) if selected >> idx & 1]
        witness = [row for idx, row in enumerate(rows) if choice >> idx & 1]
        entry = np.frombuffer(selected.to_bytes(24, "little"), np.uint64)
        records.append((support, witness, entry))
    return sorted(records, key=lambda item: (len(item[0]), len(item[1])))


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
            self.copies = align(checks, columns, order, self.roots, pairs)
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
                                rows = synthesize(columns, group, masks, 9, 7, perms)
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
        """Write level W = limit through proof and return the number of search nodes.

        Returns -1 after ABORT when a zero-syndrome In that is not a stabilizer was found; self.original then
        marks the qubits of In with 1.
        """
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
                    size = translate(chunk, 0, len(chunk), self.translation, *mirror)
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
