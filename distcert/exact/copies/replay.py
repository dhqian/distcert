"""Proofs for codes whose Tanner graph, without its heavy qubits, splits into isomorphic copies of one local code.

decompose removes the qubits of high degree and checks that the rest splits into isomorphic components. Replay
proves the root branches of the heavy qubits with tree.Engine, proves the branches of the first copy once on the
local code with dense.Search, and writes those records again for every copy with the qubit and check indices
relabelled (relocate).
"""

import igraph as ig
import numpy as np
from numba import njit
from ..witness_algebra import sparse
from .css import mask, orbits, reduce_row
from .packing import put
from .tree import Engine
from ..dense import Search, Basis


@njit(cache=True, inline="always")
def read(raw, index):
    value = 0
    shift = 0
    while raw[index] >= 128:
        value |= (raw[index] & 127) << shift
        index += 1
        shift += 7
    return value | (raw[index] << shift), index + 1


@njit(cache=True, no_cfunc_wrapper=True)
def relocate(raw, mapping, qubits, target):
    index = 0
    pos = 0
    while index < len(raw):
        code = raw[index]
        target[pos] = code
        index += 1
        pos += 1
        if code == 0x12:
            qubit, index = read(raw, index)
            pos = put(target, pos, qubits[qubit])
            continue
        count = 1
        if code == 0x21:
            cap, index = read(raw, index)
            pos = put(target, pos, cap)
        if code == 0x20 or code == 0x21:
            count, index = read(raw, index)
            pos = put(target, pos, count)
        for item in range(count):
            row, index = read(raw, index)
            pos = put(target, pos, mapping[row])
            if code == 0x21:
                weight, index = read(raw, index)
                pos = put(target, pos, weight)
    return pos


def decompose(checks, syms, adj=None):
    rows, cols = sparse(checks) if adj is None else adj
    degrees = cols[:, 0]
    threshold = np.mean(degrees) * 1.3
    heavy = np.flatnonzero(degrees > threshold).tolist()
    if not heavy or np.any(degrees == 0):
        return None
    nrows, nbits = checks.shape
    orbit_list = orbits(range(nbits), syms)
    edges = []
    for index, group in enumerate(orbit_list):
        if degrees[group[0]] <= threshold:
            edges.extend((bit, nbits + nrows + index) for bit in group)
    left = np.repeat(np.arange(nrows), rows[:, 0])
    right = rows[:, 1:][np.arange(rows.shape[1] - 1) < rows[:, :1]]
    keep = degrees[right] <= threshold
    edges.extend(zip(right[keep].tolist(), (left[keep] + nbits).tolist()))
    graph = ig.Graph(n=nbits + nrows + len(orbit_list), edges=edges)
    parts = [part for part in graph.components() if len(part) > 1]
    if len(parts) < 2 or len(parts) > 64 or min(map(len, parts)) != max(map(len, parts)):
        return None
    base = graph.induced_subgraph(parts[0])

    def partition(part):
        return [0 if item < nbits else 1 if item < nbits + nrows else 2 for item in part]

    colors = partition(parts[0])
    size = colors.count(0)
    height = colors.count(1)
    copies = []
    for part in parts:
        other = graph.induced_subgraph(part)
        match, perm, _ = base.isomorphic_bliss(other, color1=colors, color2=partition(part), return_mapping_12=True)
        if not match:
            return None
        image = np.array(part, dtype=np.int32)[perm]
        copies.append((image[:size], image[size : size + height] - nbits))
    first, rows = copies[0]
    reverse = {bit: index for index, bit in enumerate(first)}
    local_syms = [[reverse[sym[bit]] for bit in first] for sym in syms]
    local = checks[np.ix_(rows, first)]
    return local, local_syms, copies, heavy


def probe_order(local, syms, order, slope):
    groups = orbits(order, syms)
    if not 2 <= len(groups) <= 16 or local.sum(1).mean() < 10:
        return order
    empty = np.empty((0, local.shape[1]), np.uint8)
    adj = sparse(local), sparse(empty)
    estimates = []

    def discard(*args):
        pass

    for group in groups:
        first = group[0]
        priority = [first] + [bit for bit in order if bit != first]
        probe = Engine(local, empty, syms, "X", [], priority, slope=slope, rounds=-28, adj=adj, probe=True)
        probe.greedy = np.bool_(True)
        probe.work[-1][0] = 130
        for nodes in probe.level(8, discard, discard, maxnodes=3000, stop=1, fragment=True):
            if nodes >= 3000:
                break
        estimates.append((int(probe.histogram.sum()), first))
    roots = [first for count, first in sorted(estimates)]
    return roots + [bit for bit in order if bit not in roots]


class Replay:
    def __init__(self, checks, stabs, syms, sector, pivots, parts, local_order=None, slope=0.16, adj=None):
        local, local_syms, copies, heavy = parts
        self.sector = sector
        self.pivots = pivots
        self.copies = copies
        if local_order is None:
            local_order = np.argsort(-local.sum(0, dtype=np.int32), kind="stable").tolist()
            local_order = probe_order(local, local_syms, local_order, slope)
        groups = orbits(local_order, local_syms)
        empty = np.zeros((0, local.shape[1]), np.uint8)
        self.sub = Search(local, empty, Basis(empty), local_syms, groups, slope=0.4, denom=5, limit=22, grow=3)
        local_order = self.sub.data.order.tolist()
        order = heavy + [int(bits[index]) for bits, rows in copies for index in local_order]
        self.main = Engine(checks, stabs, syms, sector, pivots, order, slope=0.42, rounds=14, adj=adj)
        self.stop = len(self.main.roots) - len(groups) * len(copies)
        self.translated = np.empty(5 * len(self.sub.out), np.uint8)

    def level(self, limit, send, submit):
        done = yield from self.main.level(limit, send, submit, stop=self.stop)
        if not done:
            return False
        cache = []
        volume = 0
        for chunk in self.sub.level(limit, fragment=True):
            raw = np.frombuffer(chunk, np.uint8)
            volume += len(raw)
            if volume > 360 << 20:
                send(self.sector, b"\3")
                return False
            cache.append(raw)
            size = relocate(raw, self.copies[0][1], self.copies[0][0], self.translated)
            send(self.sector, self.translated[:size].tobytes())
            if self.sub.witness is not None:
                candidate = self.copies[0][0][self.sub.witness].tolist()
                if reduce_row(mask(candidate), self.pivots):
                    submit(self.sector, candidate)
                send(self.sector, b"\3")
                return False
            yield size
        for bits, rows in self.copies[1:]:
            for raw in cache:
                size = relocate(raw, rows, bits, self.translated)
                send(self.sector, self.translated[:size].tobytes())
                yield size
        send(self.sector, b"\2")
        return True
