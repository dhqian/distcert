"""Opening proof search for sector X of (3,6)-regular codes with an X-Z duality and at most eight qubit orbits.

opening applies when no two checks share more than one qubit. It looks for a light witness, proves the levels from 14 up
to 16 or 18 with tree.advance, using extra checks shaped as rings (rings), and then passes the proof on to kit.handoff
or regular36_symmetric.take_over. group, used by the warm-up, computes the automorphisms of a pair of check matrices
together with an X-Z duality.
"""

import igraph as ig
import numpy as np
from .. import regular36_symmetric
from ..kit import handoff
from numba import njit
from . import rings, tree, witness


def group(first, second):
    rows, size = first.shape
    total = rows + len(second)
    end = size + total
    colors = [0] * size + [1] * total + [2, 2]
    colors_side = [end] * rows + [end + 1] * len(second)
    which, bits = np.vstack((first, second)).nonzero()
    edges = list(zip((which + size).tolist(), bits.tolist()))
    edges.extend(enumerate(colors_side, size))
    graph = ig.Graph(end + 2, edges)
    gens = graph.automorphism_group(color=colors)
    dual = None
    keep = []
    for gen in gens:
        vec = np.array(gen[:size], dtype=np.int32)
        if gen[end] == end:
            keep.append(vec)
        elif dual is None:
            dual = vec
            keep.append(vec[vec])
        else:
            keep.append(dual[vec])
    if dual is not None:
        keep.extend([dual[gen[dual]] for gen in keep])
    return dual, compress(np.asarray(keep, dtype=np.int32).reshape(-1, size), size)


@njit(cache=True, no_cfunc_wrapper=True)
def compress(gens, size):
    labels = np.arange(size, dtype=np.int32)
    take = 0
    for index in range(len(gens)):
        changed = False
        for bit in range(size):
            head = labels[bit]
            tail = labels[gens[index, bit]]
            while labels[head] != head:
                head = labels[head]
            while labels[tail] != tail:
                tail = labels[tail]
            if head != tail:
                labels[max(head, tail)] = min(head, tail)
                changed = True
        if changed:
            gens[take] = gens[index]
            take += 1
            for bit in range(size):
                labels[bit] = labels[labels[bit]]
            if take == 256 or np.max(labels) == 0:
                break
    return gens[:take], labels


def varints(data):
    result = bytearray()
    for integer in data:
        value = int(integer)
        while value >= 128:
            result.append((value & 127) | 128)
            value >>= 7
        result.append(value)
    return bytes(result)


def header(size, rows, order, extra, gens):
    body = varints([size, rows, 1]) + varints(order) + varints([len(extra)])
    body += b"".join(varints([len(line), *line]) for line in extra)
    body += varints([len(gens)]) + b"".join(map(varints, gens)) + bytes(6)
    return b"FDLB\x05" + len(body).to_bytes(4, "little") + body


def level(bound, gens):
    return varints([1, bound, 0x13, len(gens), *range(len(gens))])


def _search(checks, edges, tags, graph, reps, ctx, sector):
    size = len(checks[1])
    columns = witness.packed(checks[1], len(checks[0]))
    for root in reps[:4]:
        order = np.argsort(-witness.heat(*edges, size, int(root), 12))
        bits = witness.paired(columns, tags, order, 80)
        if len(bits):
            best = min((witness.reduce_support(bits, graph[2], graph[3], 48, step) for step in range(8)), key=len)
            ctx.submit_if_better(sector, best.tolist())


def opening(run):
    ctx = run.ctx
    checks, stabs = run.adj
    size = run.size
    if not regular36_symmetric.regular(stabs) or not run.proofs[0].single_intersection:
        return False
    maps = np.array(run.gens, dtype=np.int32, order="C", copy=True).reshape(-1, size)
    maps, labels = compress(maps, size)
    if len(np.unique(labels)) > 8:
        return False
    # empirical settings of the branch cost and the layout in tree.py
    params = np.array([28, 32, 0, 0, -28, 2], np.int64)
    edges = tree.edges(checks[0])
    problem = tree.make_layout(checks, stabs, edges, labels, params)
    if problem is None:
        return False
    graph, reps, suffix, order, charge = problem
    rows, cols = graph[:2]
    tags = run.rng.bit_generator.random_raw(size)
    pivots = witness.elimination(witness.packed(stabs[0], size), tags)
    _search(checks, edges, tags, graph, reps, ctx, "X")
    if ctx.best_weight is None:
        return False
    limit = min(2 * len(rows) // 3, 192)
    extra = rings.static(rows, cols, charge, min(limit, 64))
    lower = 0
    target = 14
    while lower < ctx.best_weight and ctx.time_left() > 0:
        bound = min(target, ctx.best_weight - 2)
        if bound < 2:
            return False
        samples = 512 if bound == 14 else 0
        memory = tree.memory(len(rows), size, bound, samples)
        bank = rings.bank(rows, size, extra)
        ctx.proof("X", header(size, len(rows), order, extra, maps) + level(bound, maps))
        while True:
            written, code = tree.advance(graph, bank, reps, suffix, pivots, params, *memory, run.buf, bound)
            ctx.proof("X", run.buf[:written].tobytes())
            if code:
                break
        if code > 0:
            ctx.submit_if_better("X", memory[2][2][:code].tolist())
            continue
        lower = bound + 2
        if lower >= ctx.best_weight:
            return True
        if bound >= 16:
            break
        records, state = memory[0]
        extra = rings.dictionary(rows, cols, records, min(samples, int(state[0])), limit, 0.01)
        count = memory[-1][-1]
        target = 18 if count < 7600 or (count < 10000 and ctx.elapsed() < 0.035) else 16
    run.upper = ctx.best_weight
    run.proofs[0].bound = lower
    if handoff.shells(run.proofs[0]):
        return True
    return regular36_symmetric.take_over(run, early=True)


def warmup(ctx):
    from ..witness_algebra import sparse

    unit = np.eye(19, dtype=np.uint8)
    left = unit ^ np.roll(unit, 1, axis=0) ^ np.roll(unit, 3, axis=0)
    right = unit ^ np.roll(unit, 4, axis=0) ^ np.roll(unit, 9, axis=0)
    checks = np.hstack((left, right))
    stabs = np.hstack((right.T, left.T))
    dual, (gens, labels) = group(checks, stabs)
    # empirical settings of the branch cost and the layout in tree.py
    params = np.array([28, 32, 0, 0, -28, 2], np.int64)
    checks, stabs = sparse(checks), sparse(stabs)
    edges = tree.edges(checks[0])
    graph, reps, suffix, order, charge = tree.make_layout(checks, stabs, edges, labels, params)
    tags = np.zeros(len(labels), np.uint64)
    pivots = witness.elimination(witness.packed(stabs[0], len(labels)), tags)
    _search(checks, edges, tags, graph, reps, ctx, "X")
    witness.reduce_support(np.arange(3), graph[2], graph[3], 10, 1)
    extra = rings.static(graph[0], graph[1], charge, 10)
    bank = rings.bank(graph[0], len(labels), extra)
    memory = tree.memory(len(checks[0]), len(labels), 6, 16)
    tree.advance(graph, bank, reps, suffix, pivots, params, *memory, np.empty(4096, np.uint8), 6)
    rings.dictionary(graph[0], graph[1], memory[0][0], 0, 12, 0.01)
