"""Lower-bound search for large codes in which every qubit has column weight 3, all check rows have the same weight
between 9 and 18, and two rows share at most one qubit. Its extra checks are the three pair sums at every qubit and
star checks (a row plus one other row through each of its qubits, possibly skipping one), ordered with statistics from
a short training search. The runner calls run() on such codes."""

import numpy as np
from numba import njit

from . import terms, tree
from .blocks import words_for
from .order import arrange, rank_rows


@njit(cache=True)
def expand(starts, indices):
    counts = (starts[1:] - starts[:-1]).astype(np.int32)
    table = np.full((len(counts), max(1, counts.max())), -1, np.int32)
    for row in range(len(counts)):
        for slot in range(counts[row]):
            table[row, slot] = indices[starts[row] + slot]
    return table, counts


def convert(data):
    return expand(*data[:2]) + expand(*data[2:4])


def orient(checks, stabs, perms):
    rows, sizes, cols, degrees = checks
    order, starts = arrange(perms, cols, degrees, sizes, 0)
    rank_rows(order, cols, degrees, rows)
    rank_rows(order, stabs[2], stabs[3], stabs[0])
    return checks, stabs, order, starts, perms


def train(graph, scratch, options):
    checks, stabs, order, starts, perms = graph
    space, work, live, stack, control, buf = scratch
    widths, odd, flags, hits, state, free = live
    kind, index, size, choices, selected, queue, saved = stack
    widths[:] = checks[1]
    flags.fill(-1)
    state.fill(0)
    hits.fill(0)
    control.fill(0)
    free.fill(np.iinfo(np.uint64).max)
    kind[0] = 0
    index[0] = 0
    size[0] = len(starts) - 1
    selected[0] = -1
    stats = np.zeros((max(10, len(widths)), 32), np.int64)
    training = options.copy()
    training[0] = -4
    tree.run(6, checks, stabs, order, starts, terms.empty()[1], *scratch, stats, training)
    return stats[: len(widths), : checks[0].shape[1]].astype(np.int32)


def run(ctx, check, stab, syms, first):
    width = int(check[4][0])
    bits = len(check[2]) - 1
    height = len(check[4])
    if (
        not 9 <= width <= 18
        or np.ptp(check[4])
        or bits < 16 * width**2
        or not len(stab[4])
        or stab[4].max() > 64
        or np.diff(stab[2]).max() > 32
    ):
        return False
    count = (128 - 2 * width) // (width + 1)
    if height * (count + 1) * words_for(bits) > 1 << 26:
        return False
    checks = convert(check)
    rows, sizes, cols, degrees = checks
    if not terms.linear(rows, cols):
        return False
    perms = np.ascontiguousarray(syms, dtype=np.int32).reshape(-1, bits)
    graph = orient(checks, convert(stab), perms)
    order = graph[2]
    target = min(int(ctx.upper_bound) - 2, 96)
    scratch = tree.allocate(checks, graph[1], target)
    # empirical settings of train and the packing closures
    options = np.array([4, 2, count, 6, 3, 2, 10, 4, 100], np.int32)
    heat = train(graph, scratch, options)
    sums, layout = terms.stars(rows, cols, count, count, 574, heat, count // 2)
    ctx.proof(terms.header(height, order, sums, perms))
    basis = []
    if first == 10 and target >= 12:
        first = 12
    for bound in range(first, target + 1, 2):
        success, nodes, stats = tree.level(ctx, bound, *graph, layout, scratch, options, basis)
        ctx.log("wide", bound, nodes, ctx.elapsed())
        if not success:
            break
    return True


def warmup(ctx):
    offsets = np.arange(4, dtype=np.int64)
    sites = np.arange(3, dtype=np.int64)
    checks = convert((offsets, sites, offsets, sites))
    graph = orient(checks, checks, np.empty((0, 3), np.int32))
    rows = np.zeros((3, 1), np.int32)
    cols = np.arange(3, dtype=np.int32).reshape(1, 3)
    terms.linear(rows, cols)
    sums, layout = terms.stars(rows, cols, 2, 0, 5, rows, 0)
    terms.header(3, graph[2], sums, graph[4])
    scratch = tree.allocate(checks, checks, 3)
    tree.level(ctx, 1, *graph, layout, scratch, np.zeros(9, np.int32), [])
