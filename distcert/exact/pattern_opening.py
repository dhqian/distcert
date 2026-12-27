"""Opening levels for codes whose low-degree qubits form identical copies of one pattern, by copying one subtree.

identify maps the first copy onto every other copy along the coloured graph of run.bundle. opening writes, for levels
10 and 12, the subtrees rooted at the higher-degree orbits, then the subtree rooted at the orbits of the first copy,
and copy_tree translates the records of that subtree into the qubits and checks of every other copy. train runs
mixed_degree_setup.advance(proof, 12) and then the proof kernel through level 12, discarding its output.
"""

import numpy as np
from numba import njit
from .main_kernel import radial, memory
from .trees import orbit_order, prepare, mask_tables, stack, write


@njit(cache=True, no_cfunc_wrapper=True)
def identify(graph, colors, size, checks, small, large):
    width = small + large
    base = width * width
    end = size + checks
    maps = np.full((small, end), -1, np.int32)
    empty = maps[:0]
    first = np.full(small, -1, np.int32)
    for col in range(size):
        part = colors[col] // width
        if part < small and colors[col] % width == 0:
            first[part] = col
    if first.min() < 0:
        return empty
    for part in range(small):
        visited = np.zeros(end, np.uint8)
        image = maps[part]
        pending = np.empty(end, np.int32)
        pending[0] = first[0]
        image[first[0]] = first[part]
        visited[first[part]] = 1
        tail = 1
        for pos in range(end):
            if pos == tail:
                break
            source = pending[pos]
            target = image[source]
            if source < size:
                if target >= size or colors[target] != colors[source] + part * width:
                    return empty
                degree = large
            else:
                if target < size or colors[target] != colors[source] + part * large:
                    return empty
                degree = small
            if graph[source, 0] < degree or graph[target, 0] < degree:
                return empty
            for idx in range(1, degree + 1):
                left = graph[source, idx]
                right = graph[target, idx]
                if left >= end or right >= end:
                    return empty
                if image[left] < 0:
                    if visited[right]:
                        return empty
                    visited[right] = 1
                    image[left] = right
                    pending[tail] = left
                    tail += 1
                elif image[left] != right:
                    return empty
        for vertex in range(end):
            label = colors[vertex] // width if vertex < size else (colors[vertex] - base) // large
            if (label == part) != bool(visited[vertex]):
                return empty
    return maps


@njit(cache=True, no_cfunc_wrapper=True)
def copy_tree(block, maps, size, buf):
    offset = 0
    for part in range(1, len(maps)):
        index = 0
        while index < len(block):
            opcode = block[index]
            if opcode not in (16, 18, 32, 38) or offset + 128 >= len(buf):
                return 0
            buf[offset] = opcode
            offset += 1
            index += 1
            count = 1
            if opcode == 32:
                count = block[index]
                index += 1
                if count > 32:
                    return 0
                buf[offset] = count
                offset += 1
            shift = 0 if opcode == 18 else size
            for pos in range(count):
                value = np.int64(block[index])
                index += 1
                if value >= 128:
                    value += (np.int64(block[index]) << 7) - 128
                    index += 1
                image = maps[part, value + shift] - shift
                if image < 0:
                    return 0
                offset = write(buf, offset, image)
    return offset


def layout(cols, syms, maps):
    size = len(cols)
    base = np.flatnonzero(maps[0, :size] >= 0)
    minimum = cols[:, 0].min()
    high = np.flatnonzero(cols[:, 0] > minimum)
    order = np.r_[high, maps[:, base].ravel()].astype(np.int32)
    if not np.array_equal(np.sort(order), np.arange(size)):
        return None
    roots, orbits = orbit_order(order, syms)
    top = int(np.sum(cols[roots, 0] > minimum))
    period, rem = divmod(len(roots) - top, len(maps))
    if rem or not period or not top:
        return None
    if not np.array_equal(orbits[maps[:, base]], orbits[base] + period * np.arange(len(maps))[:, None]):
        return None
    return order, top, period


def subtree(problem, begin, end, target, buf):
    data, cols, stabs, stabcols, span, tables = problem
    state = memory(len(cols), len(data[0]), len(stabs), target)
    state[8][0] = begin
    section = (*data[:2], data[2][:end], *data[3:])
    length, status = radial(target, buf, section, cols, stabs, stabcols, span, tables, state, 100000, 0)
    return length - 1 if status == 1 else -1


def opening(run, certificate, targets=(10, 12)):
    rows, cols = run.adj[0]
    stabs, stabcols = run.adj[1]
    graph, colors, small, large = run.bundle
    if (
        max(run.size, len(rows)) >= 1 << 14
        or large != cols[:, 0].min()
        or not np.all((cols[rows[:, 1:], 0] == large).sum(axis=1) == small)
    ):
        return 0
    maps = identify(graph, colors, run.size, len(rows), small, large)
    if not len(maps):
        return 0
    syms = np.array(run.gens[:16], np.int32)
    plan = layout(cols, syms, maps)
    if plan is None:
        return 0
    order, top, period = plan
    data = prepare(rows, cols, stabs, order, syms, run.rng.bit_generator.random_raw(len(rows)))
    joint, edge, suffix, _ = mask_tables(data[0], cols, data[3], data[2])
    empty = np.empty((0, 0), np.int32)
    tools = (np.empty((4, 0), np.uint64), np.empty((4, 0), np.uint64), np.empty(64, np.int32))
    shells = (empty, empty, np.empty((0, 0), np.uint16))
    tables = (joint, edge, suffix, np.empty((0, 0), np.int16), data[6], shells[2], empty, tools, shells)
    echelon, marked, _, _, rev = run.fac[1]
    high = data, cols, stabs, stabcols, (echelon, marked, rev), tables
    # The copy maps preserve only the checks, so the template subtree is built without stabilizers: it uses no
    # CLOSE_STAB, and a node with zero syndrome (rule R2) counts as a failure, which discards the template.
    low = data, cols, stabs, np.zeros_like(stabcols), (echelon, np.zeros_like(marked), rev), tables
    prefix = certificate(order, len(rows), syms, empty)
    split = bytes([19, len(syms), *range(len(syms))])
    buf = np.empty(1 << 20, np.uint8)
    tail = np.empty(4 << 20, np.uint8)
    bound = 0
    for target in targets:
        if run.upper <= target:
            break
        first = subtree(high, 0, top, target, buf)
        if first < 0:
            break
        block = buf[first:]
        length = subtree(low, top, top + period, target, block)
        if length <= 0:
            break
        extra = copy_tree(block[:length], maps, run.size, tail)
        if not extra:
            break
        run.ctx.proof(
            "X",
            prefix + bytes([1, target]) + split + buf[: first + length].tobytes() + tail[:extra].tobytes() + b"\x02",
        )
        prefix = b""
        bound = target + 2
    return bound


def train(proof, fans):
    fans.advance(proof, 12)
    run = proof.run
    state = stack(run.size, len(proof.problem[0][0]), len(proof.problem[2]), 12)
    while True:
        _, status = proof.kernel(12, run.buf, *proof.problem, state, 90000, proof.mode)
        if status:
            return


def warmup():
    graph = np.zeros((3, 3), np.int32)
    identify(graph, np.zeros(3, np.int32), 2, 1, 1, 1)
    copy_tree(np.array([16, 0], np.uint8), graph, 2, np.empty(256, np.uint8))
