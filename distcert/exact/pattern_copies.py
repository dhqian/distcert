"""Proof for sector X of codes whose low-degree qubits form identical copies of one small pattern.

aligned recognises the layout from run.bundle: a set of qubits of higher degree, and copies of a pattern matrix whose
checks and qubits are matched across copies by pattern_opening.identify. At each level, the subtrees rooted at the
higher-degree orbits are written by shallow or pattern_opening.subtree, and the subtree of the pattern is one token
sequence from pattern_template that is translated into the qubit and check indices of every copy. prove returns the
lower bound proved, or 0.
"""

import numpy as np
from . import pattern_template
from . import pattern_opening
from numba import njit
from .trees import prepare, mask_tables, orbit_order, write


@njit(cache=True, no_cfunc_wrapper=True)
def recode(rows, cols):
    base = rows.shape[1] + 128
    packed = np.zeros((len(rows), base + cols.shape[1]), np.int32)
    for part in range(len(rows)):
        for pos in range(packed.shape[1]):
            if pos < 128:
                value = pos
            elif pos < base:
                value = rows[part, pos - 128]
            else:
                value = cols[part, pos - base]
            packed[part, pos] = (
                (value & 127) | ((value >= 128) << 7) | ((value >> 7) << 8) | ((1 + (value >= 128)) << 16)
            )
    return packed


@njit(cache=True, no_cfunc_wrapper=True)
def expand_table(packed):
    fixed = np.empty((len(packed), 2 * packed.shape[1]), np.uint8)
    for part in range(len(packed)):
        for idx in range(128):
            fixed[part, idx] = idx
        for idx in range(128, packed.shape[1]):
            word = packed[part, idx]
            fixed[part, 2 * idx] = word | 128
            fixed[part, 2 * idx + 1] = word >> 8
    return fixed


@njit(cache=True, _nrt=False, no_cfunc_wrapper=True)
def expand_ids(tokens, wide):
    offset = 0
    for idx in range(len(tokens)):
        token = tokens[idx]
        wide[offset] = token if token < 128 else token * 2
        wide[offset + 1] = token * 2 + 1
        offset += 1 + (token >= 128)
    return offset


@njit(cache=True, _nrt=False, no_cfunc_wrapper=True)
def scatter(indices, table, buffer):
    offset = 0
    for part in range(len(table)):
        for idx in range(len(indices)):
            buffer[offset + idx] = table[part, indices[idx]]
        offset += len(indices)
    return offset


@njit(cache=True, _nrt=False, no_cfunc_wrapper=True)
def repeat(tokens, lookup, buffer):
    offset = 0
    for pos in range(len(tokens)):
        word = lookup[tokens[pos]]
        buffer[offset] = word
        buffer[offset + 1] = word >> 8
        offset += word >> 16
    return offset


@njit(cache=True, no_cfunc_wrapper=True)
def verify(rows, cols, rowmap, colmap, width):
    local = np.full(len(cols), -1, np.int32)
    matrix = np.zeros((rowmap.shape[1], colmap.shape[1]), np.uint8)
    for part in range(len(colmap)):
        for slot in range(colmap.shape[1]):
            local[colmap[part, slot]] = slot
        for idx in range(rowmap.shape[1]):
            row = rowmap[part, idx]
            count = 0
            for pos in range(1, rows[row, 0] + 1):
                slot = local[rows[row, pos]]
                if slot >= 0:
                    if part == 0:
                        matrix[idx, slot] = 1
                    elif not matrix[idx, slot]:
                        return matrix[:0]
                    count += 1
            if count != width:
                return matrix[:0]
        for col in colmap[part]:
            local[col] = -1
    return matrix


def aligned(run):
    rows, cols = run.adj[0]
    graph, colors, small, large = run.bundle
    if (
        large != 4
        or not 2 <= small <= 16
        or not np.all(rows[:, 0] == small + large)
        or np.min(cols[:, 0]) != large
        or np.max(cols[:, 0]) <= large
        or max(run.size, len(rows)) >= 16384
        or rows.shape[1] > 17
        or not np.all((cols[rows[:, 1:], 0] == large).sum(axis=1) == small)
    ):
        return None
    maps = pattern_opening.identify(graph, colors, run.size, len(rows), small, large)
    if not len(maps):
        return None
    base = np.flatnonzero(maps[0, : run.size] >= 0)
    first = np.flatnonzero(maps[0, run.size :] >= 0)
    colmap = np.ascontiguousarray(maps[:, base])
    rowmap = np.ascontiguousarray(maps[:, run.size + first] - run.size)
    if not np.array_equal(np.sort(rowmap.ravel()), np.arange(len(rows))):
        return None
    high = np.flatnonzero(cols[:, 0] > large)
    if not np.array_equal(np.sort(np.r_[high, colmap.ravel()]), np.arange(run.size)):
        return None
    mat = verify(rows, cols, rowmap, colmap, small)
    if not len(mat) or not np.all(mat.sum(0) == large):
        return None
    syms = np.asarray(run.gens[:16], np.int32)
    order = np.r_[high, colmap.ravel()].astype(np.int32)
    roots, orbits = orbit_order(order, syms)
    top = int(np.sum(cols[roots, 0] > large))
    if not top or len(roots) - top != small * small:
        return None
    if not np.array_equal(orbits[colmap], orbits[base] + small * np.arange(small)[:, None]):
        return None
    labels = orbits[base] - top
    if not np.all(np.bincount(labels, minlength=small) == len(base) // small):
        return None
    groups = np.argsort(labels, kind="stable").astype(np.int32).reshape(small, -1)
    return mat, groups, high, colmap, rowmap, syms, top


def prepare_high(run, order, syms):
    rows, cols = run.adj[0]
    stabs, stabcols = run.adj[1]
    data = prepare(rows, cols, stabs, order, syms, run.rng.bit_generator.random_raw(len(rows)))
    joint, edge, suffix, _ = mask_tables(data[0], cols, data[3], data[2])
    empty = np.empty((0, 0), np.int32)
    tools = (np.empty((4, 0), np.uint64), np.empty((4, 0), np.uint64), np.empty(64, np.int32))
    shells = (empty, empty, np.empty((0, 0), np.uint16))
    tables = (joint, edge, suffix, np.empty((0, 0), np.int16), data[6], shells[2], empty, tools, shells)
    echelon, marked, _, _, rev = run.fac[1]
    return data, cols, stabs, stabcols, (echelon, marked, rev), tables


@njit(cache=True, no_cfunc_wrapper=True)
def shallow(rows, cols, roots, orbits, top, level, buf):
    blocked = np.zeros(len(cols), np.uint8)
    marks = np.zeros(len(cols), np.int32)
    parity = np.zeros(len(rows), np.uint8)
    active = np.empty((level + 1, len(rows)), np.int32)
    counts = np.zeros(level + 1, np.int32)
    pack = np.empty((level + 1, level + 1), np.int32)
    closing = np.zeros(level + 1, np.int32)
    choices = np.empty((level + 1, len(cols)), np.int32)
    sizes = np.zeros(level + 1, np.int32)
    cursor = np.zeros(level + 1, np.int32)
    offset = 0
    nodes = 0
    for root in range(top):
        choices[0, 0] = roots[root]
        sizes[0] = 1
        cursor[0] = 0
        depth = 0
        while depth >= 0:
            if offset + 128 >= len(buf):
                return -1
            if cursor[depth] == sizes[depth]:
                if closing[depth]:
                    buf[offset] = 32
                    buf[offset + 1] = closing[depth]
                    offset += 2
                    for idx in range(closing[depth]):
                        offset = write(buf, offset, pack[depth, idx])
                for pos in range(sizes[depth]):
                    blocked[choices[depth, pos]] = 0
                depth -= 1
                continue
            nodes += 1
            if nodes > 4096:
                return -1
            col = choices[depth, cursor[depth]]
            if closing[depth]:
                buf[offset] = 18
                offset = write(buf, offset + 1, col)
            cursor[depth] += 1
            blocked[col] = 1
            for idx in range(1, cols[col, 0] + 1):
                parity[cols[col, idx]] = 1
            count = 0
            for pos in range(counts[depth]):
                row = active[depth, pos]
                if parity[row]:
                    parity[row] = 0
                else:
                    active[depth + 1, count] = row
                    count += 1
            for idx in range(1, cols[col, 0] + 1):
                row = cols[col, idx]
                if parity[row]:
                    active[depth + 1, count] = row
                    count += 1
                    parity[row] = 0
            if not count:
                return -1
            depth += 1
            counts[depth] = count
            cursor[depth] = 0
            sizes[depth] = 0
            closing[depth] = 0
            if depth == level:
                continue
            used = 0
            best = rows.shape[1]
            pivot = -1
            for pos in range(count):
                row = active[depth, pos]
                overlap = False
                free = 0
                for idx in range(1, rows[row, 0] + 1):
                    candidate = rows[row, idx]
                    if orbits[candidate] >= root and not blocked[candidate]:
                        overlap |= marks[candidate] == nodes
                        free += 1
                if free < best:
                    best, pivot = free, row
                if count > level - depth and (not overlap or count - pos + used == level - depth + 1):
                    pack[depth, used] = row
                    used += 1
                    for idx in range(1, rows[row, 0] + 1):
                        candidate = rows[row, idx]
                        if orbits[candidate] >= root and not blocked[candidate]:
                            if marks[candidate] == nodes:
                                choices[depth, sizes[depth]] = candidate
                                sizes[depth] += 1
                                marks[candidate] = -nodes
                            elif marks[candidate] != -nodes:
                                marks[candidate] = nodes
                    if used > level - depth:
                        break
            if used > level - depth:
                closing[depth] = used
            else:
                buf[offset] = 17
                offset = write(buf, offset + 1, pivot)
                buf[offset] = best
                offset += 1
                for idx in range(1, rows[pivot, 0] + 1):
                    candidate = rows[pivot, idx]
                    if orbits[candidate] >= root and not blocked[candidate]:
                        choices[depth, sizes[depth]] = candidate
                        sizes[depth] += 1
                        offset = write(buf, offset, candidate)
    return offset


@njit(cache=True, no_cfunc_wrapper=True)
def duplicates(mat, groups):
    repeated = np.zeros(len(groups), np.int32)
    for idx in range(len(groups)):
        counts = np.zeros(mat.shape[1], np.int32)
        for row in range(len(mat)):
            if mat[row, groups[idx, 0]]:
                for col in range(mat.shape[1]):
                    if mat[row, col]:
                        repeated[idx] += counts[col]
                        counts[col] += 1
    return repeated


def arrange(mat, groups):
    repeated = duplicates(mat, groups)
    return groups[np.argsort(repeated, kind="stable")]


def prove(run, certificate, targets=(10, 12, 14)):
    layout = aligned(run)
    if layout is None:
        return 0
    mat, groups, high, colmap, rowmap, syms, top = layout
    groups = arrange(mat, groups)
    indices = groups.ravel()
    colmap = np.ascontiguousarray(colmap[:, indices])
    order = np.r_[high, colmap.ravel()].astype(np.int32)
    groups = np.arange(mat.shape[1], dtype=np.int32).reshape(groups.shape)
    low = pattern_template.setup(np.ascontiguousarray(mat[:, indices]))
    problem = None
    roots, orbits = orbit_order(order, syms)
    header = certificate(order, len(run.adj[0][0]), syms, [])
    split = bytes([19, len(syms), *range(len(syms))])
    front = np.empty(1 << 20, np.uint8)
    copy = np.empty(16 << 20, np.uint8)
    tokens = np.empty(6 << 20, np.uint16)
    table = recode(rowmap, colmap)
    stats = np.zeros((len(groups), 4), np.int64)
    # empirical weights and limits of the branch choice in pattern_template
    cfg = np.array([1.8, 1.0, 0.6, 0.55, 2.0, 5.0, 2.0, 1.0])
    bound = 0
    for level in targets:
        if run.upper <= level or run.ctx.time_left() <= 0:
            break
        used = -1
        if problem is None and level <= 12:
            used = shallow(*run.adj[0], roots, orbits, top, level, front)
        if used < 0:
            if problem is None:
                problem = prepare_high(run, order, syms)
            used = pattern_opening.subtree(problem, 0, top, level, front)
        if used < 0:
            break
        cfg[4] = level if level > 12 else 2
        count = pattern_template.generate(low, groups, level, cfg, tokens, stats)
        if count <= 0:
            break
        prefix = header + bytes([1, level]) + split + front[:used].tobytes()
        header = b""
        offset = len(prefix)
        copy[:offset] = np.frombuffer(prefix, np.uint8)
        if level <= 12 and offset + 2 * count * len(table) < len(copy):
            wide = np.empty(count * 2, np.uint16)
            width = expand_ids(tokens[:count], wide)
            offset += scatter(wide[:width], expand_table(table), copy[offset:])
            copy[offset] = 2
            run.ctx.proof("X", copy[: offset + 1].tobytes())
            bound = level + 2
            continue
        for part, lookup in enumerate(table):
            offset += repeat(tokens[:count], lookup, copy[offset:])
            if part + 1 == len(table):
                copy[offset] = 2
                offset += 1
            elif offset + 2 * count + 1 <= len(copy) and offset < 4 << 20:
                continue
            run.ctx.proof("X", copy[:offset].tobytes())
            offset = 0
        bound = level + 2
    return bound


def warmup():
    mat = np.ones((4, 4), np.uint8)
    low = pattern_template.setup(mat)
    groups = np.arange(4, dtype=np.int32).reshape(1, 4)
    duplicates(mat, groups)
    shallow(groups, groups, groups[0], groups[0], 0, 2, np.empty(256, np.uint8))
    verify(np.zeros((4, 1), np.int32), np.zeros((4, 1), np.int32), groups, groups, 1)
    tokens = np.empty(1024, np.uint16)
    pattern_template.generate(low, groups, 2, np.ones(8), tokens, np.zeros((1, 4), np.int64))
    lookup = recode(groups, groups)
    repeat(np.array([16, 128], np.uint16), lookup[0], np.empty(8, np.uint8))
    width = expand_ids(np.array([16, 128], np.uint16), tokens)
    scatter(tokens[:width], expand_table(lookup), np.empty(8, np.uint8))
