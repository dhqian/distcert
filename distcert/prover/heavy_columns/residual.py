"""Twin search without symmetries, for codes of at most 384 qubits. prepare() puts the heaviest qubits first, splits
the others into the connected components they form with the rows, and requires a pair of consecutive isomorphic
components; prove() searches the stages with the kernels of heavy_columns.load and copies the subtree of a stage to its
isomorphic successor."""

import igraph as ig
import numpy as np
from numba import njit

from . import layout
from .load import kernels, workspace
from .remap import translate


@njit(cache=True)
def rank_columns(columns, lengths, high):
    count = len(columns)
    order = np.empty(count, np.int32)
    used = np.zeros(count, np.uint8)
    for step in range(count):
        best = -1.0
        picked = -1
        for col in range(count):
            if used[col]:
                continue
            degree = columns[col, 0]
            price = 0.0
            for idx in range(1, degree + 1):
                price += 1.0 / lengths[columns[col, idx]]
            if degree == high:
                price = 1e4 + price
            if price > best:
                best = price
                picked = col
        order[step] = picked
        used[picked] = 1
        for idx in range(1, columns[picked, 0] + 1):
            lengths[columns[picked, idx]] -= 1
    return order


def stage(check, subset, roots, labels):
    size = len(subset)
    width = 4 if size <= 3 * 64 else 8
    local = np.ascontiguousarray(check[:, subset])
    tags = np.flatnonzero(local.any(axis=1)).astype(np.int32)
    local = local[tags]
    rows = layout.adjacency(local)
    columns = layout.adjacency(local.T.copy())
    masks, near = layout.masks(rows, size, width)
    padded = np.zeros((len(rows) + 1, width), np.uint64)
    padded[:-1] = masks
    neighbors = np.ascontiguousarray(near.reshape(2, size, width).transpose(1, 0, 2))
    starts = np.append(roots, size).astype(np.int32)
    return (subset, starts, tags, padded, columns, rows, labels[np.ix_(tags, tags)], neighbors)


def prepare(check):
    height, size = check.shape
    columns = layout.adjacency(check.T.copy())
    high = int(columns[:, 0].max())
    ranking = rank_columns(columns, check.sum(axis=1, dtype=np.int32), high)
    cut = int(np.count_nonzero(columns[:, 0] == high))
    low = ranking[cut:]
    rows, cols = np.nonzero(check[:, low])
    graph = ig.Graph(height + len(low), list(zip(rows.tolist(), (cols + height).tolist())))
    component = graph.connected_components().membership[height:]
    pieces = {}
    for idx, label in enumerate(component):
        pieces.setdefault(label, []).append(idx)
    if len(pieces) < 2 or len(pieces) > 32:
        return None
    blocks = [(low[idx], np.arange(len(idx), dtype=np.int32)) for idx in pieces.values()]
    order = np.concatenate([ranking[:cut], *(part for part, roots in blocks)])
    blocks.insert(0, (order, np.arange(cut, dtype=np.int32)))
    labels, pairs = layout.pair_labels(columns, height)
    stages = layout.Stages()
    layout.pair_components(check, order, blocks, labels, stages)
    if not stages.copies:
        return None
    labels[labels == 0] = -1
    stages.extend(stage(check, subset, roots, labels) for subset, roots in blocks)
    return layout.header(order, height, [], pairs), stages, height + len(pairs)


def engine(arrays):
    narrow = arrays[3].shape[1] == 4
    return kernels[3 if narrow else 6], (True, not narrow and bool(arrays[4][:, 0].max() >= 8))


def warmup():
    for width in kernels:
        check = np.zeros((5, width * 64), np.uint8)
        check[:, :4] = 1
        columns = layout.adjacency(check.T.copy())
        order = rank_columns(columns, check.sum(axis=1, dtype=np.int32), 5)
        labels, pairs = layout.pair_labels(columns, len(check))
        arrays = stage(check, order, np.arange(4), labels)
        run, opts = engine(arrays)
        run(*workspace(arrays, len(check) + len(pairs)), 2, np.empty(65536, np.uint8), opts)


def prove(ctx, check, stab, target, basis_of, contains):
    if check.shape[1] > 6 * 64 or ctx.upper_bound > 255:
        return False
    plan = prepare(check)
    if plan is None:
        return False
    header, stages, count = plan
    ctx.proof(header)
    output = np.empty(1 << 19, np.uint8)
    scratch = np.empty(5 * len(output), np.uint8)
    basis = None
    start = int(stages[0][4][:, 0].min()) + 3
    last = int(ctx.upper_bound) - 1
    for level in range(target, last + 1):
        if level < last and (level < start or level == start + 2):
            continue
        ctx.proof(bytes([1]) + layout.encode([level]) + b"\x13\x00")
        skip = -1
        for idx, arrays in enumerate(stages):
            if idx == skip:
                continue
            mirror = stages.copies.get(idx)
            chunks = []
            saved = 0
            run, opts = engine(arrays)
            data = workspace(arrays, count)
            while True:
                end, reason = run(*data, level, output, opts)
                if end:
                    ctx.proof(output[:end].tobytes())
                if ctx.time_left() <= 0:
                    return True
                if reason == 2:
                    mirror = None
                    chunks.clear()
                    stack, _, state, _, _ = data[1]
                    selected = stack[1 : state[0] + 1, 2]
                    support = arrays[0][selected[selected >= 0]].tolist()
                    if basis is None:
                        basis = basis_of(stab)
                    if not contains(basis, sum(1 << bit for bit in support)):
                        ctx.proof(b"\x03")
                        ctx.submit(support)
                        return True
                if mirror is not None and end:
                    length = translate(output, 0, end, scratch, *mirror)
                    if length < 0 or saved + length > 208 << 20:
                        mirror = None
                        chunks.clear()
                    else:
                        chunks.append(scratch[:length].tobytes())
                        saved += length
                if not reason:
                    break
            if mirror is not None:
                for start_idx in range(0, len(chunks), 4):
                    ctx.proof(b"".join(chunks[start_idx : start_idx + 4]))
                skip = idx + 1
        ctx.proof(b"\x02")
    return True
