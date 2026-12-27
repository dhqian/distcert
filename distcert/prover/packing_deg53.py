"""Levels of packing.run for codes whose qubits have column weight 5 or 3 and whose weight-3 qubits form 2 to 16
isomorphic components of the check matrix. The subtrees of the weight-5 orbits are proved by packing.level; the
subtrees that follow, in which every weight-5 qubit is excluded, are proved once on the first component by the
packing search (with shells from rings) and translated to the other components with heavy_columns.remap.translate."""

import igraph as ig
import numpy as np

from .front.sparse.conversion import sparse_matrix
from . import packing
from . import rings
from .heavy_columns.remap import translate


def aligned(checks, low, labels, sizes):
    count = len(checks)
    row, bit = checks[:, low].nonzero()
    graph = ig.Graph(count + len(low), list(zip(row, bit + count)))
    components = [np.sort(group) for group in graph.components() if len(group) > 1]
    if not 2 <= len(components) <= 16:
        return None
    parts = []
    for nodes in components:
        part = graph.induced_subgraph(nodes.tolist())
        colors = (nodes >= count).astype(int).tolist()
        if not parts:
            reference, original = part, colors
        else:
            ok, mapping, _ = reference.isomorphic_bliss(part, color1=original, color2=colors, return_mapping_12=True)
            if not ok:
                return None
            nodes = nodes[mapping]
        rows = nodes[nodes < count]
        bits = low[nodes[nodes >= count] - count]
        restricted = checks[np.ix_(rows, bits)]
        if not parts:
            matrix = np.ascontiguousarray(restricted)
            if not np.all(matrix.sum(1) == 5) or not np.all(matrix.sum(0) == 3):
                return None
            first = labels[bits]
            groups = [np.flatnonzero(first == label).tolist() for label in np.unique(first)]
        elif not np.array_equal(matrix, restricted):
            return None
        for group in groups:
            owner = labels[bits[group]]
            if sizes[owner[0]] != len(group) or not np.all(owner == owner[0]):
                return None
        parts.append((rows, bits))
    if sum(len(bits) for rows, bits in parts) != len(low):
        return None
    return parts, matrix, groups


def local_tree(matrix, groups):
    size = matrix.shape[1]
    identity = np.arange(size)
    check = sparse_matrix(matrix, identity)
    stab = sparse_matrix(np.zeros((1, size), np.uint8), identity)
    order, fixed = packing.prepare(check, stab, groups)
    qubits = fixed[0][:, 1:6].ravel().astype(np.int64)
    shells = rings.build(check[0], qubits, check[2], check[3], 1, np.empty((0, size), np.int64))
    if shells[-1] != 1:
        return None
    return fixed[:-1] + (shells,), packing.flatten(groups, order)


def prepare(check, stab, groups, syms, fixed):
    degrees = fixed[1][:, 0]
    size = len(degrees)
    labels = np.empty(size, np.int32)
    for idx, group in enumerate(groups):
        labels[group] = idx
    orbits = groups.copy()
    initial = packing.peeled(orbits, 2048, *fixed[:2])
    high = [group for group in orbits if degrees[group[0]] == 5]
    prefix = np.concatenate(high)
    if not np.array_equal(prefix, initial[: len(prefix)]) or not np.all(degrees[prefix] == 5):
        return None
    low = np.flatnonzero(degrees == 3)
    if len(prefix) + len(low) != size:
        return None
    checks = np.zeros((len(check[4]), size), np.uint8)
    checks[np.repeat(np.arange(len(checks)), check[4]), check[1]] = 1
    alignment = aligned(checks, low, labels, list(map(len, groups)))
    if alignment is None:
        return None
    parts, matrix, local_groups = alignment
    result = local_tree(matrix, local_groups)
    if result is None:
        return None
    local, layout = result
    order = np.concatenate([prefix, *(bits[layout[1]] for rows, bits in parts)]).astype(np.int64)
    fixed = (*packing.sparse(*check[2:5], order), *packing.sparse(*stab[2:5], order), *fixed[4:])
    fixed = packing.extend(check, fixed, syms)
    if fixed[-1][-1] <= 0:
        return None
    extra = [fixed[9][:, 1:], fixed[-1][0]]
    reference = len(checks) + sum(map(len, extra))
    mappings = []
    for rows, bits in parts:
        pairs = rows[local[9][:, 1:]]
        mapped = fixed[8][pairs[:, 0], pairs[:, 1]]
        if np.any(mapped < 0):
            return None
        shells = rows[local[-1][0]]
        extra.append(shells)
        tags = np.concatenate((rows, mapped, np.arange(reference, reference + len(shells))))
        mappings.append((tags.astype(np.int32), bits.astype(np.int32)))
        reference += len(shells)
    if reference - len(checks) > 64 * len(checks) or sum(batch.size for batch in extra) > 128 * len(checks):
        return None
    lengths = np.concatenate([np.full(len(batch), batch.shape[1], np.int64) for batch in extra])
    ptr = np.r_[0, np.cumsum(lengths)]
    indices = np.concatenate([batch.ravel() for batch in extra]).astype(np.int32)
    perms = np.asarray(syms, np.int64).reshape(len(syms), size)
    body = packing.body(size, len(checks), order, ptr, indices, perms).tobytes() + bytes(6)
    header = b"FDLB\x05" + len(body).to_bytes(4, "little") + body
    return header, fixed, packing.flatten(high, order), local, layout, mappings


def collect(ctx, target, local, layout, buf, params):
    memory = packing.workspace(local) + (packing.weights(*local[:3], params),)
    chunks = []
    volume = 0
    while True:
        status, size = packing.advance(layout, target, local, memory, buf, 0, params)
        volume += size
        if status == 2 or memory[7][4] >= 2_000_000 or volume > 32 * 1024 * 1024 or ctx.time_left() <= 0:
            return None
        if size:
            chunks.append(buf[:size].copy())
        if status == 0:
            return chunks


def run(ctx, plan, basis, target, buf, root, params):
    header, fixed, high, local, layout, mappings = plan
    ctx.proof(header)
    output = np.empty(5 * len(buf), np.uint8)
    residual = params.copy()
    residual[9] = 4
    active = residual.copy()
    active[3], active[8] = 1, 10
    while target < min(ctx.upper_bound, 125) and ctx.time_left() > 0.01:
        ctx.proof(packing.encoded([1, target]) + root)
        ok, _, _ = packing.level(ctx, target, fixed, high, basis, buf, active, finish=False)
        if not ok:
            return None
        chunks = collect(ctx, target, local, layout, buf, residual)
        if chunks is None:
            ctx.proof(b"\x03")
            return target
        for rows, bits in mappings:
            for source in chunks:
                size = translate(source, 0, len(source), output, rows, bits)
                if size < 0:
                    ctx.proof(b"\x03")
                    return target
                ctx.proof(output[:size].tobytes())
        ctx.proof(b"\x02")
        target += 2
    return None
