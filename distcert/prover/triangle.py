"""Lower-bound prover for triangular colour codes, in which H and G have the same rows, faces have at most six qubits
and every qubit lies on one to three faces. The layout-5 header declares the qubits of one boundary as the class row
and as the first class term, followed by logical strings from rays or quotient as further class terms; each level starts
with SPLIT_CLASS and a SPLIT_CHECK_ORD on the boundary, and triangle_tree writes the rest of the tree."""

import numpy as np
from numba import njit
from . import classproof
from .header_encoding import number, vector, numbers
from . import triangle_tree
from . import triangle_strings
from . import reweight
from . import class_packing


@njit(cache=True)
def valid_paths(rows, pool):
    for mask in pool:
        if not mask.sum() % 2:
            return False
        for row in rows:
            parity = 0
            for site in row:
                if site < 0:
                    break
                parity ^= mask[site]
            if parity:
                return False
    return True


def paths(check, data, count):
    rows, cols = data[:2]
    ptr, edges = classproof.pair_edges(rows, cols)
    rotation = classproof.rotations(check)
    if rotation is None:
        return None
    images, cycles = rotation
    counts = np.zeros(len(cols), np.int32)
    samples = classproof.quotient.generate(rows, cols, ptr, edges, images, cycles, count, 0.32, counts)
    bank = np.ascontiguousarray(samples[:, images].reshape(-1, len(cols)))
    if not len(bank) or not valid_paths(rows, bank):
        return None
    return bank


def build_header(mat, priority, order, bank):
    sites = int(bank.sum())
    if sites + len(order) > 1 << 22:
        return None
    prefix = numbers(mat.shape[::-1]) + b"\1" + numbers(priority.tolist())
    prefix += bytes(4) + b"\1" + vector(order) + number(len(bank) + 1) + b"\1" + vector(order)
    buffer = np.empty(5 * sites + 10 * len(bank) + 16, np.uint8)
    end = classproof.encode_paths(bank, buffer, 0)
    return classproof.header(prefix + buffer[:end].tobytes())


def prove(mat, check, stab, ctx):
    layout = triangle_tree.layout(check, stab)
    if layout is None:
        return False
    order, priority, data, geometry = layout
    workspace = triangle_tree.work(data)
    upper = int(ctx.upper_bound)
    if upper > mat.shape[1]:
        # A boundary of odd weight that meets every row of H evenly is a nontrivial logical when the rows of G are
        # even, since an odd vector is not in the span of even rows; it gives an upper bound.
        side = sorted(set(map(int, order)))
        if (
            len(side) == len(order)
            and len(side) % 2 == 1
            and not np.any(stab[4] % 2)
            and not np.any(mat[:, side].sum(axis=1, dtype=np.int64) % 2)
        ):
            ctx.submit(side)
            upper = len(side)
    last = min(63, upper - 2)
    first = min(last, 55)
    buf = np.empty(4 << 20, np.uint8)
    stats = np.zeros((65, 7), np.int64)
    root = b"\x14\x11" + number(len(mat)) + vector(order)
    for limit in (first, last):
        if ctx.time_left() <= 0:
            return False
        fast = 2 if limit == first else 0
        if fast:
            bank = triangle_strings.generate(*data[:2], 144, 1.5)
            if not len(bank) or not valid_paths(data[0], bank):
                return False
        else:
            bank = paths(check, data, 150)
            if bank is None:
                return False
        header = build_header(mat, priority, order, bank)
        if header is None:
            return False
        terms = bank, *reweight.sparse(bank if fast else np.vstack((mat, bank))), fast, class_packing.prepare(bank)
        stats.fill(0)
        start = min(limit, 46 if fast else 45)
        end = triangle_tree.traverse(data, geometry, workspace, order, limit, stats, buf, terms, start)
        if end <= 0:
            return False
        ctx.proof(header + b"\1" + number(limit) + root + buf[:end].tobytes() + b"\2")
        ctx.log("triangle", limit, stats.sum(0).tolist(), ctx.elapsed())
        if limit == last:
            break
    return last + 2 >= upper


def warmup():
    rows = np.zeros((1, 1), np.int32)
    cols = np.zeros((1, 3), np.int32)
    order = np.arange(1)
    triangle_tree.row_map(rows, rows, cols)
    triangle_tree.lattice(rows, cols, np.ones(1, np.int64))
    data = rows, cols, order, np.zeros((5, 1), np.int64)
    geometry = np.zeros(1, np.int32), order, order, order, np.zeros(1, np.int32), 1
    pool = np.empty((0, 1), np.uint8)
    valid_paths(rows, pool)
    triangle_strings.generate(rows, cols, 1, 1.5)
    bank = pool, *reweight.sparse(pool), 2, class_packing.prepare(pool)
    triangle_tree.traverse(
        data,
        geometry,
        triangle_tree.work(data, 8),
        order,
        1,
        np.zeros((65, 7), np.int64),
        np.empty(8192, np.uint8),
        bank,
        1,
    )
