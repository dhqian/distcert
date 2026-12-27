"""Lower-bound proofs for two-dimensional triangular colour codes, called by driver.

These codes have odd length, identical X and Z checks, even-weight stabilizers and one logical qubit, so every
nontrivial logical has odd weight and a proved odd level W gives d ≥ W + 2. The qubits of one side of the triangle
form an odd-weight logical; the header declares it as the class row and as the first class term, followed by further
odd-weight vectors of ker H built from paths of qubit pairs. Each level is SPLIT_CLASS, then SPLIT_CHECK_ORD on the
side term, then the subtrees written by triangle_tree.traverse.
"""

import numpy as np
from numba import njit
from .quotient import pair_edges
from . import classproof, triangle_tree, class_packing
from .encoding import number, vector, numbers, encode_values


@njit(cache=True, no_cfunc_wrapper=True)
def face_distances(root, ptr, edges):
    """Breadth-first distances from the boundary node `root` to every check in the graph of quotient.pair_edges.

    An edge joins two checks (or a check and the boundary node) through a pair of qubits whose columns add up to the
    unit vectors of its endpoints. Returns (distances, visiting order, number of nodes reached).
    """
    dist = np.full(root + 1, root + 1, np.int32)
    dist[root] = 0
    queue = np.empty(root + 1, np.int32)
    queue[0] = root
    stop = 1
    for pos in range(root + 1):
        if pos >= stop:
            return dist, queue, pos
        row = queue[pos]
        for slot in range(ptr[row], ptr[row + 1]):
            other = edges[slot, 0]
            if dist[other] > dist[row] + 1:
                dist[other] = dist[row] + 1
                queue[stop] = other
                stop += 1
    return dist, queue, stop


@njit(cache=True, no_cfunc_wrapper=True)
def generate_rays(rows, cols, count, rate):
    """`count` odd-weight vectors of ker H, each a central qubit plus a cheapest path of qubit pairs from each of its
    checks to the boundary node.

    The centres are the qubits whose checks have the smallest total distance to the boundary. After each vector, the
    cost of its qubits is multiplied by `rate`, so that later vectors use other qubits. Returns an empty array if
    some check cannot reach the boundary.
    """
    ptr, edges = pair_edges(rows, cols)
    root = len(rows)
    size = len(cols)
    output = np.zeros((count, size), np.uint8)
    dist, queue, stop = face_distances(root, ptr, edges)
    if stop != root + 1:
        return output[:0]
    degree = np.zeros(root, np.int32)
    back = np.empty((root, 8, 3), np.int32)
    for site in range(root + 1):
        for slot in range(ptr[site], ptr[site + 1]):
            dest = edges[slot, 0]
            if dest < root and dist[dest] == dist[site] + 1 and degree[dest] < 8:
                edge = degree[dest]
                back[dest, edge, 0] = site
                back[dest, edge, 1] = edges[slot, 1]
                back[dest, edge, 2] = edges[slot, 2]
                degree[dest] += 1
    if degree.min() == 0:
        return output[:0]
    length = np.ones(size, np.int32)
    for point in range(size):
        for row in cols[point]:
            if row >= 0:
                length[point] += dist[row] * 2
    centers = np.flatnonzero(length == length.min())
    cost = np.ones(size)
    value = np.zeros(root + 1)
    choose = np.zeros(root, np.int32)
    for index in range(count):
        for pos in range(1, stop):
            row = queue[pos]
            best = 1.0e100
            for slot in range(degree[row]):
                price = value[back[row, slot, 0]] + cost[back[row, slot, 1]] + cost[back[row, slot, 2]]
                if price < best:
                    best = price
                    choose[row] = slot
            value[row] = best
        best = 1.0e100
        center = -1
        for point in centers:
            price = cost[point]
            for row in cols[point]:
                if row >= 0:
                    price += value[row]
            if price < best:
                best, center = price, point
        if center < 0:
            return output[:0]
        mask = output[index]
        mask[center] = 1
        for row in cols[center]:
            while 0 <= row < root:
                slot = choose[row]
                mask[back[row, slot, 1]] ^= 1
                mask[back[row, slot, 2]] ^= 1
                row = back[row, slot, 0]
        for point in range(size):
            if mask[point]:
                cost[point] *= rate
    return output


@njit(cache=True, no_cfunc_wrapper=True)
def valid_paths(rows, pool):
    """Whether every vector of pool has odd weight and zero syndrome on the check rows."""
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
    """`count` path vectors from quotient.generate and their images under an order-3 rotation of the code, or None
    if there is no such rotation or a vector is not an odd-weight vector of ker H."""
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
    """Layout-5 header with ORDER = priority, one class row (the side `order`) and the class terms side and bank.

    Returns None if the terms would list more than 2^22 qubits.
    """
    sites = int(bank.sum())
    if sites + len(order) > 1 << 22:
        return None
    prefix = numbers(mat.shape[::-1]) + b"\1" + encode_values(priority).tobytes()
    prefix += bytes(4) + b"\1" + vector(order) + number(len(bank) + 1) + b"\1" + vector(order)
    buffer = np.empty(5 * sites + 10 * len(bank) + 16, np.uint8)
    end = classproof.encode_paths(bank, buffer, 0)
    return classproof.header(prefix + buffer[:end].tobytes())


def try_strip(mat, check, stab, ctx):
    """Prove d = |side| with the single level W = |side| - 2, for a patch with n = 2m + 1.

    The side is submitted as the upper bound. The priority order is tilted across the patch, the side is the only
    class term, and no CLOSE_LP closures are used. Returns False if the code is not such a patch or the search gives
    up.
    """
    layout = triangle_tree.layout(check, stab)
    if layout is None:
        return False
    order, _, data, geometry = layout
    rows, cols, _, coords = data
    limit = len(order) - 2
    if limit > 63 or len(cols) != 2 * len(rows) + 1:
        return False
    _, _, reached = face_distances(len(rows), *pair_edges(rows, cols))
    if reached != len(rows) + 1:
        return False
    ctx.duality(list(range(len(cols))))
    ctx.submit(order.tolist())
    stats = np.zeros((65, 7), np.int64)
    buf = np.empty(4 << 20, np.uint8)
    along, height = geometry[1:3]
    degree = (cols >= 0).sum(1)
    border = along - height // 3 <= 2
    priority = np.lexsort((along, 2 * along - 5 * height, border, -degree))
    tilted = rows, cols, priority.argsort(), coords
    bank = np.empty((0, len(cols)), np.uint8)
    terms = bank, *class_packing.sparse(bank), 2, class_packing.prepare(bank)
    end = triangle_tree.traverse(
        tilted, geometry, triangle_tree.work(tilted), order, limit, stats, buf, terms, limit + 1
    )
    if end < 0:
        return False
    header = build_header(mat, priority, order, bank)
    if header is None:
        return False
    root = b"\x14\x11" + number(len(rows)) + vector(order)
    ctx.proof(header + b"\1" + number(limit) + root + buf[:end].tobytes() + b"\2")
    ctx.log("strip", limit, stats.sum(0).tolist(), ctx.elapsed())
    return True


def prove(mat, check, stab, ctx):
    """Prove the levels min(53, last) and last = min(63, upper - 2); True when the bound reaches the upper bound.

    Without a known upper bound, the side is submitted first. The first level uses the ray vectors of generate_rays
    as class terms with unit-weight packings; the second uses the rotated path vectors of `paths` with fractional
    packings over the checks and the class terms.
    """
    layout = triangle_tree.layout(check, stab)
    if layout is None:
        return False
    order, priority, data, geometry = layout
    upper = int(ctx.upper_bound)
    if upper > mat.shape[1]:
        # An odd boundary cannot belong to the span of even stabilizers.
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
    first = min(last, 53)
    buf = np.empty(4 << 20, np.uint8)
    stats = np.zeros((65, 7), np.int64)
    workspace = triangle_tree.work(data)
    root = b"\x14\x11" + number(len(mat)) + vector(order)
    for limit in (first, last):
        if ctx.time_left() <= 0:
            return False
        fast = 2 if limit == first else 0
        if fast:
            bank = generate_rays(*data[:2], 96, 1.5)
            if not len(bank) or not valid_paths(data[0], bank):
                return False
        else:
            bank = paths(check, data, 150)
            if bank is None:
                return False
        header = build_header(mat, priority, order, bank)
        if header is None:
            return False
        terms = bank, *class_packing.sparse(bank if fast else np.vstack((mat, bank))), fast, class_packing.prepare(bank)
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
    """Compile the numba kernels of this module, triangle_tree and class_packing on a one-face example."""
    rows = np.zeros((1, 1), np.int32)
    cols = np.zeros((1, 3), np.int32)
    order = np.arange(1)
    triangle_tree.row_map(rows, rows, cols)
    triangle_tree.lattice(rows, cols, np.ones(1, np.int64))
    data = rows, cols, order, np.zeros((5, 1), np.int64)
    geometry = np.zeros(1, np.int32), order, order, order, np.zeros(1, np.int32), 1
    pool = np.empty((0, 1), np.uint8)
    valid_paths(rows, pool)
    face_distances(len(rows), *pair_edges(rows, cols))
    encode_values(order)
    generate_rays(rows, cols, 1, 1.5)
    bank = pool, *class_packing.sparse(pool), 2, class_packing.prepare(pool)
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
