"""Exact distance by one trellis dynamic program, for self-dual CSS codes of odd length with one logical qubit.

The qubits are ordered so that the components formed by the checks, merged in order of increasing weight, stay
contiguous. prove submits the all-ones logical, greedily shortened by the checks, as the upper-bound witness, and if
the trellis is small enough it writes a certificate whose root is closed by CLOSE_DP.
"""

import numpy as np
from numba import njit
from .kit import dp_root, layout
from .kit.encoding import encode_values
from .kit.fiber_algebra import row_words


@njit(cache=True, no_cfunc_wrapper=True)
def hierarchy(ptr, bits, rows, size):
    parent = np.arange(size)
    tail = np.arange(size)
    after = np.full(size, -1, np.int64)
    for row in rows:
        root = -1
        for pos in range(ptr[row], ptr[row + 1]):
            site = bits[pos]
            while parent[site] != site:
                parent[site] = parent[parent[site]]
                site = parent[site]
            if root < 0:
                root = site
            elif root != site:
                parent[site] = root
                after[tail[root]] = site
                tail[root] = tail[site]
    order = np.empty(size, np.int64)
    used = 0
    for site in range(size):
        if parent[site] == site:
            point = site
            while point >= 0:
                order[used] = point
                used += 1
                point = after[point]
    return order


def certificate(size, count, order, checks, query, target):
    values = [size, count, 0, 0, 0, 1]
    values.extend(order.tolist())
    values.append(len(checks))
    for row in checks:
        values.append(len(row))
        values.extend(row.tolist())
    values.extend((1, len(query)))
    values.extend(query.tolist())
    values.extend((0, 0, 0, 0, 0))
    payload = encode_values(np.asarray(values, np.int64)).tobytes()
    return b"FDLB\5" + len(payload).to_bytes(4, "little") + payload + dp_root.level(target)


def prove(mat, check, ctx):
    count, size = mat.shape
    rows = np.argsort(check[4], kind="stable")
    order = hierarchy(*check[:2], rows, size)
    packed = row_words(check[0], order.argsort()[check[1]], size)
    masks = [int.from_bytes(row.tobytes(), "little") for row in packed]
    logical = (1 << size) - 1
    for index in rows[::-1]:
        candidate = logical ^ masks[index]
        if candidate.bit_count() < logical.bit_count():
            logical = candidate
    support = layout.supports([logical], order)[0]
    ctx.submit(support.tolist())
    basis = layout.minimal_span(masks)
    if not basis or 2 * len(basis) + 1 != size:
        return False
    width, work = layout.quality(basis + [logical], size)
    if width > 22 or work > 16_000_000 or sum(row.bit_count() for row in basis) > 1 << 22:
        return False
    checks = layout.supports(basis, order)
    distance = dp_root.exact_distance(mat, order, [support], checks)
    target = min(distance - 1, len(support) - 1, 250)
    if target < 0:
        return False
    ctx.proof(certificate(size, count, order, checks, support, target))
    return distance == len(support) and target == distance - 1


def warmup():
    single = np.zeros(1, np.int64)
    hierarchy(np.zeros(2, np.int64), single, single, 1)
    encode_values(single)
