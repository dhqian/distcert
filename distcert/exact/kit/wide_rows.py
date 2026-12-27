"""Exact distance of a code with one logical qubit by the root trellis dynamic program of dp_root.

driver calls try_dp for codes with checks of more than 32 qubits when nested.prove does not succeed. try_dp
plans a DP layout, computes the distance and submits a CLOSE_DP certificate of level W = min(distance, upper
bound) - 1 (at most 250), which proves d ≥ W + 1.
"""

import numpy as np
from . import dp_root


def as_ints(a):
    return [int.from_bytes(row.tobytes(), "little") for row in np.packbits(a, axis=1, bitorder="little")]


def support(v):
    out = []
    while v:
        b = v & -v
        out.append(b.bit_length() - 1)
        v ^= b
    return out


def reduce(v, basis):
    while v:
        p = (v & -v).bit_length() - 1
        if p not in basis:
            break
        v ^= basis[p]
    return v


def echelon(rows):
    basis = {}
    for v in rows:
        v = reduce(v, basis)
        if v:
            basis[(v & -v).bit_length() - 1] = v
    return basis


def nullspace(rows, n):
    basis = echelon(rows)
    free = [j for j in range(n) if j not in basis]
    keys = sorted(basis, reverse=True)
    out = []
    for j in free:
        v = 1 << j
        for p in keys:
            if (basis[p] & v).bit_count() & 1:
                v |= 1 << p
        out.append(v)
    return out


def logical_basis(hrows, grows, n):
    basis = echelon(hrows)
    logicals = []
    for v in nullspace(grows, n):
        r = reduce(v, basis)
        if r:
            basis[(r & -r).bit_length() - 1] = r
            logicals.append(v)
    return logicals


def warm():
    dp_root.warm()


def try_dp(h, g, ctx):
    n = h.shape[1]
    if n - len(h) - len(g) > 1 or ctx.time_left() < 0.1:
        return
    logicals = logical_basis(as_ints(h), as_ints(g), n)
    if len(logicals) != 1 or ctx.time_left() < 0.05:
        return
    plan = dp_root.plan(h, g, logicals=[support(logicals[0])], budget_s=min(ctx.time_left(), 2.0))
    if plan is None:
        return
    order, rows, queries, work = plan
    # Enforce header limits before building a certificate. The checker independently
    # validates the logical span, the rows and the query cost.
    if (
        not rows
        or len(rows) > 4 * len(h)
        or sum(map(len, rows)) > 1 << 22
        or sum(map(len, queries)) > 1 << 22
        or ctx.time_left() <= 0
        or work > min(1 << 34, 1e8 * ctx.time_left())
    ):
        return
    value = dp_root.exact_distance(h, order, queries, rows)
    target = min(value - 1, int(ctx.upper_bound) - 1, 250, n)
    if target >= 0:
        ctx.proof(dp_root.certificate(n, len(h), order, queries, target, rows))
