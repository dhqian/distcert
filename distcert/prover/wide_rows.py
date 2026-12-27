"""Proof for codes with checks of more than 32 qubits, which the runner's sparse searches do not handle. For a code
with one logical qubit, try_dp() plans a trellis dynamic program (base.dp_root), computes the minimum weight of the
nontrivial logical operators with it, and writes a certificate with a single level closed by CLOSE_DP at the root."""

from .base import dp_root
from .base.lowwidth.algebra import as_ints, logical_basis, support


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
    # Respect the header limits before building a certificate. The checker verifies the logical span, the rows
    # and the cost of the dynamic program itself.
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
