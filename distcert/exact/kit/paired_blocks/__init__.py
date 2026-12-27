"""Lower-bound proofs for codes whose checks split into small blocks with every qubit in exactly two blocks
("paired blocks").

`take_over` checks that both sectors have this structure, writes a layout-5 header for each sector and proves
levels of increasing W for both sectors, choosing the next W from the time the last level took, until the lower
bound meets the upper bound, W would exceed 96 or time runs out. A nontrivial logical found by a level is submitted
as an upper bound.
"""

import numpy as np
from . import basis, blocks, search


def warm_stream(ctx):
    side = 14
    check = np.zeros((side * 6, side * side), np.uint8)
    for left in range(side):
        for right in range(side):
            for bit in range(3):
                check[3 * left + bit, side * left + right] = ((right // 2 + 1) >> bit) & 1
                check[3 * (side + right) + bit, side * left + right] = ((left // 2 + 1) >> bit) & 1
    partition = blocks.components(check)
    data = blocks.prepare(check, check, partition, np.arange(side * side), True)
    order, cuts, extras, topo, stabs, simple = data
    blocks.compact(topo[1], topo[6], topo[8].copy(), topo[9], topo[10])
    workspace = search.arrays(order, topo, stabs)
    ctx.proof(basis.header(check, order, [], extras))
    search.level(
        ctx,
        2,
        data,
        basis.symroot([]),
        basis.echelon(check),
        search.configuration(simple),
        workspace,
        np.empty(262144, np.uint8),
    )


class Stream:
    def __init__(self, ctx, sector):
        self.ctx = ctx
        self.sector = sector

    def submit(self, support):
        return self.ctx.submit_if_better(self.sector, support)

    def proof(self, data):
        self.ctx.proof(self.sector, data)

    def time_left(self):
        return self.ctx.time_left()


def warmup(ctx):
    warm_stream(Stream(ctx, "X"))


class Side(Stream):
    def __init__(self, proof, data, parts):
        super().__init__(proof.run.ctx, proof.name)
        self.source = proof
        self.data = data
        order, cuts, extras, topo, stabs, simple = data
        check = proof.run.source[proof.side]
        self.pivots = basis.echelon(proof.run.source[1 - proof.side])
        self.root = basis.symroot(proof.syms)
        self.header = basis.header(check, order, proof.syms, extras)
        self.workspace = search.arrays(order, topo, stabs)
        self.params = search.configuration(simple)
        self.light = not len(proof.syms) or len(cuts[0]) - 1 <= 1.5 * len(parts)
        if self.light:
            # empirical settings of the search for this case: cost weights and limits
            self.params[3:12] = (45, -12, 5, 65, 10, 3, 0, 0, 20)
        self.params[0] = 4 if self.light else 3
        self.params[18] = 6

    def begin(self):
        if self.source.state is not None:
            self.proof(b"\x03")
            self.source.state = None
        self.proof(self.header)

    def prove(self, limit):
        if self.source.bound > limit:
            return True
        if search.level(
            self, limit, self.data, self.root, self.pivots, self.params, self.workspace, self.source.run.buf
        ):
            self.source.bound = limit + 1
            return True
        self.workspace = search.arrays(self.data[0], self.data[3], self.data[4])
        return False


def take_over(run):
    if run.dual is not None or any(run.even) or len(run.proofs) != 2:
        return False
    if run.size - sum(fac[2] for fac in run.fac) <= 2:
        return False
    ctx = run.ctx
    sides = []
    for proof in run.proofs:
        check, stab = run.source[proof.side], run.source[1 - proof.side]
        parts = blocks.components(check)
        if not parts:
            return False
        labels = proof.problem[0][3].astype(np.int64)
        data = blocks.prepare(check, stab, parts, labels, True)
        if data is None or data[-1]:
            return False
        sides.append(Side(proof, data, parts))
    for side in sides:
        side.begin()
    run.paired_blocks = True
    lower = min(proof.bound for proof in run.proofs)
    target = max(lower, 15 if not len(run.gens) else 17)
    while ctx.time_left() > 0.005:
        upper = min(run.upper, ctx.best_weight or run.upper)
        if lower >= upper or lower > 96:
            break
        limit = min(target, upper - 1, 96)
        started = ctx.elapsed()
        if not all(side.prove(limit) for side in sides):
            if ctx.time_left() <= 0.005 or not ctx.best_weight or ctx.best_weight > limit:
                break
            target = lower
            continue
        elapsed = ctx.elapsed()
        lower = limit + 1
        nodes = sum(int(side.workspace[-1][0]) for side in sides)
        ctx.log("paired blocks", limit, nodes, round(elapsed, 4))
        target = lower
        cost = max(elapsed - started, nodes * 3.8e-6)
        growth = 2.12 if not len(run.gens) else 2.42
        for stop in (1.0, 3.0, 10.0, 30.0, 100.0):
            margin = 1.08 if stop < 100.0 else 0.96
            if stop * margin > elapsed + cost * growth:
                if elapsed + cost * growth**2 < stop * margin:
                    target += 1
                break
    return True
