"""Level loop of the small_blocks search. prove() builds the blocks and tables, writes the header and proves levels with
small_blocks.search, choosing the step to the next level from the node count and time of the last one; warmup() compiles
the kernels on a small synthetic code."""

import numpy as np
from . import basis, blocks, search


def jump(limit, nodes, duration, elapsed, prior, simple, symmetric):
    if simple:
        if symmetric and limit == 16 and elapsed < 0.125 and nodes <= 19000:
            if elapsed + max(nodes * 49.0e-6, duration * 15.3) < 0.998:
                return 2
        return 1
    if not prior:
        if not symmetric:
            return 1
        if nodes < 1800 and elapsed + nodes * 39e-6 < 0.097:
            return 4
        if nodes < 2700 and elapsed + nodes * 26e-6 < 0.098:
            return 3
        if elapsed + nodes * 17e-6 < 0.098:
            return 2
        return 1
    prev, visits = prior
    growth = max(1.85, (nodes / max(1, visits)) ** (1 / (limit - prev)))
    cost = max(duration, nodes * 4.0e-6)
    if elapsed < 0.24:
        if prev == 12 and limit >= 13:
            if visits < 1800:
                return max(1, 19 - limit)
            if visits < 2800:
                return max(1, 17 - limit)
            return max(1, 16 - limit)
        if growth < 2.04 and nodes < 8150 and cost * 2.15**4 < 0.96 - elapsed:
            return 4
        if cost * max(growth, 2.32) ** 3 < 0.98 - elapsed:
            return 3
        return 2 if cost * growth**2 < 0.95 - elapsed else 1
    if symmetric and elapsed < 0.75 and growth > 2.18 and duration <= nodes * 4.10e-6:
        forecast = max(duration, nodes * 3.40e-6) * max(2.43, growth + 0.16) ** 2 * 1.06
        following = forecast * max(2.70, growth + 0.33)
        if elapsed + forecast < 2.99 and elapsed + forecast + following < 9.92:
            return 2
    if elapsed < 1.15 and cost * growth < 2.97 - elapsed:
        return 1
    if elapsed < 3.1 and cost * growth**2 < (10 - elapsed) * 1.32:
        return 2
    if elapsed < 10 and growth < 2.19 and cost * growth**2 < (30 - elapsed) * 1.24:
        return 2
    if symmetric and 15 < elapsed < 30 and growth < 2.5:
        forecast = max(duration, nodes * 4.15e-6) * (growth + 0.09) ** 2 * 1.05
        if forecast < (100 - elapsed) * 1.02:
            return 2
    return 1


def early_triple(limit, nodes, duration, elapsed, prior):
    if not prior or prior[0] != 12 or limit < 14 or elapsed > 0.14:
        return False
    growth = (nodes / max(1, prior[1])) ** (1 / (limit - 12))
    estimate = max(duration * 1.06, nodes * 3.28e-6) * max(11.9, (growth + 0.12) ** 3)
    return elapsed + estimate < 0.987 and elapsed + 3.48 * estimate < 3.19


def prove(check, stab, generators, groups, last, ctx, state=None):
    partition = blocks.components(check)
    if not partition:
        return False
    labels = np.empty(check.shape[1], np.int64)
    for index, group in enumerate(groups):
        labels[group] = index
    data = blocks.prepare(check, stab, partition, labels, True)
    if data is None:
        return False
    order, cuts, extras, topo, stabs, simple = data
    if state is None:
        step, offset = basis.parity(check, stab)
        pivots = basis.echelon(stab)
    else:
        echelon, step = state
        offset = ctx.upper_bound % step
        pivots = {
            int(index) + 1: int.from_bytes(echelon[index], "little") for index in np.flatnonzero(echelon.any(axis=1))
        }
    goal = min(ctx.upper_bound - step, 96)
    params = search.configuration(simple)
    light = not generators or len(groups) <= 1.5 * len(partition)
    if not simple and light:
        # empirical settings of the search for this case: cost weights and limits
        params[3:12] = (45, -12, 5, 65, 10, 3, 0, 0, 20)
    workspace = search.arrays(order, topo, stabs)
    buf = np.empty(262144, np.uint8)
    root = basis.symroot(generators)
    ctx.proof(basis.header(check, order, generators, extras))
    start = max(last + 1, (14 if simple else 12) if generators else 16)
    if simple and step == 2 and generators and ctx.elapsed() < 0.048:
        start = max(16, start)
    sprint = not generators and not simple and step == 1 and last >= 12 and start == 16 and ctx.elapsed() < 0.121
    if sprint:
        start += 1
    limit = min(goal, start + (offset - start) % step)
    prior = None
    catch_up = 0
    while limit <= goal and ctx.time_left() > 0.005:
        if simple:
            params[0] = 6 if limit <= 20 else 8
        elif sprint:
            params[0] = 3
            params[18] = 6
        elif catch_up:
            params[0] = 3
            params[18] = 4
            params[9:11] = 0
        else:
            params[0] = 5 if limit <= 12 else (4 if light else 3)
            params[18] = 6 if limit > 12 else -1
            if not light:
                params[9:11] = (4, 8)
        before = ctx.elapsed()
        if not search.level(ctx, limit, data, root, pivots, params, workspace, buf):
            break
        elapsed = ctx.elapsed()
        nodes = int(workspace[-1][0])
        duration = elapsed - before
        ctx.log("small_blocks", limit, nodes, round(duration, 5), round(elapsed, 5))
        if limit == goal:
            break
        count = jump(limit, nodes, duration, elapsed, prior, simple, bool(generators))
        if simple and step != 2:
            count = 1
        if sprint:
            sprint = False
            if elapsed + max(duration, nodes * 3.3e-6) * 4.7 < 9.4:
                count = 2
        elif catch_up:
            catch_up -= 1
            if catch_up:
                count = 1
        elif (
            not simple
            and not light
            and step == 1
            and count == 2
            and early_triple(limit, nodes, duration, elapsed, prior)
        ):
            count = 3
            catch_up = 2
        prior = limit, nodes
        limit = min(goal, limit + step * count)
    return True


def warmup(ctx):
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
