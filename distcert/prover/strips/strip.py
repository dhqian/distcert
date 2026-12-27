"""Entry point of the strip search, which the runner tries on small codes (at most 640 qubits) with irregular row and
column weights. prove() finds the regions, writes the header and proves increasing levels with strips.tree until a
level fails, the upper bound is reached or the time runs out."""

import numpy as np

from .layout import direction, strips, var, header, compile_graph, peel, section, chain
from .tree import run
from .small import compact


def configure(checks, stabs, axis, priority, root, regions):
    count, total = checks.shape
    cols = [col for col in priority if (root >> col) & 1]
    roots = np.arange(len(cols) + 1, dtype=np.int32), np.asarray(cols, np.int32)
    starts = np.zeros(len(regions), np.int32)
    graph, extras = compile_graph(checks, stabs, axis, priority, regions + [root], starts)
    local = compact(graph, axis)
    if local is None:
        return None
    data = header(total, count, priority, extras, regions + [root])
    starts[:] = count + len(extras) + np.arange(len(starts))
    op = b"\x10" + var(count + len(extras) + len(starts))
    return data, (graph, local), roots, op


def prepare(checks, stabs):
    if len(checks) > 2048 or checks.sum(axis=1).max(initial=0) > 32:
        return None, 0
    axis = direction(checks, stabs)
    found = strips(checks, stabs, axis) if axis else None
    if not found:
        return None, 0
    problem, root, best, _, _ = found
    if len(best) < 4 or root.bit_count() * 3 > len(axis):
        return None, 0
    weights = stabs.sum(0).astype(float)
    if weights.std() > 0:
        tilted = (np.argsort(axis[::-1]) + 6 * weights / weights.std()).argsort().tolist()
        changed = chain(tilted, problem)
        if len(changed) >= len(best):
            best = changed
    band = axis[: round(len(axis) * 2.85 / len(best))]
    if section(band, *problem):
        root = sum(1 << col for col in band)
    priority = peel(checks, axis, root)
    return configure(checks, stabs, axis, priority, root, best), len(best)


def settings():
    return np.array([2, 100, 11, 20, 0, 0, 0, 0, 0, 1, 2, 1, 1, 2, 4, 1] + [0] * 4, np.int64)


def prove(checks, stabs, ctx):
    setup, slices = prepare(checks, stabs)
    if setup is None:
        return False
    data, graph, roots, op = setup
    ctx.proof(data)
    params = settings()
    last = int(ctx.upper_bound) - 1
    level = min(slices + 5, last)
    previous = 0
    previous_step = 0
    while ctx.time_left() > 0:
        before = ctx.elapsed()
        done, stats = run(level, graph, roots, b"\1" + var(level) + op, params, ctx)
        if done != 1 or level == last:
            break
        jump = 2 if stats[0] < 4000 else 1
        if 4000 <= stats[0] < 20000 and ctx.elapsed() < 0.2:
            jump = 3
        elapsed = ctx.elapsed()
        if previous and previous_step == 1 and before > 1 and 3 < elapsed < 28:
            growth = min(4.0, max(2.0, stats[0] / previous))
            prediction = max(elapsed - before, stats[0] * 2.35e-6) * growth**2
            if elapsed < 9 and prediction < 0.92 * (30 - elapsed) and prediction < ctx.time_left():
                jump = 2
            elif elapsed >= 10 and prediction < 0.95 * ctx.time_left():
                jump = 2
        previous = stats[0]
        previous_step = jump
        level = min(last, level + jump)
    return True


def warmup(ctx):
    stabs, checks = ctx.toy_codes()["toric3"]
    direction(checks, stabs)
    axis = list(range(checks.shape[1]))
    strips(checks, stabs, axis)
    root = (1 << len(axis)) - 1
    priority = peel(checks, axis, root)
    _, graph, roots, op = configure(checks, stabs, axis, priority, root, [root])
    run(2, graph, roots, op, settings(), ctx)
