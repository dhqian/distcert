"""Level loop of the triple-shell search. solve() builds the tables and the header and proves levels from W = 4 upward,
in steps of 2 under even- or odd-weight rounding; layer() writes one level and ends it with END, or with ABORT when a
zero-syndrome node is a nontrivial logical, which it submits as an upper bound."""

import numpy as np
from .engine import fresh, run
from .layout import prepare, var, basis, reduce_vector


def config():
    return np.array([4, 9, 100, 60, 2, 1, 1, 0, 20, 0, 200, 0, 0, 20, 1, 0, 0, 0, 0, 0], np.int32)


def layer(ctx, problem, root, limit, stabilizers, basis_cache, data):
    rolling, work = fresh(problem)
    hist = np.zeros((limit + 1, 20, 10), np.int64)
    roots = np.zeros(len(rolling[0]) + 1, np.int64)
    ctx.proof(b"\x01" + var(limit) + root)
    while True:
        code, size = run(problem, rolling, work, limit, data, hist, roots)
        if size:
            ctx.proof(data[:size].tobytes())
        if code == 1:
            ctx.proof(b"\x02")
            return True, hist, roots
        if code == 2:
            if not basis_cache:
                basis_cache.append(basis(stabilizers))
            support = np.flatnonzero(rolling[0] == 1).tolist()
            if reduce_vector(basis_cache[0], sum(1 << col for col in support)):
                ctx.proof(b"\x03")
                if len(support) < ctx.upper_bound:
                    ctx.submit(support)
                return False, hist, roots
        if ctx.time_left() <= 0:
            return False, hist, roots


def solve(Hx, Hz, sector, ctx):
    checks, stabilizers = (Hz, Hx) if sector == "X" else (Hx, Hz)
    options = config()
    options[17] = 1
    options[18], options[19] = 2, 3
    problem, header, root, even, odd = prepare(checks, stabilizers, options)
    if not len(problem[-1][0]):
        return
    options[3], options[8], options[0], options[13] = 20, 2, 2, 0
    ctx.proof(header)
    data = np.empty(2**20 + 100 * (checks.shape[1] + 1), np.uint8)
    cache = []
    step = 2 if even or odd else 1
    maximum = max(0, ctx.upper_bound - step)
    for limit in range(min(maximum, 4 + int(odd)), maximum + 1, step):
        if limit >= 20:
            options[11], options[12], options[10], options[13] = 1, 35, 180, 4
            options[15], options[16] = 3, 20
        if not layer(ctx, problem, root, limit, stabilizers, cache, data)[0]:
            return


def warmup(ctx):
    for checks, stabilizers in ctx.toy_codes().values():
        problem, header, root, even, odd = prepare(checks, stabilizers, config())
        data = np.empty(1, np.uint8)
        rolling, work = fresh(problem)
        run(problem, rolling, work, 2, data, np.zeros((3, 20, 10), np.int64), np.zeros(1, np.int64))
