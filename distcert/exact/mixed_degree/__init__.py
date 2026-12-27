"""Opening proof search for sector X of codes with qubits of degree 3 and of one higher degree between 5 and 7.

It applies to codes with an X-Z duality and the covering structure found by cover.deck, in which every check and
every stabilizer has weight 3 plus the higher degree. Solver proves a level in two tasks. The first proves the
branches below the orbit representatives of the high-degree qubits; the second proves the branches of one block of
low-degree qubits once and writes them again for every block, with qubits and checks relabelled. The extra checks
are fans around each root (tables.fans), some of them chosen from the nodes sampled during a trial run
(tables.select).
"""

import numpy as np
from numba import njit
from .tables import cache_bank, compact_graph, fans, pair_tables, select, aligned
from .tree import encoding, stack, translate, visit
from ..witness_algebra import sparse, factor
from ..spread import patch_search


@njit(cache=True, no_cfunc_wrapper=True)
def integers(values):
    out = np.empty(5 * len(values), np.uint8)
    offset = 0
    for value in values:
        while value >= 128:
            out[offset] = 128 + (value & 127)
            value >>= 7
            offset += 1
        out[offset] = value
        offset += 1
    return out[:offset]


def encode(values):
    return integers(np.ascontiguousarray(values, np.int32)).tobytes()


def header(width, height, order, extras, gens):
    body = encode([width, height, 1]) + encode(order) + encode([len(extras)])
    if extras:
        body += encode(np.concatenate(extras))
    body += encode([len(gens)])
    body += b"".join(encode(perm) for perm in gens) + bytes(6)
    return b"FDLB\x05" + len(body).to_bytes(4, "little") + body


def dictionary(graph, root, src, preview=True):
    base = cache_bank(graph, root, src[:64], preview)
    if len(src) > 64:
        reserve = cache_bank(graph, root, src[64:], False)
        return (*base, reserve[0], reserve[3])
    return (*base, np.empty(0, np.uint64), np.empty((0, 0, 0), np.uint64))


class Task:
    def __init__(self, graph, rank, images, checks, prefix, which, stabilizer=None, fresh=False):
        self.images = images
        self.checks = checks
        self.graph = compact_graph(graph, images[0], checks[0], rank)
        self.tables = pair_tables(self.graph, fresh)
        first = self.graph[-1]
        self.roots = np.flatnonzero(first != np.r_[-1, first[:-1]])[:prefix]
        self.kind = which
        self.codes = []
        self.banks = []
        if stabilizer is not None:
            rows, sizes, cols, degree = stabilizer
            position = np.argsort(images[0])
            leader = images[0, position[rows].min(axis=1)]
            hits = cols[images[0]].copy()
            weights = np.where(leader[hits] == images[0, :, None], 1, 2).astype(np.int32)
            weights[np.arange(hits.shape[1])[None, :] >= degree[images[0], None]] = 0
            self.stab = hits, weights, -sizes
        else:
            self.stab = np.empty((0, 0), np.int32), np.empty((0, 0), np.int32), np.empty(0, np.int32)

    def setup(self, height, extras, references, params, factors, brief):
        copies = len(self.images)
        width = len(self.images[0])
        numbers = np.zeros((copies, len(self.checks[0]) + 128 + width + len(self.stab[2])), np.int32)
        numbers[:, : len(self.checks[0])] = self.checks
        start = len(self.checks[0]) + 128
        numbers[:, start : start + width] = self.images
        numbers[:, start + width :] = np.arange(len(self.stab[2]))
        if not self.kind or not params[0]:
            self.codes.append(encoding(numbers))
            vector = np.empty(0, np.uint64)
            mesh = np.empty((0, 0, 0), np.uint64)
            self.banks.append((vector, vector, vector, mesh, np.empty((0, 0), np.uint64), vector, mesh))
            return references
        for index, root in enumerate(self.roots):
            if self.kind == 1:
                amount = int(params[4]) if index < 3 else int(params[8])
            else:
                amount = (64, 48, 24, 12, 6, 3, 1)[min(index, 6)]
                if index == 0 and len(params) > 13:
                    amount = int(params[13])
            amount = min(amount, (height - len(extras)) // copies)
            budget = (4 * height - references) // copies
            src, used = fans(self.graph, int(root), amount, budget, self.kind, 3 if brief else 999)
            if len(params) > 9 and params[9] and amount >= 5:
                bank = dictionary(self.graph, int(root), src)
                samples = np.zeros((1024, 33), np.uint16)
                level = int(params[9]) - (2 if self.kind == 2 and self.graph[0].shape[1] > 5 else 0)
                workspace = stack(self.graph, len(factors[0]), level)
                visit(
                    self.graph,
                    self.tables,
                    bank,
                    workspace,
                    int(root),
                    level,
                    factors,
                    self.images,
                    np.empty(1 << 16, np.uint16),
                    params,
                    np.zeros(16, np.int64),
                    samples,
                    tuple(array.copy() for array in self.stab),
                )
                count = int(workspace[0][3])
                learned, cost = select(self.graph, samples, count, amount, budget, int(params[10]), 5)
                if len(learned):
                    extra, more = fans(self.graph, int(root), amount - len(learned), budget - cost, self.kind, 999)
                    src = np.concatenate((learned, extra))
                    used = cost + more
            references += used * copies
            for block in range(copies):
                for pos, source in enumerate(src):
                    length = source[0]
                    record = source[: length + 1].copy()
                    record[1:] = self.checks[block, record[1:]]
                    numbers[block, len(self.checks[0]) + pos] = height + len(extras)
                    extras.append(record)
            self.banks.append(dictionary(self.graph, int(root), src, not brief))
            self.codes.append(encoding(numbers))
        return references


class Solver:
    def __init__(self, ctx, graph, factors, gens, layout, stabilizer, fresh=False, params=None, long_jump=False):
        self.ctx = ctx
        self.side = "X"
        self.factors = factors
        width = len(graph[2])
        height = len(graph[0])
        self.width = width
        # empirical settings of tree.py, for check rows of at most eight qubits (normal) and wider ones (broad)
        normal = [1, 1, 3, 8, 64, 1, 4, 0, 24, 12, 50, 18, 0, 64, 1, 2]
        broad = [1, 1, 3, 8, 14, 1, 3, 0, 6, 12, 50, 8, 2, 96, 1, 2]
        self.params = np.array(params or (normal if graph[0].shape[1] <= 8 else broad), np.int32)
        if long_jump:
            self.params[[2, 8, 9]] = [6, 40, 14]
        checks = np.arange(height, dtype=np.int32).reshape(1, -1)
        order, rank, columns, checkmap = layout
        light = fresh and graph[0].shape[1] > 8
        self.tasks = [
            Task(graph, rank, order.reshape(1, -1), checks, int(graph[3].min()) ** 2, 1, stabilizer, fresh),
            Task(graph, rank, columns, checkmap, None, 2, fresh=light),
        ]
        if light:
            self.params[[0, 3, 6, 11, 12, 14, 15]] = 0
        elif fresh:
            self.params[9] = 0
            self.params[13] = 64
            self.params[12] = 0
        extras = []
        refs = 0
        for task in self.tasks:
            refs = task.setup(height, extras, refs, self.params, factors, fresh and task.kind == 1)
        self.high = self.params.copy()
        if fresh:
            self.high[[3, 6, 11]] = 0
        self.header = header(width, height, order, extras, gens)
        self.start = encode([19, len(gens), *range(len(gens))])
        self.tokens = np.empty(1 << 17, np.uint16)
        self.buffer = np.empty(2 * len(self.tokens) + 1, np.uint8)
        self.stats = None
        self.bound = 0

    def emit(self, value):
        self.ctx.proof(self.side, value)

    def prove(self, level, monitor=None):
        self.emit(self.header + encode([1, level]) + self.start)
        self.header = b""
        if level == 0:
            self.emit(b"\x02")
            return 1
        total = 0
        samples = np.zeros((0, 33), np.uint16)
        for task in self.tasks:
            params = self.high if task.kind == 1 else self.params
            workspace = stack(task.graph, self.width, level)
            stab = tuple(array.copy() for array in task.stab)
            activity = np.zeros(16, np.int64)
            copies = len(task.images)
            copies_out = [bytearray() for _ in range(copies)]
            for index, root in enumerate(task.roots):
                label = index if len(task.banks) > 1 else 0
                code = task.codes[label]
                while True:
                    count, result = visit(
                        task.graph,
                        task.tables,
                        task.banks[label],
                        workspace,
                        int(root),
                        level,
                        self.factors,
                        task.images,
                        self.tokens,
                        params,
                        activity,
                        samples,
                        stab,
                    )
                    for block in range(copies):
                        end = translate(self.tokens, count, code[block], self.buffer)
                        total += end
                        copies_out[block].extend(memoryview(self.buffer)[:end])
                    if len(copies_out[0]) >= 1048576:
                        self.emit(bytes(copies_out[0]))
                        copies_out[0].clear()
                    if result > 0 or total > 900000000:
                        if result > 0:
                            self.ctx.submit_if_better(self.side, workspace[-2][:result].tolist())
                        self.emit(bytes(copies_out[0]) + b"\x03")
                        return -1 if result > 0 else 0
                    if result:
                        break
                if monitor:
                    monitor(task.kind, index, activity.copy(), total)
            for part in copies_out:
                if part:
                    self.emit(bytes(part))
        self.emit(b"\x02")
        return max(1, total)


def incidence(rows, cols):
    return rows[:, 1:].copy(), rows[:, 0].copy(), cols[:, 1:].copy(), cols[:, 0].copy()


def opening(run):
    rows, cols = run.adj[0]
    stabs = run.adj[1][0]
    _, _, high, low = run.bundle
    if (
        low != 3
        or not 5 <= high <= 7
        or high != cols[:, 0].max()
        or run.size >= 1 << 14
        or len(stabs) != len(rows)
        or np.any(rows[:, 0] != low + high)
        or np.any(stabs[:, 0] != low + high)
    ):
        return None
    graph = incidence(rows, cols)
    syms = np.asarray(run.gens[:16], np.int32)
    layout = aligned(run.bundle, graph, syms)
    if layout is None:
        return None
    basis, marked, _, _, reverse = run.fac[1]
    args = run.ctx, graph, (basis, marked, reverse), syms, layout, incidence(*run.adj[1])
    start = 14 if high == 5 else 12
    bound = 0
    volume = 0
    solver = None
    for step in range(3):
        if step == 1 and high > 5:
            continue
        fresh = step < 2
        if not fresh and run.patch is not None:
            patch_search(run, 0, run.ctx.elapsed() + 0.01, 8)
        end = (run.upper - 1) & ~1
        if end < bound:
            break
        target = start + 2 * step
        long_jump = not fresh and high == 5 and end >= start + 8
        if long_jump:
            target += 2
        target = min(end, target)
        if step != 1:
            solver = Solver(*args, fresh=fresh, long_jump=long_jump)
        size = solver.prove(target)
        if size <= 0:
            run.upper = min(run.upper, run.ctx.best_weight or run.upper)
            break
        bound, volume = target + 2, size
    return bound, volume


def warmup(ctx):
    low, high = 3, 5
    matrix = np.zeros((low * high, low * low + high * high), np.uint8)
    for row in range(low * high):
        block, slot = divmod(row, low)
        matrix[row, block * high : (block + 1) * high] = 1
        matrix[row, high * high + slot * low : high * high + (slot + 1) * low] = 1
    graph = incidence(*sparse(matrix))
    width = matrix.shape[1]
    order = np.arange(width, dtype=np.int32)
    basis, marked, _, _, reverse = factor(sparse(matrix)[0], order, np.zeros(width, np.uint64))
    columns = order[: high * high].reshape(high, high).copy()
    checks = np.arange(low * high, dtype=np.int32).reshape(high, low).copy()
    rank = np.roll(order, high * high)
    layout = np.argsort(rank).astype(np.int32), rank, columns, checks
    syms = order.reshape(1, -1)
    Solver(ctx, graph, (basis, marked, reverse), syms, layout, graph).prove(2)
