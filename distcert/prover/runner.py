"""Dispatcher of the lower-bound prover. solve() first proves level 0 and, when the columns of H are distinct and
nonzero, level 2 (and level 4 for large sparse codes, with prefix). It then tries the structural proofs (hypergraph
products in hgp_certificate, projections in fiber_stage), determines the weight parity and the symmetries, and hands the
sector to the search that fits the structure of H and G (rows8, classproof, triangle, deg3_w6, heavy_columns,
orbit_graph, stepped, packing, vertex_search and others), falling back on the general tree search of general_tree. The
level loop chooses the next level from the measured growth of the trees (next_target) and may switch to another qubit
order, extra checks or mode when a trial level is clearly cheaper."""

import gc
import time
import numpy as np
from numba import njit

from .front.sparse.kernels import packed_basis, ones_in_span, make_hashes
from .front.sparse.conversion import sparse_matrix
from .front.sparse.algebra import header, initial_two, words
from .front.sparse.symmetry import discover
from .bfs_orders.ordering import distances
from .general_tree import Tree, BLOCK, DEGREE, HALF, MIXED, NORMAL, TRIPLES, triple_pairs
from . import hgp_certificate
from . import fiber_stage
from . import shortcuts
from . import refine_automorphisms
from . import regular
from . import refine_more
from . import prefix
from .fiber_transport import row_words
from . import classproof
from . import rings
from . import packing
from . import stepped
from . import vertex_search
from . import deg3_w6
from . import orbit_graph
from .strips import strip
from .triple_shell import levels as triples
from .heavy_columns import levels as heavy_levels
from . import deg4_pairs
from . import triangle
from . import wide
from . import rows8


@njit(cache=True)
def traverse(rows, qubits, columns, checks, seeds):
    visited = np.zeros(len(seeds), np.uint8)
    seen = np.zeros(len(rows) - 1, np.uint8)
    order = np.empty_like(seeds)
    end = 0
    for seed in seeds:
        if visited[seed]:
            continue
        visited[seed] = 1
        order[end] = seed
        start = end
        end += 1
        while start < end:
            bit = order[start]
            start += 1
            for pos in range(columns[bit], columns[bit + 1]):
                row = checks[pos]
                if seen[row]:
                    continue
                seen[row] = 1
                for item in range(rows[row], rows[row + 1]):
                    other = qubits[item]
                    if not visited[other]:
                        order[end] = other
                        end += 1
                        visited[other] = 1
    return order


def options(check, stab):
    degree = np.diff(check[2])
    dist = distances(int(np.argmax(degree)), *check[:4], *stab[:4])
    base = np.argsort(-degree, kind="stable")
    walk = traverse(*check[:4], base)
    return [np.lexsort((dist, -degree)), walk, np.arange(len(base)), np.lexsort((-degree, dist)), walk[::-1].copy()]


def next_target(history, step, upper, ctx, long_jump=False):
    target, _, elapsed = history[-1]
    if target + 2 * step >= upper or len(history) < 3 or elapsed < 0.00012:
        return target + step
    recent = history[-3:]
    rates = []
    for (start, count, _), (end, number, _) in zip(recent, recent[1:]):
        rates.append((number / max(1, count)) ** (step / (end - start)))
    rate = max(1.6, 0.35 * rates[0] + 0.65 * rates[1])
    now = ctx.elapsed()
    checkpoints = [limit - now for limit in (0.1, 1.0, 3.0, 10.0, 30.0, 100.0) if now < limit]
    if checkpoints and elapsed * rate * rate < (0.68 if now < 0.1 else 0.87) * checkpoints[0]:
        return target + 2 * step
    if len(checkpoints) > 1 and elapsed * rate > 1.4 * checkpoints[0] and elapsed * rate * rate < 0.88 * checkpoints[1]:
        if (
            long_jump
            and target + 3 * step < upper
            and max(rates) < 1.25 * min(rates)
            and elapsed * rate**3 < 0.69 * checkpoints[1]
        ):
            return target + 3 * step
        return target + 2 * step
    return target + step


def packing_target(history, step, upper, ctx):
    now = ctx.elapsed()
    target, count, elapsed = history[-1]
    if now < 0.1 and step == 1 and len(history) >= 3 and target >= 10 and count >= 1800 and elapsed >= 0.001:
        prev, nodes, _ = history[-2]
        earlier, base, _ = history[-3]
        last = (count / max(nodes, 1)) ** (1 / (target - prev))
        before = (nodes / max(base, 1)) ** (1 / (prev - earlier))
        rate = max(1.8, 0.9 * last + 0.1 * before)
        work = max(count * 1.1e-6, elapsed)
        if last > 1.6 and 0.65 * last < before < 1.7 * last:
            for jump in (4, 3):
                if jump == 4 and max(before, last) > 1.22 * min(before, last):
                    continue
                if target + jump < upper and work * rate**jump < 0.91 * (0.1 - now):
                    return target + jump
    candidate = next_target(history, step, upper, ctx)
    if candidate == target + 2 and step == 1 and count >= 200000 and now >= 1:
        prev, nodes, _ = history[-2]
        earlier, base, _ = history[-3]
        rate = 0.35 * (nodes / max(base, 1)) ** (1 / (prev - earlier)) + 0.65 * (count / max(nodes, 1)) ** (
            1 / (target - prev)
        )
        work = max(elapsed, count * 1e-6)
        for deadline in (3, 10, 30, 100):
            if work * rate < deadline - now:
                if work * rate * rate > 0.92 * (deadline - now):
                    return target + 1
                break
    return candidate


def warmup(ctx):
    thresholds = gc.get_threshold()
    try:
        gc.set_threshold(10000, 40, 40)
        compile_kernels(ctx)
    finally:
        gc.set_threshold(*thresholds)
        gc.collect()


def compile_kernels(ctx):
    strip.warmup(ctx)
    deg3_w6.warmup(ctx)
    regular.warmup()
    vertex_search.warmup(ctx)
    hgp_certificate.warm()
    fiber_stage.warmup(ctx)
    classproof.warmup(ctx)
    rings.warm()
    from . import shells_wide

    packing.shells6.sample(np.zeros((1, 11), np.int32), np.zeros((1, 7), np.int32), 4)
    shells_wide.recurrent(np.zeros((1, 11), np.int32), np.zeros((1, 7), np.int32))
    shells_wide.forms(np.zeros((1, 11), np.int32), np.zeros((1, 7), np.int32), 1, 6)
    rings.canopy(np.array([[1, 0], [1, 0], [1, 0]], np.int32), np.array([[3, 0, 1, 2]], np.int32), 2)
    triple_pairs(np.arange(3))
    stepped.shorten.eliminate(np.zeros((2, 3), np.uint64), 3, np.arange(3), 9, np.zeros((3, 3), np.uint64), 2)
    for left, right in ctx.toy_codes().values():
        order = np.arange(left.shape[1])
        check = sparse_matrix(right, order)
        stab = sparse_matrix(left, order)
        refine_automorphisms.warm(check[:4], stab[:4])
        refine_more.tint(check[:4], stab[:4], 1, 3)
        shortcuts.expand(right, check, order)
        sparse_matrix(np.asfortranarray(right), order)
        rank, basis = packed_basis(words(left, len(order)), len(order))
        ones_in_span(basis, len(order))
        initial_two(check[3][check[2][:-1]])
        syms, groups = discover(right, left, order)
        packing.overlap_rate(*check[:4])
        packing.run(None, check, stab, groups, syms, basis, 4, 1)
        stepped.Prover(check, stab, groups, syms, basis, 4).level(2, ctx.proof)
        orbit = orbit_graph.Search(check, stab, groups, syms, basis)
        orbit.level(2, ctx.proof)
        orbit.level(2, ctx.proof, warm=True)
        orbit.level(2, ctx.proof, direct=True)
        orbit.refresh(syms)
        tree = Tree(check, stab, options(check, stab)[0], groups, syms, basis)
        prefix.four(*check[:4], tree.static[8])
        tree.level(4, NORMAL, None)
    triples.warmup(ctx)
    packing.mixed_weight.warmup(ctx)
    heavy_levels.warmup(ctx)
    deg4_pairs.warmup(ctx)
    triangle.warmup()
    wide.warmup(ctx)
    rows8.warmup(ctx)


class Structural:
    def __init__(self, ctx, data, early):
        self.ctx = ctx
        self.sparse_data = data
        self.early_weight = early
        self.early_bound = early + 1
        self.startup_state = {}
        self.previous_header = None

    def proof(self, data):
        self.previous_header = None
        self.ctx.proof(data)

    def __getattr__(self, name):
        return getattr(self.ctx, name)

    def prove(self, check_mat, stab_mat, check, stab):
        product = hgp_certificate.try_sparse(check_mat, stab_mat, check[:4], stab[:4], self.upper_bound)
        if product is not None:
            certificate, bound = product
            self.proof(certificate)
            if bound >= self.upper_bound:
                return True
            self.early_bound = max(self.early_bound, bound)
        if check_mat.shape[1] - len(check_mat) - len(stab_mat) <= 64:
            labels = fiber_stage.probe(check_mat, stab_mat, self, parity_unknown=True)
            if labels is not None:
                prepared = fiber_stage.discover(check_mat, stab_mat, self, labels)
                if prepared is not None:
                    return fiber_stage.prove(check_mat, stab_mat, self, prepared)
        return False


def solve(Hx, Hz, sector, ctx):
    check_mat, stab_mat = (Hz, Hx) if sector == "X" else (Hx, Hz)
    num_rows, bits = check_mat.shape
    identity = np.arange(bits)
    upper = int(ctx.upper_bound)
    ctx.proof(header(bits, num_rows, identity) + bytes([1, 0, 0x13, 0, 2]))
    check = sparse_matrix(check_mat, identity)
    columns, checks = check[2:4]
    degree = np.diff(columns)
    random = np.random.default_rng(137)
    hashes = make_hashes(columns, checks, random.integers(1, 2**63, num_rows, dtype=np.int64))
    early = 0
    if upper > 2 and np.all(degree > 0) and len(np.unique(hashes)) == bits:
        ctx.proof(initial_two(checks[columns[:-1]]).tobytes())
        early = 2
    if upper <= early + 1 or not num_rows:
        return
    stab = sparse_matrix(stab_mat, identity)
    if upper > 4 and degree.min() == 3 and degree.max() == 5 and rows8.run(ctx, check, stab, stab_mat, degree):
        return
    heavy = len(check[1]) + len(stab[1]) > 42000
    fast_stepped = (
        heavy
        and degree.min() >= 5
        and np.ptp(degree)
        and degree.max() <= 32
        and np.all(degree % 2)
        and check[4].max() <= 32
        and len(stab[4])
        and stab[4].max() <= 64
        and np.diff(stab[2]).max() <= 32
        and 15 * num_rows * num_rows < 500_000_000
        and packing.overlap_rate(*check[:4]) > 0.025
    )
    fast = None
    if (
        heavy
        and degree.min() == degree.max()
        and degree.max() <= 4
        and check[4].max() <= 32
        and len(stab[1]) <= 6 * bits
    ):
        fast = refine_automorphisms.fast_group(check[:4], stab[:4], mixed=True)
    elif heavy and degree.min() != degree.max() and check[4].max() <= 32:
        if fast_stepped:
            fast = refine_more.thin(check[:4], stab[:4])
        if fast is None:
            fast = refine_automorphisms.fast_group(check[:4], stab[:4])
    if fast is None and early == 2 and upper > 4 and 20000 < len(check[1]) <= 250000 and check[4].max() <= 32:
        result = prefix.four(*check[:4], hashes)
        if len(result):
            ctx.proof(result.tobytes())
            early = 4
    data = check[2:4] + check[:2] + stab[2:5]
    projection = Structural(ctx, data, early)
    if not heavy and projection.prove(check_mat, stab_mat, check, stab):
        return
    if num_rows >= 16384 or len(stab_mat) >= 16384:
        return
    if check[4].max(initial=0) > 32:
        from .wide_rows import try_dp

        try_dp(check_mat, stab_mat, ctx)
        return
    if (
        bits <= 18 * 64
        and len(stab_mat)
        and np.all(degree == 3)
        and np.all(check[4] == 8)
        and packing.overlap_rate(*check[:4]) == 0
    ):
        return triples.solve(Hx, Hz, sector, ctx)
    even, odd = bool(np.all(degree % 2)), False
    defer = heavy and even
    if defer:
        basis = np.empty((0, 0), np.uint64)
    else:
        grank, basis = packed_basis(row_words(*stab[:2], bits), bits)
    if not even and (upper % 2 == 0 or bits - num_rows - grank <= 1):
        hrank, hbasis = packed_basis(row_words(*check[:2], bits), bits)
        even = ones_in_span(hbasis, bits)
        odd = not even and bits - hrank - grank == 1 and not np.any(stab[4] % 2)
    step = 2 if even or odd else 1
    if (
        step == 1
        and not heavy
        and bits <= 10 * 64
        and degree.min() >= 2
        and np.ptp(degree)
        and np.ptp(check[4])
        and bits - grank - num_rows <= 40
        and strip.prove(check_mat, stab_mat, ctx)
    ):
        return
    if odd and grank == hrank and upper > 8 and degree.max() <= 4 and check[4].max() <= 12:
        boundary = degree.min() == 1 and degree.max() == 3 and check[4].max() <= 8
        if boundary and triangle.prove(check_mat, check, stab, ctx):
            return
        lower = classproof.prove_strings(check, stab, hbasis, ctx, boundary)
        projection.early_bound = max(projection.early_bound, lower)
        ctx.log("class bound", lower, ctx.elapsed())
        if lower >= upper:
            return
    target = early + (2 if even else 1)
    while target < projection.early_bound:
        target += step
    shell_graph = (
        even
        and num_rows**2 * 6 <= 30_000_000
        and np.all(degree == 3)
        and np.all(check[4] == 6)
        and np.all(stab[4] == 6)
        and np.all(np.diff(stab[2]) == 3)
    )
    regular_graph = even and bits <= 4 * 64 and degree.min() >= 5 and np.ptp(degree) == 0
    colors = None
    if not heavy and step == 1 and degree.min() == 2 and degree.max() >= 2 * degree.min() and np.ptp(check[4]):
        keys = (degree + 65536 * np.diff(stab[2])).astype(np.uint64)
        colors = refine_automorphisms.paint(*check[:2], *stab[:2], keys, -1, 5)
        fast = refine_more.swaps(check[:4], stab[:4], colors)
    elif not heavy and not regular_graph:
        cross = step == 1 and degree.min() == 3 and degree.max() >= 6 and not np.ptp(check[4])
        if shell_graph:
            fast = regular.find(check[:4], stab[:4])
        if fast is None:
            fast = refine_automorphisms.fast_group(check[:4], stab[:4], mixed=cross)
        if shell_graph and fast is not None and len(np.unique(fast[1])) > 4:
            fast = None
    if fast is None:
        syms, groups = discover(check_mat, stab_mat, identity, data=data, colors=colors)
    else:
        syms, labels = fast
        partition = {}
        for bit, label in enumerate(labels):
            partition.setdefault(label, []).append(bit)
        groups = list(partition.values())
        ctx.log("automorphisms", len(syms), ctx.elapsed())
    if early == 2 and (len(groups) < 200 or heavy) and target + step < upper:
        target += step
    if heavy:
        if fast_stepped and len(groups) < bits // 8 and target < min(upper, 125):

            def basis_on_demand():
                return packed_basis(row_words(*stab[:2], bits), bits)[1]

            def probe(current_header):
                projection.previous_header = current_header
                if projection.prove(check_mat, stab_mat, check, stab):
                    return True
                if projection.previous_header is None:
                    ctx.proof(current_header)
                return False

            return stepped.run(ctx, check, stab, groups, syms, basis_on_demand, target, step, probe)
        if ctx.elapsed() < 0.095 and target < min(upper, 125):
            uniform = degree.min() == degree.max() and degree.max() <= 4
            if uniform:
                priority = packing.peeled(groups.copy(), 2048, *packing.sparse(*check[2:5], identity))
            else:
                priority = options(check, stab)[0]
            plain = Tree(check, stab, priority, labels if fast else groups, syms, basis)
            mode = TRIPLES if uniform and plain.add_triples() else (NORMAL if uniform else HALF)
            ctx.proof(plain.header)
            projection.previous_header = plain.header
            while target < min(upper, 125) and ctx.elapsed() < 0.095:
                done, nodes, size = plain.level(target, mode, ctx, 120000)
                ctx.log("plain", target, done, nodes, ctx.elapsed())
                if done == 2:
                    return
                if done != 1:
                    break
                target += step
                projection.early_bound = target
                if nodes > 14000:
                    break
        if target < upper and degree.min() == degree.max() == 3 and wide.run(ctx, check, stab, syms, target):
            return
        if target >= upper or projection.prove(check_mat, stab_mat, check, stab):
            return
        if defer:
            _, basis = packed_basis(row_words(*stab[:2], bits), bits)
        while target < projection.early_bound:
            target += step
    if len(stab[4]) and 10 * num_rows * num_rows < 500_000_000 and degree.max() <= 32:
        overlap = packing.overlap_rate(*check[:4])
        if (
            step == 1
            and not heavy
            and upper > 4
            and bits <= 20 * 64
            and degree.min() == 3
            and degree.max() > 3
            and not np.ptp(check[4])
            and 9 <= check[4][0] <= 12
            and np.diff(stab[2]).max() <= 32
        ):
            rows, columns = packing.sparse(*check[2:5], identity)
            if packing.shells_wide.compact(rows, columns) == 6:
                stab_cols = packing.sparse(*stab[2:5], identity)[1]
                if packing.mixed_weight.run_short(ctx, check_mat, stab_mat, groups, syms, (rows, columns, stab_cols)):
                    return
        if shell_graph and not overlap and len(groups) <= 8:
            return deg3_w6.solve(check_mat, stab_mat, (check[3], stab[3]), syms, groups, ctx)
        if regular_graph and not overlap and len(groups) <= 4:
            return heavy_levels.run(ctx, check_mat, stab_mat, syms, groups, target, step)
        clustered = degree.min() >= 5 and np.ptp(degree) and overlap > 0.025
        if (
            clustered
            and bits <= 8 * 64
            and step == 1
            and len(groups) == bits
            and heavy_levels.run(ctx, check_mat, stab_mat, syms, groups, target, step)
        ):
            return
        graded = (
            degree.min() >= 3
            and len(np.unique(degree)) >= 3
            and 0 < overlap < 0.025
            and np.ptp(check[4])
            and degree.max() >= 2 * degree.min()
        )
        varied = 0 < degree.min() <= 2 and np.ptp(degree) and np.ptp(check[4]) and len(groups) > 8 and overlap < 0.025
        if (
            step == 1
            and not heavy
            and (varied or graded)
            and degree.max() <= 12
            and stab[4].max() <= 64
            and np.diff(stab[2]).max() <= 32
        ):
            return orbit_graph.run(ctx, check, stab, groups, syms, basis, target)
        if (graded or clustered) and 15 * num_rows * num_rows < 500_000_000 and max(stab[4]) <= 64:
            return stepped.run(ctx, check, stab, groups, syms, basis, target, step)
        if not clustered and overlap < 0.15 and not (degree.mean() >= 5 and step == 1 and overlap > 0.03):
            if (
                even
                and not heavy
                and not overlap
                and len(groups) <= 64
                and np.all(degree == 4)
                and not np.ptp(check[4])
                and stab[4].mean() > 7
                and deg4_pairs.run(ctx, check, stab, groups, syms, basis, target)
            ):
                return
            return packing.run(
                ctx, check, stab, groups, syms, basis, target, step, packing_target, projection.previous_header
            )
    orders = options(check, stab)
    biased = np.ptp(degree) and np.ptp(check[4]) and 8 < len(groups) <= 4096 and degree.max() <= 32
    if biased:
        orders.insert(0, packing.peeled(groups.copy(), 2048, *packing.sparse(*check[2:5], identity)))
    dense = degree.mean() >= 4.8
    mode = HALF if dense else NORMAL
    if stab[4].mean() <= 7 and degree.mean() < 4:
        mode = BLOCK
    tree = Tree(check, stab, orders[0], groups, syms, basis)
    ctx.proof(tree.header)
    if vertex_search.solve(check_mat, stab_mat, ctx, syms, groups, orders[0], basis, even, target, tree, mode, step):
        return
    history = []
    race = not biased and len(groups) > 4 and ctx.elapsed() < 0.02
    short_race = check_mat.size < 3000000 and (degree @ degree) < 1000000 and degree.max() >= 4
    degree_race = degree.min() < degree.max()
    shell_race = (
        np.all(degree >= 3)
        and check[4][0] in (6, 7, 8)
        and np.all(check[4] == check[4][0])
        and len(groups) <= 2 * upper
    )
    if shell_race:
        short_race = degree_race = False
    ctx.log("init", len(groups), len(syms), step, ctx.elapsed())
    while target < min(upper, 125) and ctx.time_left() > 0.012:
        start = time.perf_counter()
        outcome, nodes, size = tree.level(target, mode, ctx)
        seconds = time.perf_counter() - start
        ctx.log("level", target, outcome, nodes, size, round(seconds, 5), round(ctx.elapsed(), 5))
        if outcome != 1 or target + step >= upper:
            return
        history.append((target, nodes, seconds))
        if shell_race and (nodes >= 35000 or (nodes >= 5000 and ctx.elapsed() >= 0.075)):
            shell_race = False
            race = False
            if tree.add_shells(128 // int(check[4][0]) ** 2):
                ctx.proof(tree.header)
                history.clear()
                mode = MIXED if degree.min() == 3 and degree.max() > 3 else BLOCK
                ctx.log("shell header", len(tree.header), ctx.elapsed())
        if race and nodes >= 1750 and target >= 5:
            race = False
            chosen, best = 0, nodes
            for index, order in enumerate(orders[1:3], 1):
                if ctx.elapsed() > 0.015 or nodes > 6500:
                    break
                variant = Tree(check, stab, order, groups, syms, basis)
                done, other, _ = variant.level(target, mode, None, best)
                if done == 1 and other < 0.85 * best:
                    tree, best, chosen = variant, other, index
            if chosen:
                ctx.proof(tree.header)
                history.clear()
            ctx.log("order", chosen, nodes, best, ctx.elapsed())
        if short_race and nodes >= 3100 and history and (not biased or ctx.elapsed() > 0.1):
            short_race = False
            refs, expanded = shortcuts.expand(check_mat, check, identity)
            if refs and len(refs) + num_rows < 16384 and nodes <= 180000:
                more, widened = shortcuts.expand(stab_mat, stab, identity)
                candidates = [tree.order]
                if np.ptp(check[4]) > 0:
                    candidates.insert(0, options(expanded, widened)[0])
                limit = int(nodes * 0.80)
                winner = None
                for order in candidates:
                    variant = Tree(expanded, widened, order, groups, syms, basis, extras=refs, gen_extra=more)
                    start = time.perf_counter()
                    done, other, _ = variant.level(target, NORMAL, None, limit)
                    ctx.log("extra race", target, len(refs), done, nodes, other, ctx.elapsed())
                    if done == 1:
                        winner = variant
                        winning = (target, other, time.perf_counter() - start)
                        limit = int(other * 0.90)
                        if other < nodes * 0.6:
                            break
                if winner is not None:
                    tree = winner
                    mode = NORMAL
                    ctx.proof(tree.header)
                    history = [winning]
                    if winning[1] < nodes * 0.66:
                        degree_race = False
        if degree_race and history and nodes > 6000 and ctx.elapsed() > 0.091:
            degree_race = False
            if nodes < 150000:
                begin = time.perf_counter()
                done, other, volume = tree.level(target, DEGREE, None, int(nodes * 0.94))
                cost = time.perf_counter() - begin
                ctx.log("degree race", done, nodes, other, seconds, cost)
                if done == 1 and cost + volume / 30000000 < 1.03 * (seconds + size / 30000000):
                    mode = DEGREE
                    history.clear()
        target = next_target(history, step, upper, ctx, biased) if history else target + step
        if shell_race and nodes >= 5000 and history:
            target = history[-1][0] + step
