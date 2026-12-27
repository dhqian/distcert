"""Extra checks, node samples and qubit reordering for the sampled_kernel kernel.

attach switches a proof to the sampled_kernel kernel with the extra checks of perimeter.tables, and install declares
extra checks in the certificate header, together with their overlaps with the checks (conflicts) and a reservoir for
node samples. enable makes the kernel also collect per-stabilizer statistics (votes); arrange reorders the qubits by
them, probe and reorder try such orders on a trial run of level 16, and switch decides between levels which of these
steps to take, including training extra checks (dictionary.train) and installing deg3_w6_kernel. contact_order orders
the qubits orbit by orbit, taking next the orbit with the most check contacts with the orbits already placed.
"""

import numpy as np
from . import sampled_kernel
from . import deg3_w6_kernel
from numba import njit
from .perimeter import tables, distances
from .trees import stack
from .dictionary import train


def enable(proof):
    problem = proof.problem
    shells = problem[-1]
    samples = shells[5]
    votes = np.zeros(2 + 7 * len(problem[2]), np.int64)
    votes[:2] = samples[0]
    shells = (*shells[:5], (votes, *samples[1:]), shells[6])
    proof.problem = (*problem[:-1], shells)


@njit(cache=True, no_cfunc_wrapper=True)
def arrange(stabs, stabcols, order, roots, votes, rounds, bias):
    size = len(order)
    priority = np.empty_like(order)
    taken = np.zeros(len(stabs), np.uint8)
    result = np.empty_like(order)
    for index in range(size):
        priority[order[index]] = size + index
    length = len(roots)
    for index in range(length):
        col = roots[index]
        result[index] = col
        priority[col] = index
        for slot in range(1, 4):
            taken[stabcols[col, slot]] = 1
    cost = np.zeros(size, np.float64)
    total = np.zeros_like(cost)
    for row in range(len(stabs)):
        if not taken[row]:
            for pos in range(1, 7):
                col = stabs[row, pos]
                cost[col] += votes[7 * row + pos + 2]
                total[col] += votes[7 * row + 2]
    while True:
        best = 1.0e20
        winner = -1
        for col in order:
            if total[col]:
                merit = (cost[col] + 0.001) / (total[col] + 0.001)
                if bias:
                    merit /= total[col] ** bias
                if merit < best:
                    best = merit
                    winner = col
        if winner < 0:
            break
        priority[winner] = length
        result[length] = winner
        length += 1
        for slot in range(1, 4):
            row = stabcols[winner, slot]
            if taken[row]:
                continue
            taken[row] = 1
            for pos in range(1, 7):
                col = stabs[row, pos]
                cost[col] -= votes[7 * row + 2 + pos]
                total[col] -= votes[7 * row + 2]
    for col in order:
        if priority[col] >= size:
            priority[col] = length
            result[length] = col
            length += 1
    for turn in range(rounds):
        changed = 0
        for col in order:
            old = priority[col]
            if old < len(roots):
                continue
            boundary = np.empty(3, np.int32)
            delta = np.empty(3, np.int64)
            for slot in range(3):
                row = stabcols[col, slot + 1]
                earliest = size
                increment = 0
                alternative = 0
                for pos in range(1, 7):
                    other = stabs[row, pos]
                    if other == col:
                        increment = votes[7 * row + 2 + pos]
                    elif priority[other] < earliest:
                        earliest = priority[other]
                        alternative = votes[7 * row + 2 + pos]
                boundary[slot] = earliest
                delta[slot] = increment - alternative
            shift = 0
            gain = 0
            for slot in range(3):
                dest = boundary[slot]
                if dest < len(roots):
                    continue
                change = 0
                for edge in range(3):
                    if old <= boundary[edge] <= dest:
                        change += delta[edge]
                    if dest <= boundary[edge] <= old:
                        change -= delta[edge]
                if change > gain:
                    gain = change
                    shift = dest - old
            if gain > 0:
                changed += 1
                step = 1 if shift > 0 else -1
                for index in range(old, old + shift, step):
                    other = result[index + step]
                    result[index] = other
                    priority[other] = index
                result[old + shift] = col
                priority[col] = old + shift
        if not changed:
            break
    return result


@njit(cache=True, no_cfunc_wrapper=True)
def contact_order(rows, cols, roots, orbit):
    count = len(roots)
    contacts = np.zeros((count, count), np.int32)
    order = np.empty(len(cols), np.int32)
    for row in rows:
        for pos in range(1, row[0] + 1):
            group = orbit[row[pos]]
            for other in range(1, row[0] + 1):
                contacts[group, orbit[row[other]]] += 1
    score = cols[roots, 0].astype(np.int64) * (contacts.sum() + 1)
    rank = np.empty(count, np.int32)
    for step in range(count):
        pick = np.argmax(score)
        rank[pick] = step
        score += contacts[pick]
        score[pick] = -1
        contacts[:, pick] = 0
    order[:] = np.argsort(rank[orbit], kind="mergesort")
    return order


@njit(cache=True, no_cfunc_wrapper=True)
def conflicts(rows, cols, table, edge, exact):
    used = len(table)
    size = len(rows)
    overlap = np.zeros((used, 2 * size if exact else size), np.uint32)
    remote = np.zeros((used, used), np.bool_)
    points = np.empty((used, (table.shape[1] - 1) * (rows.shape[1] - 1) + 1), np.int32)
    marks = np.zeros(len(cols), np.uint8)
    touched = np.empty(len(cols), np.int32)
    stamp = np.full(len(cols), -1, np.int32)
    for extra in range(used):
        count = 0
        for part in range(1, table[extra, 0] + 1):
            row = table[extra, part]
            for pos in range(1, rows[row, 0] + 1):
                col = rows[row, pos]
                if stamp[col] != extra:
                    stamp[col] = extra
                    touched[count] = col
                    count += 1
                    marks[col] = 0
                marks[col] ^= 1
        length = 0
        for pos in range(count):
            col = touched[pos]
            if marks[col]:
                length += 1
                points[extra, length] = col
                for idx in range(1, cols[col, 0] + 1):
                    overlap[extra, cols[col, idx]] |= edge[col, idx]
        points[extra, 0] = length
        if exact:
            for row in range(size):
                if not overlap[extra, row]:
                    continue
                for pos in range(1, rows[row, 0] + 1):
                    col = rows[row, pos]
                    for idx in range(1, cols[col, 0] + 1):
                        other = cols[col, idx]
                        if other != row:
                            overlap[extra, size + other] |= edge[col, idx]
        for earlier in range(extra):
            if exact:
                for part in range(1, points[earlier, 0] + 1):
                    col = points[earlier, part]
                    if stamp[col] == extra and marks[col]:
                        remote[extra, earlier] = remote[earlier, extra] = True
                        break
                continue
            for part in range(1, table[earlier, 0] + 1):
                if overlap[extra, table[earlier, part]]:
                    remote[extra, earlier] = remote[earlier, extra] = True
                    break
    return overlap, remote


def reservoir(capacity):
    data = np.empty((capacity, 33), np.int32)
    return np.array([0, 512], np.int64), data, np.empty_like(data), np.empty_like(data, dtype=np.uint32)


@njit(cache=True, no_cfunc_wrapper=True)
def near(rows, cols):
    pairs = np.zeros((len(rows) + 1, len(rows)), np.uint32)
    for row in range(len(rows)):
        for pos in range(1, rows[row, 0] + 1):
            col = rows[row, pos]
            if cols[col, 0] == 3:
                pairs[-1, row] |= np.uint32(1) << (pos - 1)
            for idx in range(1, cols[col, 0] + 1):
                second = cols[col, idx]
                if second == row:
                    continue
                for offset in range(1, rows[second, 0] + 1):
                    other = rows[second, offset]
                    if other == col:
                        continue
                    for part in range(1, cols[other, 0] + 1):
                        last = cols[other, part]
                        if last != second and last != row:
                            pairs[row, last] |= np.uint32(1) << (pos - 1)
    return pairs


def install(proof, offers, sources, slack, capacity):
    data, cols, stabs, stabcols, span, layout = proof.problem[:6]
    rows = data[0]
    masks, remote = conflicts(rows, cols, sources, layout[1], getattr(proof, "trios", False))
    proof.prefix = proof.header(proof.order, len(rows), proof.syms, sources)
    proof.problem = (
        data,
        cols,
        stabs,
        stabcols,
        span,
        layout,
        (offers, sources, masks, remote, slack, reservoir(capacity), near(rows, cols)),
    )
    return proof


def attach(proof):
    data, cols, stabs, stabcols, span, tables_in = proof.problem
    layout = tables_in[:3]
    rows = data[0]
    assert proof.state is None and len(rows) == len(proof.run.adj[proof.side][0])
    offers, sources = tables(rows, cols, proof.order, layout[1], True, False)[:2]
    proof.kernel = sampled_kernel.expand
    proof.allocate = stack
    proof.problem = data, cols, stabs, stabcols, span, layout
    proof.trios = proof.triple and proof.run.dual is not None
    proof.mode = 1000000 + 1000 * max(6, rows.shape[1] - 1) + 300 + 100000 * int(proof.triple)
    proof.mode += (2147 if proof.trios else 2137 if proof.run.crossed else 4199) * 10000000000
    proof.learning = 2
    install(proof, offers, sources, 2, 8192)
    if proof.bound and proof.prefix == proof.initial_header:
        proof.prefix = b""


def regular(proof):
    run = proof.run
    return (
        run.dual is not None
        and not run.expanded
        and proof.step == 2
        and proof.triple
        and len(proof.problem[0][2]) <= 8
        and run.size <= 1024
        and run.size - 2 * run.fac[1][2] > 6
        and all(np.all(rows[:, 0] == 6) and np.all(cols[:, 0] == 3) for rows, cols in run.adj)
    )


def probe(proof, order, vote):
    other = type(proof)(proof.run, proof.side, proof.syms, order=order)
    attach(other)
    if vote:
        enable(other)
    state = stack(len(order), len(other.problem[0][0]), len(other.problem[2]), 16)
    volume = 0
    for turn in range(10):
        size, status = other.kernel(16, proof.run.buf, *other.problem, state, 90000, other.mode)
        volume += size
        if status:
            if status == 1 and other.problem[-1][5][0][0] >= 1024:
                return volume, other
            break
    return 0, None


def reorder(proof, target):
    data, cols, stabs, stabcols = proof.problem[:4]
    votes = proof.problem[-1][5][0]
    roots = data[2]
    original = proof.order
    screen = (
        len(roots) == 2
        and proof.target == 16
        and target == 18
        and proof.volume < 1500000
        and proof.run.ctx.elapsed() < 0.25
        and proof.run.upper > 22
    )
    if screen:
        swapped = roots[::-1].copy()
        distance = distances(stabs, stabcols, np.r_[swapped, original], 3)
        distance[swapped] = np.arange(len(swapped)) - len(swapped)
        seed = np.argsort(distance, kind="stable").astype(np.int32)
        size, trial = probe(proof, seed, True)
        if trial is not None and size < 0.97 * proof.volume:
            roots = swapped
            original = seed
            votes = trial.problem[-1][5][0]
    order = arrange(stabs, stabcols, original, roots, votes, 6, 0.1)
    if target > 18 or screen:
        _, other = probe(proof, order, False)
        if other is None:
            return False
    else:
        other = type(proof)(proof.run, proof.side, proof.syms, order=order)
        attach(other)
    proof.problem = other.problem
    proof.prefix = other.prefix
    proof.order = order
    return target <= 18 and not screen


def switch(proof, target):
    if proof.learning == 2:
        votes = proof.problem[-1][5][0]
        if len(votes) > 2 and votes[0] >= 1024 and reorder(proof, target):
            return
        if votes[0] >= 1024:
            train(proof, 4, 0.3)
        if proof.trios:
            proof.mode = proof.mode % 10000000000 + 12137 * 10000000000
        proof.learning = 0
        if regular(proof) and len(proof.problem[6][1]) <= 256:
            deg3_w6_kernel.install(proof)
    elif proof.run.crossed:
        if proof.bound >= 15 or proof.run.ctx.elapsed() >= 1.0:
            attach(proof)
    elif proof.triple and len(proof.problem[0][2]) <= 8:
        projected = proof.volume * max(4.0, proof.growth) ** ((target + proof.step - proof.bound) // proof.step)
        if target >= 18 or (target == 16 and (regular(proof) or (projected < 740000 and proof.previous))):
            attach(proof)
            if regular(proof):
                enable(proof)
    elif proof.bound >= 16 or proof.run.ctx.elapsed() >= 0.099:
        attach(proof)
