"""Extra checks and kernel settings for codes whose qubits have degree 3 or one higher degree.

eligible tests the family: every check has the same weight and meets exactly three qubits of the higher degree, and the
code has a duality and symmetries. build forms extra checks, each the sum of a check at a higher-degree root qubit and,
for each of its other qubits in later orbits, one more check at that qubit; it adds the extra checks that dictionary
selects from sampled nodes. install declares them in the certificate header, computes their overlaps with the checks
(edges) and the pricing tables (branch_cost, extra_check_index), and switches the proof to the odd_extra_kernel; advance
and reprice change the kernel and its parameters between levels.
"""

import numpy as np
from . import learn
from . import branch_cost
from . import extra_check_index
from . import odd_extra_kernel
from numba import njit
from .trees import stack
from .dictionary import gather, mapped, transpose, choose


def eligible(run, side, rows, cols, syms):
    if (
        run.dual is None
        or run.expanded
        or not run.even[side]
        or not len(syms)
        or rows.shape[1] > 11
        or len(rows) > 3000
        or len(cols) >= 32768
    ):
        return False
    degree = cols[:, 0]
    if degree.min() != 3 or not 5 <= degree.max() <= 9 or np.ptp(rows[:, 0]):
        return False
    return (
        np.all((degree == 3) | (degree == degree.max()))
        and np.all((degree[rows[:, 1:]] > 3).sum(axis=1) == 3)
        and np.array_equal(degree, run.full[1 - side][1][:, 0])
    )


@njit(cache=True, no_cfunc_wrapper=True)
def edges(rows, cols, edge, sources, roots, orbit):
    size = len(sources)
    overlap = np.zeros((size, len(rows)), np.uint16)
    remote = np.zeros((size, size), np.uint16)
    seen = np.zeros(len(cols), np.uint8)
    touched = np.empty(len(cols), np.int32)
    marks = np.full(len(cols), -1, np.int32)
    links = np.full(len(cols), -1, np.int32)
    owner = np.empty(size * rows.shape[1] * sources.shape[1], np.int32)
    previous = np.empty_like(owner)
    steps = 0
    for extra in range(size):
        total = 0
        for pos in range(1, sources[extra, 0] + 1):
            row = sources[extra, pos]
            for idx in range(1, rows[row, 0] + 1):
                col = rows[row, idx]
                if marks[col] != extra:
                    marks[col] = extra
                    touched[total] = col
                    total += 1
                    seen[col] = 0
                seen[col] ^= 1
        for pos in range(total):
            col = touched[pos]
            if not seen[col]:
                continue
            for idx in range(1, cols[col, 0] + 1):
                overlap[extra, cols[col, idx]] |= edge[col, idx]
            threshold = orbit[col] + int(roots[orbit[col]] != col)
            ptr = links[col]
            while ptr >= 0:
                other = owner[ptr]
                remote[other, extra] = remote[extra, other] = max(threshold, remote[other, extra])
                ptr = previous[ptr]
            owner[steps] = extra
            previous[steps] = links[col]
            links[col] = steps
            steps += 1
    return overlap, remote


@njit(cache=True, no_cfunc_wrapper=True)
def build(rows, cols, roots, orbit, base, high):
    size = len(rows)
    offers = np.zeros((size, high * rows.shape[1] + 5), np.int32)
    table = np.zeros((size, rows.shape[1] + 1), np.int32)
    left = 4 * size
    used = 0
    for root in range(len(roots)):
        qubit = roots[root]
        level = high if cols[qubit, 0] > 3 else 0
        for trial in range(level):
            for idx in range(1, cols[qubit, 0] + 1):
                center = cols[qubit, idx]
                if used == size:
                    break
                table[used, 1] = center
                count = 1
                for pos in range(1, rows[center, 0] + 1):
                    col = rows[center, pos]
                    if col == qubit or orbit[col] < root:
                        continue
                    skip = (trial + pos * idx + trial // 2 * pos) % (cols[col, 0] - 1)
                    for other in range(1, cols[col, 0] + 1):
                        part = cols[col, other]
                        if part == center:
                            continue
                        if skip:
                            skip -= 1
                            continue
                        for earlier in range(1, count + 1):
                            if table[used, earlier] == part:
                                break
                        else:
                            count += 1
                            table[used, count] = part
                        break
                if 1 < count <= left:
                    offers[center, 0] += 1
                    offers[center, offers[center, 0]] = used
                    table[used, 0] = count
                    left -= count
                    used += 1
    for source in base:
        center = source[1]
        if source[0] <= left and used < size and offers[center, 0] < 4:
            left -= source[0]
            offers[center, 0] += 1
            offers[center, offers[center, 0]] = used
            table[used, : len(source)] = source
            used += 1
    return offers, table[:used]


def install(proof, wide, small=False, extended=False):
    data, cols = proof.problem[:2]
    rows, _, roots, orbit = data[:4]
    joint, edge, suffix = proof.problem[5]
    _, base, _, _, _, samples, pairs = proof.problem[6]
    odd, occupied = transpose(rows, cols, samples)
    if extended:
        pool, benefits = gather(rows, cols, odd, occupied, 6, 25, 1)
        _, selected = choose(len(rows), pool, benefits, base, 6, 0.2)
    else:
        pool, benefits = mapped(rows, cols, odd, occupied, 4)
        _, selected = choose(len(rows), pool, benefits, base, 4, 0.3)
    offers, sources = build(rows, cols, roots, orbit, selected, 0 if wide or extended else 3)
    overlap, remote = edges(rows, cols, edge, sources, roots, orbit)
    proof.prefix = proof.header(proof.order, len(rows), proof.syms, sources)
    proof.kernel = odd_extra_kernel.expand
    params = [4, -12, 2, 2, 5, 1, 8, 15, -1] if wide else [4, -16, 8, 2, 10, 2, 4, 9, -1]
    config = branch_cost.tables(rows, cols, joint, edge, overlap)
    if small:
        bank = extra_check_index.index(rows, cols, roots, orbit, sources, overlap, remote, config[0])
        # empirical settings of the branch cost of the kernel
        params = [4, -16, 0, 2, 6, 2, 12, 31, -1]
        if extended:
            params = [4, -16, 0, 2, 8, 2, 12, 7289, -1]
    else:
        bank = (np.empty((0, 0), np.int32), np.empty((0, 0), np.uint64), np.empty((0, 0), np.uint64))
    config = (*config, bank, np.array(params, np.int64))
    shells = offers, sources, overlap, remote, 2, learn.reservoir(0), pairs
    proof.problem = (*proof.problem[:5], (joint.astype(np.uint16), edge, suffix), shells, config)
    proof.mode = proof.mode % 10000000000 + (14137 if wide else 14199) * 10000000000
    proof.learning = 0
    proof.repriced = extended


def reprice(proof):
    if proof.repriced:
        return
    data, cols, _, _, _, layout, _, config = proof.problem
    hazard, paths, bank, _ = config
    shift = -1
    if proof.periphery:
        shift = max(0, data[0].shape[1] - 8)
        paths = branch_cost.endpoints(data[0], cols, layout[1], shift)
    # empirical settings of the branch cost of the kernel
    params = np.array([4, -16, 0, 2, 6, 2, 12, 9, shift], np.int64)
    proof.problem = (*proof.problem[:-1], (hazard, paths, bank, params))
    proof.repriced = True


def opening(proof):
    rows, _, roots = proof.problem[0][:3]
    deadline = 0.28 if proof.run.upper - proof.bound > 3 * proof.step else 0.135
    return (
        not proof.periphery
        and rows.shape[1] <= 9
        and len(roots) <= 64
        and proof.learning == 1
        and proof.bound == 16
        and proof.volume < 1200000
        and proof.run.ctx.elapsed() < deadline
    )


def advance(proof, target):
    wide = proof.periphery
    if proof.learning == 2:
        install(proof, wide)
    elif target >= (12 if wide else 16):
        data, cols, stabs, stabcols, span, layout = proof.problem
        offers, sources, overlap = layout[-1]
        size = len(sources)
        remote = np.ones((size, size), np.bool_)
        shells = offers, sources, overlap.astype(np.uint32), remote, 2, learn.reservoir(8192), learn.near(data[0], cols)
        proof.problem = data, cols, stabs, stabcols, span, layout[:3], shells
        proof.allocate = stack
        proof.kernel = learn.sampled_kernel.expand
        proof.mode = 1000300 + 1000 * max(6, data[0].shape[1] - 1) + 4199 * 10000000000
        if target == 18 and proof.bound == 16 and not wide and data[0].shape[1] <= 9 and len(data[2]) <= 64:
            extended = proof.run.upper - proof.bound > 3 * proof.step
            sample = 14 if extended else 12
            if extended:
                proof.run.buf = np.empty(524288, np.uint8)
            state = stack(len(cols), len(data[0]), len(stabs), sample)
            proof.kernel(sample, proof.run.buf, *proof.problem, state, 50000, proof.mode)
            install(proof, False, True, extended)
            return
        proof.learning = 2


def warm(proof):
    learn.attach(proof)
    install(proof, False, True, True)
    branch_cost.endpoints(proof.problem[0][0], proof.problem[1], proof.problem[5][1], 0)
    proof.advance(12)
