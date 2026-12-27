"""Proof and witness search for dense codes.

eligible accepts codes with at most 30000 Tanner-graph edges, mean qubit degree at least 8 in both check matrices
and mean row weight at least 14. solve proves both sectors level by level with engine.Search and, for codes with an
X-Z duality, interleaves witness searches; join looks for light sums of four systematic kernel vectors by grouping
pairs of them on a few pivot coordinates. copies.replay also uses Search for the local code of one copy.
"""

import numpy as np
from .. import collisions
from numba import njit
from .algebra import popcount, bit, Basis, order_for
from ..witness_algebra import forward
from .engine import Search


@njit(cache=True, no_cfunc_wrapper=True)
def join(state, bits, upper, work):
    basis, labels, free, pivots = state
    dim, width = basis.shape
    if bits < 0:
        bits = -bits
        signature = np.zeros(dim, np.int32)
        needed = bits
        for col in range(len(pivots) - 1, -1, -1):
            count = 0
            for row in range(dim):
                count += int(bool(basis[row, col >> 6] & bit(col)))
            if 4 * min(count, dim - count) < dim:
                continue
            for row in range(dim):
                signature[row] = 2 * signature[row] + int(bool(basis[row, col >> 6] & bit(col)))
            needed -= 1
            if not needed:
                break
        if needed:
            return np.empty(0, np.int32)
    else:
        signature = (basis[:, 0] & np.uint64((1 << bits) - 1)).astype(np.int32)
    offsets = np.zeros((1 << bits) + 1, np.int32)
    for row in range(dim):
        for other in range(row):
            offsets[signature[row] ^ signature[other]] += 1
    total = 0
    peak = 0
    for key in range(len(offsets)):
        peak = max(peak, offsets[key])
        total += offsets[key]
        offsets[key] = total
    large = np.empty(total, np.uint32)
    small = np.empty(total, np.uint32)
    for row in range(dim - 1, -1, -1):
        for other in range(row):
            key = signature[row] ^ signature[other]
            offsets[key] -= 1
            pos = offsets[key]
            large[pos], small[pos] = row, other
    best = upper
    first = second = -1
    table = np.empty((peak, width + 1), np.uint64)
    keys = np.empty(peak, np.uint64)
    for key in range(len(offsets) - 1):
        start, stop = np.uint32(offsets[key]), np.uint32(offsets[key + 1])
        for loc in range(stop - start):
            pos = start + loc
            row, other = large[pos], small[pos]
            if width == 5:
                word0 = basis[row, 0] ^ basis[other, 0]
                word1 = basis[row, 1] ^ basis[other, 1]
                word2 = basis[row, 2] ^ basis[other, 2]
                word3 = basis[row, 3] ^ basis[other, 3]
                word4 = basis[row, 4] ^ basis[other, 4]
                tag = labels[row] ^ labels[other]
                table[loc, 0], table[loc, 1] = word0, word1
                table[loc, 2], table[loc, 3] = word2, word3
                table[loc, 4], table[loc, 5] = word4, tag
                for prev in range(loc):
                    if large[start + prev] >= other:
                        break
                    weight = 4 + popcount(word0 ^ table[prev, 0]) + popcount(word1 ^ table[prev, 1])
                    weight += (
                        popcount(word2 ^ table[prev, 2])
                        + popcount(word3 ^ table[prev, 3])
                        + popcount(word4 ^ table[prev, 4])
                    )
                    if weight < best and tag != table[prev, 5]:
                        first, second, best = np.int64(pos), np.int64(start + prev), weight
                    work -= 1
                if work < 0:
                    break
                continue
            keys[loc] = labels[row] ^ labels[other]
            for idx in range(width):
                table[loc, idx] = basis[row, idx] ^ basis[other, idx]
            for prev in range(loc):
                if large[start + prev] >= other:
                    break
                work -= 1
                weight = 3 if free[small[start + prev]] < 0 else 4
                if width == 4:
                    for idx in range(4):
                        weight += popcount(table[loc, idx] ^ table[prev, idx])
                else:
                    for idx in range(width):
                        weight += popcount(table[loc, idx] ^ table[prev, idx])
                if weight < best and keys[prev] != keys[loc]:
                    first, second, best = np.int64(pos), np.int64(start + prev), weight
            if work < 0:
                break
        if work < 0:
            break
    if first < 0:
        return np.empty(0, np.int32)
    answer = np.empty(best, np.int32)
    top, high = large[first], small[first]
    low, last = large[second], small[second]
    answer[0], answer[1] = free[top], free[high]
    answer[2] = free[low]
    count = 3
    if free[last] >= 0:
        answer[3] = free[last]
        count = 4
    for col in range(len(pivots)):
        idx = col >> 6
        if (basis[top, idx] ^ basis[high, idx] ^ basis[low, idx] ^ basis[last, idx]) & bit(col):
            answer[count] = pivots[col]
            count += 1
    return answer


def search(run, mode):
    order = np.argsort(mode * run.degrees[0].astype(np.int32) + run.rng.random(run.size)).astype(np.int32)
    kernel = forward(run.adj[0][0], run.fac[1][3], order)
    if len(kernel[0]) <= 512:
        run.submit(0, join(kernel, 11, int(run.upper), 5000000))


def eligible(run):
    return (
        not run.expanded
        and run.edges <= 30000
        and all(degree.mean() >= 8 for degree in run.degrees)
        and all(rows[:, 0].mean() >= 14 for rows, cols in run.adj)
    )


def warmup(ctx):
    left, right = ctx.toy_codes()["toric3"]
    groups = [[idx] for idx in range(left.shape[1])]
    tree = Search(right, left, Basis(left), [], groups, order_mode=6)
    order_for(right, groups, 7)
    list(tree.level(3))
    state = (
        np.zeros((4, 1), np.uint64),
        np.zeros(4, np.uint64),
        np.arange(4, dtype=np.int32),
        np.arange(4, dtype=np.int32),
    )
    join(state, 8, 5, 10000)


def solve(run, hx, hz):
    ctx = run.ctx
    dual = run.dual is not None
    bucketed = collisions.eligible(run)
    trees = {}
    for proof, check, stab in zip(run.proofs, (hz, hx), (hx, hz)):
        if proof.state is not None:
            ctx.proof(proof.name, b"\x03")
            proof.state = None
        roots, orbit = proof.problem[0][2:4]
        groups = [np.flatnonzero(orbit == idx) for idx in range(len(roots))]
        if dual:
            tree = Search(
                check,
                stab,
                Basis(stab),
                proof.syms,
                groups,
                slope=0.40,
                dynamic=-16,
                denom=5,
                grow=3,
                limit=22,
                capacity=2 << 20 if bucketed else 131072,
            )
            if tree.data.checks.shape[1] <= 16:
                # empirical settings of the packing search: iteration counts, numbers of cuts and offsets
                tree.options[5:11] = [8, 18, 2, 45, 4, 2]
        elif len(groups) == run.size and check.sum(0).max() <= 16:
            tree = Search(check, stab, Basis(stab), proof.syms, groups, order_mode=7, slope=0.45, grow=3, denom=4)
            tree.options[5:11] = [9, 14, 0, 55, 6, 1]
            tree.options[12:19] = [22, 12, 90, 3, 5, 70, 40]
        else:
            tree = Search(check, stab, Basis(stab), proof.syms, groups, order_mode=6, grow=3, denom=4)
        trees[proof.side] = tree
        ctx.proof(proof.name, tree.header)
    spent = 0.0
    probe = 0
    next_sample = 0.115 if bucketed else 0.16
    while ctx.time_left() > 0:
        proof = min(run.proofs, key=lambda item: item.bound)
        if proof.bound >= run.upper:
            return
        target = min(run.upper - 1, proof.bound or 7)
        if proof.step == 2:
            target -= target & 1
        tree = trees[proof.side]
        for chunk in tree.level(target):
            if tree.witness is not None:
                run.submit(proof.side, tree.witness)
            ctx.proof(proof.name, chunk)
            if ctx.time_left() <= 0:
                return
            now = ctx.elapsed()
            if dual and now >= next_sample and run.upper**2 > 2 * run.size:
                if bucketed:
                    allowance = (
                        0.12 * min(2.0, now) + 0.052 * min(8.0, max(0.0, now - 2.0)) + 0.36 * max(0.0, now - 10.0)
                    )
                    for turn in range(10):
                        if spent >= allowance or ctx.time_left() <= 0:
                            break
                        search(run, (1, 0, 1, -1, 0)[probe % 5])
                        probe += 1
                        end = ctx.elapsed()
                        spent += end - now
                        now = end
                    next_sample = now + 0.002
                else:
                    run.search(2500000)
                    next_sample = ctx.elapsed() + (0.14 if now < 3 else 0.08)
        if tree.witness is None:
            proof.bound = target + proof.step
        elif target <= 1:
            return
