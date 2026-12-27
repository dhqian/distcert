"""Cost tables and the choice of the odd check to branch on, for the odd_extra_kernel.

tables computes, for every extra check and every check, the qubits of the check that lie in a second check meeting the
extra check at another qubit (hazard), and for every pair of checks the number of paths check-qubit-check-qubit-check
between them, counted separately for each position of the first qubit (paths). endpoints records such paths through
qubits of degree three as bits indexed by the positions of the first and the last qubit. pick scores every odd check
by its free qubits, their contacts with the other odd checks and the extra checks that stay usable, and returns the
cheapest.
"""

import numpy as np
from numba.extending import register_jitable
from numba import njit
from .witness_algebra import bit, ctz, popcount


@njit(cache=True, no_cfunc_wrapper=True)
def endpoints(rows, cols, edge, shift):
    paths = np.zeros((len(rows), len(rows)), np.uint64)
    for row in range(len(rows)):
        for pos in range(1 + shift, rows[row, 0] + 1):
            col = rows[row, pos]
            if cols[col, 0] != 3:
                continue
            for idx in range(1, 4):
                other = cols[col, idx]
                if other == row:
                    continue
                for step in range(1, rows[other, 0] + 1):
                    point = rows[other, step]
                    if point == col or cols[point, 0] != 3:
                        continue
                    for slot in range(1, 4):
                        dest = cols[point, slot]
                        if dest != row and dest != other:
                            end = np.int64(ctz(edge[point, slot])) - shift
                            if end >= 0:
                                paths[row, dest] |= bit(8 * (pos - 1 - shift) + end)
    return paths


@njit(cache=True, no_cfunc_wrapper=True)
def tables(rows, cols, joint, edge, overlap):
    hazard = np.zeros((len(overlap), len(rows)), np.uint16)
    paths = np.zeros((len(rows), len(rows)), np.uint64)
    for extra in range(len(overlap)):
        for other in range(len(rows)):
            if not overlap[extra, other]:
                continue
            for idx in range(1, rows[other, 0] + 1):
                col = rows[other, idx]
                if overlap[extra, other] & ~bit(idx - 1):
                    for slot in range(1, cols[col, 0] + 1):
                        row = cols[col, slot]
                        if other != row:
                            hazard[extra, row] |= edge[col, slot]
    for row in range(len(rows)):
        for pos in range(1, rows[row, 0] + 1):
            col = rows[row, pos]
            for idx in range(1, cols[col, 0] + 1):
                other = cols[col, idx]
                if other == row:
                    continue
                for step in range(1, rows[other, 0] + 1):
                    point = rows[other, step]
                    if point == col:
                        continue
                    for slot in range(1, cols[point, 0] + 1):
                        dest = cols[point, slot]
                        if dest != row and dest != other:
                            paths[row, dest] += bit(6 * (pos - 1))
    return hazard, paths


@register_jitable(cache=True, no_cfunc_wrapper=True)
def pick(active, count, taken, discount, joint, shells, config, store):
    offers, sources, overlap, remote, slack, samples, pairs = shells
    hazard, paths, params = config
    shift = params[8]
    size = 0
    for idx in range(count):
        center = active[idx]
        for pos in range(1, offers[center, 0] + 1):
            extra = offers[center, pos]
            except_row = -1
            for prev in range(count):
                row = active[prev]
                if overlap[extra, row] & taken[row]:
                    if except_row >= 0:
                        break
                    except_row = row
            else:
                if size < 16:
                    store[-1, size] = extra
                    store[-1, size + 16] = except_row
                    size += 1
    best = 1 << 30
    winner = active[0]
    for idx in range(count):
        row = active[idx]
        free = np.uint64(taken[row] & ~discount[row])
        light = np.uint64(pairs[-1, row])
        direct = np.uint64(0)
        near = np.uint64(0)
        total = np.uint64(0)
        repeated = np.uint64(0)
        for pos in range(count):
            other = active[pos]
            direct |= np.uint64(joint[row, other])
            near |= np.uint64(pairs[row, other])
            if shift < 0:
                total += paths[row, other]
            else:
                live = paths[row, other] & (np.uint64(taken[other] >> shift) * np.uint64(0x0101010101010101))
                repeated |= total & live
                total |= live
        points = free & light
        cost = np.int64(16 * popcount(points) + params[0] * popcount(free & ~light))
        cost += np.int64(params[1] * popcount(points & direct) + params[2] * popcount(points & near))
        cost += np.int64(params[3] * popcount(free & ~light & near))
        if cost >= best:
            continue
        once = np.uint64(0)
        twice = np.uint64(0)
        for pos in range(size):
            other = store[-1, pos + 16]
            extra = store[-1, pos]
            if (other < 0 or other == row) and sources[extra, 1] != row:
                safe = ~np.uint64(hazard[extra, row])
                twice |= once & safe
                once |= safe
        points &= ~direct
        cost += np.int64(params[4] * popcount(points & ~once) + params[5] * popcount(points & ~twice))
        if params[6]:
            points &= near
            while points:
                slot = ctz(points)
                points &= points - np.uint64(1)
                if shift < 0:
                    cost += params[6] * np.int64((total >> (6 * slot)) & np.uint64(63))
                elif slot >= shift:
                    offset = 8 * (slot - shift)
                    hits = popcount((total >> offset) & np.uint64(255)) + popcount(
                        (repeated >> offset) & np.uint64(255)
                    )
                    cost += params[6] * np.int64(hits)
        if cost < best:
            best = cost
            winner = row
    return winner
