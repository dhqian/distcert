"""Extra checks that extend each check across its qubits, and packings that use them.

distances gives the distance, through shared checks, of every minimum-degree qubit from the first such qubit of its
connected part in the given order; flux spreads weights from the root qubits instead. tables builds at most one extra
check per check: the sum of the check and, at each of its qubits (only those of minimum degree when no guide is given)
except the one nearest the start, the neighbouring check that lies farthest out; it also computes the overlaps of the
extra checks with the checks. narrow_pack and finish close a node by packing the odd checks together with one odd
extra check, after branching on the few qubits where they overlap.
"""

import numpy as np
from numba.extending import register_jitable
from numba import njit
from .witness_algebra import ctz


@njit(cache=True, no_cfunc_wrapper=True)
def distances(rows, cols, order, minimum):
    distance = np.full(len(cols), len(cols), np.int32)
    queue = np.empty_like(distance)
    maximum = 0
    for start in order:
        if distance[start] < len(cols) or cols[start, 0] != minimum:
            continue
        queue[0] = start
        distance[start] = 0
        head = 0
        end = 1
        while head < end:
            col = queue[head]
            head += 1
            for idx in range(1, cols[col, 0] + 1):
                row = cols[col, idx]
                for pos in range(1, rows[row, 0] + 1):
                    other = rows[row, pos]
                    if cols[other, 0] == minimum and distance[other] == len(cols):
                        distance[other] = distance[col] + 1
                        maximum = max(maximum, distance[other])
                        queue[end] = other
                        end += 1
    distance[distance == len(cols)] = maximum + 1
    return distance


@njit(cache=True, no_cfunc_wrapper=True)
def flux(rows, cols, roots, orbit):
    chance = np.zeros(len(cols), np.float64)
    influence = np.zeros(len(rows), np.float64)
    mass = np.zeros(len(cols), np.float64)
    total = np.zeros(len(rows), np.float64)
    for idx in range(min(len(roots), 10)):
        mass[:] = 0.0
        mass[roots[idx]] = 0.5**idx
        for step in range(6):
            for row in range(len(rows)):
                value = 0.0
                for pos in range(1, rows[row, 0] + 1):
                    value += mass[rows[row, pos]]
                total[row] = value
                influence[row] += value
            chance += mass
            for col in range(len(cols)):
                if orbit[col] < idx:
                    continue
                value = 0.0
                for pos in range(1, cols[col, 0] + 1):
                    value += total[cols[col, pos]]
                mass[col] = value * (0.07 if cols[col, 0] == 3 else 0.049)
    return chance, influence


@njit(cache=True, no_cfunc_wrapper=True)
def tables(rows, cols, order, edge, omit, priority, guide=None):
    degree = cols[:, 0].min()
    size = len(rows)
    if guide is None:
        distance = distances(rows, cols, order, degree)
        rank = np.empty(size, np.int32)
        score = np.zeros(size, np.int32)
        for row in range(size):
            nearest = len(cols)
            for pos in range(1, rows[row, 0] + 1):
                col = rows[row, pos]
                nearest = min(nearest, distance[col])
                score[row] += distance[col]
            rank[row] = nearest
        sequence = np.argsort(rank, kind="mergesort")
    else:
        chance, influence = guide
        sequence = np.argsort(-influence)
    table = np.zeros((size, rows.shape[1] + 1), np.int32)
    offers = np.zeros((size, 2), np.int32)
    left = 4 * size
    used = 0
    for row in sequence:
        count = 1
        table[used, 1] = row
        inward = -1
        for pos in range(1, rows[row, 0] + 1):
            col = rows[row, pos]
            if guide is not None:
                if inward < 0 or chance[col] > chance[inward]:
                    inward = col
            elif distance[col] == rank[row] and (inward < 0 or (not priority and col < inward)):
                inward = col
        for pos in range(1, rows[row, 0] + 1):
            col = rows[row, pos]
            if (omit and col == inward) or (guide is None and cols[col, 0] != degree):
                continue
            best = -1.0e30
            table[used, count + 1] = -1
            for idx in range(1, cols[col, 0] + 1):
                other = cols[col, idx]
                value = score[other] if guide is None else -influence[other]
                if other != row and value > best:
                    best = value
                    table[used, count + 1] = other
            if table[used, count + 1] >= 0:
                for prev in range(1, count + 1):
                    if table[used, prev] == table[used, count + 1]:
                        break
                else:
                    count += 1
        if count <= 1 or count > left:
            continue
        left -= count
        offers[row, 0] = 1
        offers[row, 1] = used
        table[used, 0] = count
        used += 1
    overlap = np.zeros((used, size), np.uint16)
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
        for pos in range(count):
            col = touched[pos]
            if marks[col]:
                for idx in range(1, cols[col, 0] + 1):
                    overlap[extra, cols[col, idx]] |= edge[col, idx]
    return offers, table[:used], overlap


@register_jitable(cache=True, no_cfunc_wrapper=True)
def narrow_pack(active, count, rows, location, taken, joint, stored, branch, depth, shells, limit):
    offers, sources, overlap = shells
    width = 0
    for idx in range(count):
        row = active[idx]
        stored[depth, idx] = row
        mask = np.uint64(0)
        for pos in range(idx):
            mask |= np.uint64(joint[row, active[pos]])
        mask &= np.uint64(taken[row])
        while mask:
            col = rows[row, ctz(mask) + 1]
            for prev in range(width):
                if branch[depth, prev] == col:
                    break
            else:
                if width == limit:
                    return -1
                branch[depth, width] = col
                width += 1
            mask &= mask - np.uint64(1)
    best = limit + 1
    for idx in range(count):
        center = active[idx]
        for offer in range(1, offers[center, 0] + 1):
            extra = offers[center, offer]
            odd = False
            for pos in range(1, sources[extra, 0] + 1):
                odd ^= location[sources[extra, pos]] >= 0
            if not odd:
                continue
            total = width
            for pos in range(count):
                row = active[pos]
                mask = np.uint64(overlap[extra, row] & taken[row])
                while mask:
                    col = rows[row, ctz(mask) + 1]
                    for prev in range(width):
                        if branch[depth, prev] == col:
                            break
                    else:
                        branch[depth, total + 8] = col
                        total += 1
                        if total >= best:
                            break
                    mask &= mask - np.uint64(1)
                if total >= best:
                    break
            if total < best:
                best = total
                stored[depth, count] = len(rows) + extra
                for pos in range(width, best):
                    branch[depth, pos] = branch[depth, pos + 8]
                if best == width:
                    return best
    return best if best <= limit else -1


@register_jitable(cache=True, no_cfunc_wrapper=True)
def finish(active, count, rows, location, taken, joint, stored, branch, depth, shells):
    offers, sources, overlap = shells
    for idx in range(count):
        row = active[idx]
        for earlier in range(idx):
            if joint[row, active[earlier]] & taken[row]:
                return -1
        stored[depth, idx] = row
    narrow = -1
    for idx in range(count):
        center = active[idx]
        if not offers[center, 0]:
            continue
        extra = offers[center, 1]
        collision = -1
        for pos in range(count):
            row = active[pos]
            shared = np.uint64(overlap[extra, row] & taken[row])
            if shared:
                if narrow >= 0 or collision >= 0 or shared & (shared - np.uint64(1)):
                    break
                collision = rows[row, ctz(shared) + 1]
        else:
            odd = False
            for pos in range(1, sources[extra, 0] + 1):
                odd ^= location[sources[extra, pos]] >= 0
            if odd:
                stored[depth, count] = len(rows) + extra
                if collision < 0:
                    return 0
                branch[depth, 0] = collision
                narrow = 1
    return narrow
