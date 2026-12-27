"""Extra checks learned from the packings of orbit_graph, for codes of at most 1024 qubits. observe() records, for
each check chosen by a packing, the occupied qubits and the odd checks of the node; generate() samples sums of a check
and one other check through each of its qubits (all but possibly one) and keeps for every check the sums that would
have been odd and disjoint from the most recorded packings, to be declared as extra checks. extend() adds these sums
to a packing when they are odd at the node and disjoint from it."""

import numpy as np
from numba import njit
from .deg4_pairs.quad import popcount, low
from ..common.registers import fetch, hit, commit, join
from .orbit_pack import bit, SMALL


def allocate(count=0):
    return (np.zeros(count, np.int32), np.zeros((count, 256, 16), np.uint64), np.zeros((count, 256, 16), np.uint64))


@njit(cache=True)
def generate(rows, cols, base, quota, draw, samples):
    counts, loads, marks = samples
    masks = np.zeros((len(base) + quota * len(rows), 16), np.uint64)
    masks[: len(base)] = base
    defs = np.zeros((quota * len(rows), rows.shape[1] + 1), np.int32)
    scores = np.empty(draw, np.int32)
    refs = np.empty((draw, rows.shape[1] + 1), np.int32)
    pool = np.zeros((draw, 16), np.uint64)
    pool_size = min(80, draw)
    choices = np.zeros(pool_size, np.int32)
    counts_by_score = np.zeros(257, np.int32)
    covers = np.zeros((draw, 4), np.uint64)
    done = np.zeros(4, np.uint64)
    occupied = np.zeros((1024, 4), np.uint64)
    toggled = np.zeros((1024, 4), np.uint64)
    valid = np.zeros(4, np.uint64)
    random = np.uint64(905318749)
    for center in range(len(rows)):
        width = rows[center, 0]
        total = min(counts[center], loads.shape[1])
        covers.fill(0)
        counts_by_score.fill(0)
        occupied.fill(0)
        toggled.fill(0)
        valid.fill(0)
        for case in range(total):
            flag = bit(case)
            chunk = case >> 6
            valid[chunk] |= flag
            for word in range(16):
                mask = loads[center, case, word]
                while mask:
                    occupied[word * 64 + low(mask), chunk] |= flag
                    mask &= mask - np.uint64(1)
                mask = marks[center, case, word]
                while mask:
                    toggled[word * 64 + low(mask), chunk] |= flag
                    mask &= mask - np.uint64(1)
        for sample in range(draw):
            pool[sample, :] = base[center, :]
            for chunk in range(4):
                covers[sample, chunk] = valid[chunk]
            size = 1
            refs[sample, 1] = center
            skip = 1 + sample % width if sample % 3 else -1
            for pos in range(1, width + 1):
                if pos == skip:
                    continue
                point = rows[center, pos]
                random = random * np.uint64(6364136223846793005) + np.uint64(1)
                edge = 1 + int(np.int64(random >> np.uint64(32)) % (cols[point, 0] - 1))
                via = cols[point, edge]
                if via == center:
                    via = cols[point, cols[point, 0]]
                size += 1
                refs[sample, size] = via
                for chunk in range(4):
                    covers[sample, chunk] ^= toggled[via, chunk]
                for word in range(16):
                    pool[sample, word] ^= base[via, word]
            refs[sample, 0] = size
            for word in range(16):
                mask = pool[sample, word]
                while mask:
                    point = word * 64 + low(mask)
                    for chunk in range(4):
                        covers[sample, chunk] &= ~occupied[point, chunk]
                    mask &= mask - np.uint64(1)
            scores[sample] = 0
            for chunk in range(4):
                scores[sample] += popcount(covers[sample, chunk])
            counts_by_score[scores[sample]] += 1
        picked = 0
        for threshold in range(256, -1, -1):
            count = counts_by_score[threshold]
            counts_by_score[threshold] = picked
            picked += count
        for sample in range(draw):
            rank = counts_by_score[scores[sample]]
            if rank < pool_size:
                choices[rank] = sample
                counts_by_score[scores[sample]] += 1
            scores[sample] *= 2
        done.fill(0)
        for dest in range(quota):
            best = -1000000000
            winner = 0
            for sample in choices:
                weight = scores[sample]
                for word in range(4):
                    weight += 50 * popcount(covers[sample, word] & ~done[word])
                if weight > best:
                    winner = sample
                    best = weight
            idx = center * quota + dest
            defs[idx] = refs[winner]
            masks[len(base) + idx, :] = pool[winner, :]
            for word in range(4):
                done[word] |= covers[winner, word]
            for sample in choices:
                same = 0
                for word in range(16):
                    same += popcount(pool[sample, word] & pool[winner, word])
                scores[sample] -= 3 * same
            scores[winner] = -100000000
    return masks, defs


@njit(_nrt=False)
def observe(simple, chosen, num, odd, taken, samples):
    counts, loads, marks = samples
    for index in range(simple):
        center = chosen[index]
        seen = counts[center] + 1
        counts[center] = seen
        offset = seen - 1
        if seen > loads.shape[1]:
            offset = (seen * 214013 + 2531011 + center * 1113) % 10000019 * seen // 10000019
            if offset >= loads.shape[1]:
                continue
        for word in range(16):
            loads[center, offset, word] = taken[word]
            marks[center, offset, word] = 0
        for off in range(num):
            key = odd[off]
            marks[center, offset, key >> 6] |= bit(key)


@njit(_nrt=False)
def extend(budget, count, simple, chosen, where, taken, free, base, defs):
    quota = len(defs) // len(where)
    start = len(base) - len(defs)
    used = fetch(taken, 0, SMALL)
    live = fetch(free, 0, SMALL)
    for turn in range(simple):
        row = chosen[turn]
        for offset in range(quota):
            idx = row * quota + offset
            label = start + idx
            candidate = fetch(base, label, SMALL)
            if hit(used, candidate):
                continue
            valid = True
            for edge in range(2, defs[idx, 0] + 1):
                valid ^= where[defs[idx, edge]] >= 0
            if valid:
                chosen[count] = label
                count += 1
                if count > budget:
                    return count
                used = join(used, candidate, live)
                commit(used, taken)
    return count
