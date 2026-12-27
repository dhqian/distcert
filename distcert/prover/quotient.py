"""Logical strings for classproof on codes with a symmetry of order three. generate() computes cheapest paths on the
quotient of the check graph of strings.pair_edges by the symmetry and lifts them to strings on the qubits; each string
stands for itself and its two images, and fit() computes packing weights shared by the three images."""

import numpy as np
from numba import njit
from .strings import improve
from . import reweight


@njit(cache=True)
def generate(rows, cols, ptr, edges, images, cycles, amount, rate, counts):
    boundary = len(rows)
    shift = np.empty(boundary, np.int32)
    reps = np.empty(boundary, np.int32)
    for row in range(boundary):
        rotation = 0
        for step in (1, 2):
            if cycles[step, row] < cycles[rotation, row]:
                rotation = step
        shift[row] = rotation
        reps[row] = cycles[rotation, row]
    roots = np.flatnonzero((images[0] <= images[1]) & (images[0] <= images[2]))
    distance = np.empty(boundary + 1)
    pred = np.empty((boundary, 4), np.int32)
    queue = np.empty(boundary + 2, np.int32)
    queued = np.zeros(boundary + 1, np.uint8)
    price = np.empty(len(cols))
    lookup = np.exp(-np.minimum(24.0, np.arange(257) * rate))
    pool = np.zeros((amount, len(cols)), np.uint8)
    for index in range(amount):
        top = counts.max()
        for bit in range(len(cols)):
            price[bit] = lookup[min(256, top - counts[bit])]
        distance.fill(1.0e30)
        distance[boundary] = 0.0
        queue[0] = boundary
        begin = 0
        end = 1
        while begin != end:
            row = queue[begin]
            queued[row] = 0
            begin += 1
            if begin == len(queue):
                begin = 0
            for offset in range(ptr[row], ptr[row + 1]):
                other = edges[offset, 0]
                point = edges[offset, 1]
                second = edges[offset, 2]
                dest = reps[other]
                value = distance[row] + price[point] + price[second]
                if value < distance[dest]:
                    distance[dest] = value
                    pred[dest, 0] = row
                    pred[dest, 1] = point
                    pred[dest, 2] = second
                    pred[dest, 3] = shift[other]
                    if not queued[dest]:
                        queued[dest] = 1
                        queue[end] = dest
                        end += 1
                        if end == len(queue):
                            end = 0
        best = 1.0e29
        leader = -1
        for bit in roots:
            value = price[bit]
            for row in cols[bit]:
                if row < 0:
                    break
                value += distance[reps[row]]
            if value < best:
                leader = bit
                best = value
        if leader < 0:
            return pool[:0]
        mask = pool[index]
        mask[leader] = 1
        for row in cols[leader]:
            if row < 0:
                break
            current = reps[row]
            phase = 3 - shift[row]
            while current != boundary:
                phase = (phase + pred[current, 3]) % 3
                mask[images[phase, pred[current, 1]]] ^= 1
                mask[images[phase, pred[current, 2]]] ^= 1
                current = pred[current, 0]
        improve(rows, cols, mask, price)
        for bit in range(len(mask)):
            if mask[bit]:
                for phase in range(3):
                    counts[images[phase, bit]] += 1
    return pool


@njit(cache=True)
def incidence(pool, images):
    ptr = np.zeros(len(pool) + 1, np.uint32)
    sites = np.empty(3 * int(pool.sum()), np.uint32)
    length = 0
    for index in range(len(pool)):
        for bit in range(len(images[0])):
            if pool[index, bit]:
                rep = min(bit, images[1, bit], images[2, bit])
                for repeat in range(3 if images[1, bit] == bit else 1):
                    sites[length] = rep
                    length += 1
        ptr[index + 1] = length
    return ptr, sites[:length]


def fit(pool, images, goal, steps=130):
    ptr, sites = incidence(pool, images)
    base = goal / 3
    initial = np.full(len(pool), (base + 0.03) / len(pool))
    weights, ratio, turn = reweight.fit(ptr, sites, pool.shape[1], base, steps, 1.6, initial, 0, 1.0)
    return weights, 3 * ratio, turn


def warmup(rows, cols, ptr, edges):
    images = np.tile(np.arange(len(cols)), (3, 1))
    cycles = np.tile(np.arange(len(rows)), (3, 1))
    generate(rows, cols, ptr, edges, images, cycles, 1, 0.3, np.zeros(len(cols), np.int32))
    fit(np.ones((1, len(cols)), np.uint8), images, 1, 2)
