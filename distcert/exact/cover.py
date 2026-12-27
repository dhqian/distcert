"""Symmetries and dualities of codes whose qubits split into parts, found as deck transformations of a covering.

For each check matrix, parts labels every qubit by the component of minimum-degree or of maximum-degree qubits that
contains it. covering builds the Tanner graph coloured by these labels; when no vertex has two neighbours of the same
colour, a colour-preserving automorphism is determined by the image of a single vertex, and translate extends such an
image along the graph or fails. deck returns the generators found this way and, through exchange, an X<->Z duality
that maps the parts of one check matrix onto those of the other, if one is found.
"""

import igraph as ig
import numpy as np
from numba import njit
from .slices import components


def parts(rows, cols):
    degree = cols[:, 0]
    if degree.min() == degree.max():
        return None
    small, small_sizes = components(rows, cols)
    other = cols.copy()
    other[degree != degree.max(), 0] = cols.shape[1]
    large, large_sizes = components(rows, other)
    if min(len(small_sizes), len(large_sizes)) < 2 or np.any((small < 0) & (large < 0)):
        return None
    return np.where(small >= 0, small, large + len(small_sizes)).astype(np.int32), len(small_sizes), len(large_sizes)


@njit(cache=True, no_cfunc_wrapper=True)
def covering(first, second, first_part, second_part, small, large):
    size = len(first_part)
    total = size + len(first) + len(second)
    width = max(first.shape[1], second.shape[1], 2 * (small + large) + 1)
    graph = np.zeros((total, width), np.int32)
    colors = np.zeros(total, np.int32)
    base = (small + large) ** 2
    for col in range(size):
        colors[col] = first_part[col] * (small + large) + second_part[col]
    offset = size
    for rows, parts in ((first, first_part), (second, second_part)):
        for row in range(len(rows)):
            here = offset + row
            lower = -1
            upper = -1
            for pos in range(1, rows[row, 0] + 1):
                col = rows[row, pos]
                if graph[col, 0] + 1 >= width:
                    return graph, colors, False
                graph[col, 0] += 1
                graph[col, graph[col, 0]] = here
                graph[here, 0] += 1
                graph[here, pos] = col
                if parts[col] < small:
                    lower = parts[col]
                else:
                    upper = parts[col] - small
            if lower < 0 or upper < 0:
                return graph, colors, False
            colors[here] = base + lower * large + upper
        offset += len(rows)
        base += small * large
    for row in range(total):
        for pos in range(2, graph[row, 0] + 1):
            col = graph[row, pos]
            idx = pos
            while idx > 1 and colors[graph[row, idx - 1]] >= colors[col]:
                if colors[graph[row, idx - 1]] == colors[col]:
                    return graph, colors, False
                graph[row, idx] = graph[row, idx - 1]
                idx -= 1
            graph[row, idx] = col
    return graph, colors, True


@njit(cache=True, no_cfunc_wrapper=True)
def translate(graph, colors, image_colors, target, size):
    mapping = np.full(len(graph), -1, np.int32)
    visited = np.zeros(len(graph), np.uint8)
    queue = np.empty(len(graph), np.int32)
    queue[0] = 0
    mapping[0] = target
    visited[target] = 1
    head = 0
    tail = 1
    while head < tail:
        src = queue[head]
        dst = mapping[src]
        head += 1
        if graph[src, 0] != graph[dst, 0] or image_colors[src] != colors[dst]:
            return mapping[:0]
        for idx in range(1, graph[src, 0] + 1):
            left = graph[src, idx]
            right = graph[dst, idx]
            if image_colors[left] != colors[right]:
                for pos in range(1, graph[dst, 0] + 1):
                    if image_colors[left] == colors[graph[dst, pos]]:
                        right = graph[dst, pos]
                        break
            if mapping[left] < 0:
                if visited[right]:
                    return mapping[:0]
                mapping[left] = right
                visited[right] = 1
                queue[tail] = left
                tail += 1
            elif mapping[left] != right:
                return mapping[:0]
    if tail == len(graph):
        return mapping[:size].copy()
    return mapping[:0]


def patch(cols, part):
    qubits = np.flatnonzero(part == 0)
    degree = cols[qubits[0], 0]
    checks, edges = np.unique(cols[qubits, 1 : degree + 1], return_inverse=True)
    rows = np.repeat(np.arange(len(qubits)), degree)
    graph = ig.Graph(
        n=len(qubits) + len(checks), edges=list(zip(rows.tolist(), (edges.ravel() + len(qubits)).tolist()))
    )
    return graph, qubits, checks


@njit(cache=True, no_cfunc_wrapper=True)
def profiles(graph, colors, size, small, large):
    width = small + large
    base = width * width
    block = small * large
    scores = np.zeros((2, width), np.int64)
    distance = np.zeros(len(graph), np.int64)
    for side in range(2):
        labels = np.full(len(graph), -1, np.int32)
        reps = np.full(width, -1, np.int32)
        for vertex in range(len(graph)):
            code = colors[vertex]
            if vertex < size:
                first, second = code // width, code % width
                if side:
                    first, second = second, first
                if first or second >= small:
                    continue
                label = second
            else:
                row = code - base - side * block
                if not 0 <= row < large:
                    continue
                label = small + row
            labels[vertex] = label
            reps[label] = vertex
        for label in range(width):
            start = reps[label]
            if start < 0:
                return scores[:0]
            distance.fill(0)
            total = 0
            for pos in range(1, graph[start, 0] + 1):
                near = graph[start, pos]
                if labels[near] < 0:
                    continue
                for idx in range(1, graph[near, 0] + 1):
                    middle = graph[near, idx]
                    if labels[middle] < 0:
                        continue
                    for slot in range(1, graph[middle, 0] + 1):
                        end = graph[middle, slot]
                        if labels[end] >= 0:
                            total += 1 + 2 * distance[end]
                            distance[end] += 1
            scores[side, label] = total
    return scores


def match(adj, left, right, colors):
    size = len(left[0])
    small, large = left[1:]
    first, qubits, rows = patch(adj[0][1], left[0])
    second, targets, checks = patch(adj[1][1], right[0])
    if len(qubits) != len(targets) or len(rows) != len(checks):
        return None
    marks = [0] * len(qubits) + [1] * len(rows)
    ok, perm, _ = first.isomorphic_bliss(second, sh1="fs", sh2="fs", color1=marks, color2=marks, return_mapping_12=True)
    if not ok:
        return None
    low = np.zeros(small, np.int32)
    high = np.zeros(large, np.int32)
    low[right[0][qubits]] = left[0][targets[perm[: len(qubits)]]]
    indices = checks[np.asarray(perm[len(qubits) :]) - len(qubits)]
    base = (small + large) ** 2
    block = small * large
    high[(colors[size + rows] - base) % large] = (colors[size + len(adj[0][0]) + indices] - base - block) % large
    if len(np.unique(low)) != small or len(np.unique(high)) != large:
        return None
    return low, high


def lift(size, small, large, graph, colors, low, high):
    base = (small + large) ** 2
    block = small * large
    to_first = np.r_[low, small + np.argsort(high)]
    to_second = np.argsort(to_first)
    space = np.arange(base + 2 * block)
    dim = small + large
    space[:base] = (to_first[None, :] * dim + to_second[:, None]).ravel()
    space[base : base + block] = base + block + (to_second[:small, None] * large + high[None, :]).ravel()
    space[base + block :] = base + (low[:, None] * large + np.argsort(high)[None, :]).ravel()
    desired = space[colors].astype(np.int32)
    for col in np.flatnonzero(colors[:size] == desired[0])[:4]:
        image = translate(graph, colors, desired, int(col), size)
        if len(image):
            return image
    return None


def exchange(adj, left, right, graph, colors):
    size = len(left[0])
    small, large = left[1:]
    if large == 4 and 2 <= small <= 12 and graph.shape[1] <= 33:
        scores = profiles(graph, colors, size, small, large)
        if (
            len(scores)
            and np.array_equal(np.sort(scores[0, :small]), np.sort(scores[1, :small]))
            and (
                np.array_equal(np.sort(scores[0, small:]), np.sort(scores[1, small:]))
                and len(np.unique(scores[0, :small])) == small
                and len(np.unique(scores[0, small:])) == large
            )
        ):
            low = np.argsort(scores[1, :small])[np.argsort(np.argsort(scores[0, :small]))]
            high = np.argsort(scores[1, small:])[np.argsort(np.argsort(scores[0, small:]))]
            image = lift(size, small, large, graph, colors, low, high)
            if image is not None:
                return image
    permutation = match(adj, left, right, colors)
    if permutation is not None:
        return lift(size, small, large, graph, colors, *permutation)
    return None


def deck(adj, run=None):
    if not np.array_equal(adj[0][1][:, 0], adj[1][1][:, 0]):
        return [], None
    left = parts(*adj[0])
    if left is None:
        return [], None
    right = parts(*adj[1])
    if right is None or left[1:] != right[1:]:
        return [], None
    graph, colors, ok = covering(adj[0][0], adj[1][0], left[0], right[0], left[1], left[2])
    if not ok:
        return [], None
    size = len(left[0])
    gens = []
    orbit = {0}
    for target in np.flatnonzero(colors[:size] == colors[0])[:16]:
        if target in orbit:
            continue
        perm = translate(graph, colors, colors, int(target), size)
        if not len(perm):
            continue
        gens.append(perm)
        pending = list(orbit)
        for col in pending:
            for img in gens:
                point = int(img[col])
                if point not in orbit:
                    pending.append(point)
                    orbit.add(point)
    if run is not None and gens and (run.edges > 30000 or left[2] == 3):
        run.bundle = graph, colors, left[1], left[2]
    return gens, exchange(adj, left, right, graph, colors) if gens else None
