"""Tanner-graph distances for qubit priority orders. distances() gives the breadth-first distance of every qubit from a
start qubit through the rows of H and G; apply_order() re-sorts the row lists by a priority order and returns the
highest-priority qubit of every row of G."""

import numpy as np
from numba import njit


@njit(cache=True)
def distances(start, rp, ri, cp, ci, gp, gi, gcp, gci):
    n = len(cp) - 1
    dist = np.full(n, n, dtype=np.int64)
    seen_h = np.zeros(len(rp) - 1, dtype=np.uint8)
    seen_g = np.zeros(len(gp) - 1, dtype=np.uint8)
    queue = np.empty(n, dtype=np.int64)
    dist[start] = 0
    queue[0] = start
    head, end = 0, 1
    while head < end:
        q = queue[head]
        head += 1
        for j in range(cp[q], cp[q + 1]):
            r = ci[j]
            if seen_h[r]:
                continue
            seen_h[r] = 1
            for t in range(rp[r], rp[r + 1]):
                p = ri[t]
                if dist[p] == n:
                    dist[p] = dist[q] + 1
                    queue[end] = p
                    end += 1
        for j in range(gcp[q], gcp[q + 1]):
            r = gci[j]
            if seen_g[r]:
                continue
            seen_g[r] = 1
            for t in range(gp[r], gp[r + 1]):
                p = gi[t]
                if dist[p] == n:
                    dist[p] = dist[q] + 1
                    queue[end] = p
                    end += 1
    return dist


@njit(cache=True)
def apply_order(order, rp, ri, gp, gi):
    priority = np.empty(len(order), dtype=np.int64)
    for i in range(len(order)):
        priority[order[i]] = i
    for r in range(len(rp) - 1):
        for j in range(rp[r] + 1, rp[r + 1]):
            q = ri[j]
            k = j - 1
            while k >= rp[r] and priority[ri[k]] > priority[q]:
                ri[k + 1] = ri[k]
                k -= 1
            ri[k + 1] = q
    glead = np.zeros(len(gp) - 1, dtype=np.int64)
    for r in range(len(glead)):
        best = len(order)
        for j in range(gp[r], gp[r + 1]):
            q = gi[j]
            if priority[q] < best:
                best = priority[q]
                glead[r] = q
    return priority, glead
