"""Code automorphisms and the orbit-constant subcodes they define, for the upper-bound search.

discover finds candidate automorphisms by colour refinement of the Tanner graphs of H and G, keeps those that
verify_edges confirms on the matrices, and for powers of each one folds the code onto the orbits: the kernel of the
folded matrix consists of the kernel vectors of H that are constant on every orbit, with exact quotient labels.
"""

import math
import numpy as np
from numba.extending import register_jitable
from numba import njit


@register_jitable(cache=True, no_cfunc_wrapper=True)
def mix(x):
    x = np.uint64(x)
    x ^= x >> np.uint64(30)
    x *= np.uint64(0xBF58476D1CE4E5B9)
    x ^= x >> np.uint64(27)
    x *= np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


@njit(cache=True, no_cfunc_wrapper=True)
def signatures(hi, hl, hci, hcl, si, sl, sci, scl, n, anchor, rounds):
    mh, ms = len(hl), len(sl)
    colors = np.empty(n + mh + ms, np.uint64)
    colors[:n] = np.uint64(11)
    colors[n : n + mh] = np.uint64(17)
    colors[n + mh :] = np.uint64(23)
    colors[anchor] = mix(np.uint64(0x1234567890ABCDEF))
    return refine(hi, hl, hci, hcl, si, sl, sci, scl, n, colors, rounds)


@njit(cache=True, no_cfunc_wrapper=True)
def refine(hi, hl, hci, hcl, si, sl, sci, scl, n, colors, rounds):
    mh, ms = len(hl), len(sl)
    for _ in range(rounds):
        nxt = np.empty_like(colors)
        for c in range(n):
            acc = np.uint64(0)
            for z in range(hcl[c]):
                acc += mix(colors[n + hci[c, z]])
            for z in range(scl[c]):
                acc += mix(colors[n + mh + sci[c, z]])
            nxt[c] = mix(colors[c] ^ mix(acc))
        for i in range(mh):
            acc = np.uint64(0)
            for z in range(hl[i]):
                acc += mix(colors[hi[i, z]])
            nxt[n + i] = mix(colors[n + i] ^ mix(acc))
        for i in range(ms):
            acc = np.uint64(0)
            for z in range(sl[i]):
                acc += mix(colors[si[i, z]])
            nxt[n + mh + i] = mix(colors[n + mh + i] ^ mix(acc))
        colors = nxt
    return colors


@njit(cache=True, no_cfunc_wrapper=True)
def verify_edges(h, s, hi, hl, si, sl, perm):
    n, mh = h.shape[1], len(hl)
    for i in range(mh):
        j = perm[n + i] - n
        if hl[i] != hl[j]:
            return False
        for z in range(hl[i]):
            if not h[j, perm[hi[i, z]]]:
                return False
    for i in range(len(sl)):
        j = perm[n + mh + i] - n - mh
        if sl[i] != sl[j]:
            return False
        for z in range(sl[i]):
            if not s[j, perm[si[i, z]]]:
                return False
    return True


@njit(cache=True, no_cfunc_wrapper=True)
def orbit_map(perm, exponent):
    n = len(perm)
    q = np.arange(n)
    p = perm.copy()
    while exponent:
        if exponent & 1:
            q = p[q]
        p = p[p]
        exponent //= 2
    mapping = np.full(n, -1, np.int64)
    count = 0
    for c in range(n):
        if mapping[c] >= 0:
            continue
        j = c
        while mapping[j] < 0:
            mapping[j] = count
            j = q[j]
        count += 1
    return mapping, count


@njit(cache=True, no_cfunc_wrapper=True)
def folded_data(hi, hl, mapping, count, qmap):
    n = len(mapping)
    hh = np.zeros((len(hl), count), np.uint8)
    tags = np.zeros((count, qmap.shape[1]), np.uint64)
    masks = np.zeros((count, (n + 63) // 64), np.uint64)
    for i in range(len(hl)):
        for z in range(hl[i]):
            hh[i, mapping[hi[i, z]]] ^= np.uint8(1)
    for c in range(n):
        j = mapping[c]
        for z in range(qmap.shape[1]):
            tags[j, z] ^= qmap[c, z]
        masks[j, c // 64] |= np.uint64(1) << np.uint64(c % 64)
    return hh, tags, masks


@register_jitable(cache=True, no_cfunc_wrapper=True)
def expand_basis(g, masks):
    dim, w = masks.shape
    smallw = (dim + 63) // 64
    tw = g.shape[1] - smallw
    expanded = np.zeros((len(g), w + tw), np.uint64)
    weights = np.zeros(len(g), np.int64)
    sizes = np.zeros(dim, np.int64)
    for c in range(dim):
        for z in range(w):
            x = masks[c, z]
            while x:
                x &= x - np.uint64(1)
                sizes[c] += 1
    for i in range(len(g)):
        for c in range(dim):
            if g[i, c // 64] & (np.uint64(1) << np.uint64(c % 64)):
                weights[i] += sizes[c]
                for z in range(w):
                    expanded[i, z] ^= masks[c, z]
        for z in range(tw):
            expanded[i, w + z] = g[i, smallw + z]
    return expanded, weights


@njit(cache=True, no_cfunc_wrapper=True)
def structural_colors(hi, hl, hci, hcl, si, sl, sci, scl, n):
    mh, ms = len(hl), len(sl)
    colors = np.empty(n + mh + ms, np.uint64)
    colors[n : n + mh] = np.uint64(17)
    colors[n + mh :] = np.uint64(23)
    hc = np.zeros(n, np.int64)
    sc = np.zeros(n, np.int64)
    for c in range(n):
        hc[:] = 0
        sc[:] = 0
        for z in range(hcl[c]):
            i = hci[c, z]
            for t in range(hl[i]):
                hc[hi[i, t]] += 1
        for z in range(scl[c]):
            i = sci[c, z]
            for t in range(sl[i]):
                sc[si[i, t]] += 1
        acc = np.uint64(0)
        for q in range(n):
            if q != c and (hc[q] or sc[q]):
                acc += mix(np.uint64(hc[q]) + np.uint64(0x100000001) * np.uint64(sc[q]))
        degrees = np.uint64(hcl[c]) + np.uint64(0x100000001) * np.uint64(scl[c])
        colors[c] = mix(np.uint64(11) ^ mix(acc) ^ mix(degrees))
    return colors


def rooted(graph, initial, anchor):
    colors = initial.copy()
    colors[anchor] ^= np.uint64(0x1234567890ABCDEF)
    return refine(*graph, colors, 8)


def power(perm, exponent):
    q = np.arange(len(perm))
    p = perm.copy()
    while exponent:
        if exponent & 1:
            q = p[q]
        p = p[p]
        exponent //= 2
    return q


def match_map(base, other, n, mh):
    perm = np.empty(len(base), np.int64)
    for lo, upper in ((0, n), (n, n + mh), (n + mh, len(base))):
        ia = np.argsort(base[lo:upper]) + lo
        ib = np.argsort(other[lo:upper]) + lo
        if not np.array_equal(base[ia], other[ib]):
            return None
        perm[ia] = ib
    return perm


def discover(h, s, graphs, qmap, rng, attempts=12):
    n = h.shape[1]
    hi, hl, hci, hcl = graphs[1]
    si, sl, sci, scl = graphs[2]
    graph = (hi, hl, hci, hcl, si, sl, sci, scl, n)
    initial = refine(*graph, structural_colors(*graph), 4)
    root = int(rng.integers(n))
    base = rooted(graph, initial, root)
    values, inverse, counts = np.unique(base[:n], return_inverse=True, return_counts=True)
    second = -1
    refined = base
    if len(values) != n:
        multiple = np.flatnonzero(counts > 1)
        label = multiple[np.argmin(counts[multiple])]
        if counts[label] > 8:
            return []
        second = int(np.flatnonzero(inverse == label)[0])
        refined = base.copy()
        refined[second] ^= np.uint64(0x98F1A5EB7D390C21)
        refined = refine(*graph, refined, 6)
        if len(np.unique(refined[:n])) != n:
            return []
    candidates = np.flatnonzero(initial[:n] == initial[root])
    rng.shuffle(candidates)
    generators = []
    for target in candidates[:attempts]:
        if target == root:
            continue
        other = rooted(graph, initial, int(target))
        if not np.array_equal(np.sort(base[:n]), np.sort(other[:n])):
            continue
        alternatives = [-1] if second < 0 else np.flatnonzero(other[:n] == base[second])
        for vertex in alternatives:
            other_refined = other
            if vertex >= 0:
                other_refined = other.copy()
                other_refined[vertex] ^= np.uint64(0x98F1A5EB7D390C21)
                other_refined = refine(*graph, other_refined, 6)
            perm = match_map(refined, other_refined, n, len(hl))
            if perm is not None and verify_edges(h, s, hi, hl, si, sl, perm):
                generators.append(perm[:n].copy())
                break
    seen = set()
    found = []
    prime_generators = {}
    queue = list(generators)
    for index, p in enumerate(queue):
        cycles, count = orbit_map(p, 1)
        sizes = np.bincount(cycles, minlength=count)
        order = 1
        for size in sizes:
            order = math.lcm(order, int(size))
            if order > 1000000:
                break
        if order > 1000000:
            continue
        divisors = set()
        for d in range(1, math.isqrt(order) + 1):
            if order % d == 0:
                divisors.add(d)
                divisors.add(order // d)
        for d in sorted(divisors, reverse=True):
            if d < 2:
                continue
            exponent = order // d
            mapping, dim = orbit_map(p, exponent)
            if dim < 2 or dim > n // 2:
                continue
            key = tuple(mapping)
            if key in seen:
                continue
            seen.add(key)
            hh, tags, masks = folded_data(hi, hl, mapping, dim, qmap)
            found.append((hh, tags, masks, d))
            # For an element pp of small prime order d obtained from a generator, also queue its products with the
            # powers of each earlier element of order d that commutes with it; products of automorphisms are
            # automorphisms.
            if index < len(generators) and d <= 7 and all(d % a for a in range(2, math.isqrt(d) + 1)):
                pp = power(p, exponent)
                old = prime_generators.setdefault(d, [])
                if len(old) < 3:
                    for previous in old:
                        if np.array_equal(pp[previous], previous[pp]):
                            current = previous.copy()
                            for _ in range(1, d):
                                queue.append(pp[current])
                                current = previous[current]
                    old.append(pp)
        if len(found) >= 96:
            break
    return found
