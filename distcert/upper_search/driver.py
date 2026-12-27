"""Upper-bound search for one sector: information-set search for light nontrivial logical operators.

Each information set (a column order of H from traversals, vertex degrees, spectral modes, heat diffusion or
greedy sparse pivoting) gives a systematic kernel basis whose rows carry their coordinates in ker H / rowspace(G).
Light combinations of one to four rows with a nonzero label are polished by adding rows of G and submitted with
ctx.submit; restricted domains (restriction_search) and orbit-folded subcodes (orbit_search) are searched in between.
"""

import time
from ..common.projection_control import StageSeeds, ProjectionPolicy
from .diversity_orders import local_order, component_masks, parity_useful, OrderRace

# Enables the occasional information sets that favour one overlap component (component_masks) or that come from
# the even-weight subcode (H with the all-ones row added); off by default.
ENABLE_DIVERSITY = False
from .four_shortlist import four_shortlist
from .traversal_start import matrix_data, traversal, initialize_packed, seed_search, combine_graph
import numpy as np
from numba import njit, types
from numba.extending import intrinsic
from .spectral_search import modes
from .fast_rref import rref
from .fast_basis import make_basis
from . import restriction_search as restrictions
from .triple_search import triple_shortlist
from .systematic_search import parity_basis, pair_combinations, triple_combinations, lift_combination
from .orbit_search import discover, signatures, verify_edges, orbit_map, folded_data, expand_basis, structural_colors


@intrinsic
def popcount(typingctx, x):
    sig = types.int64(types.uint64)

    def codegen(context, builder, signature, args):
        return (
            builder.zext(builder.ctpop(args[0]), context.get_value_type(types.int64))
            if args[0].type.width < 64
            else builder.ctpop(args[0])
        )

    return sig, codegen


@njit(cache=True)
def pack(a):
    m, n = a.shape
    b = np.zeros((m, (n + 63) // 64), np.uint64)
    for i in range(m):
        for j in range(n):
            if a[i, j]:
                b[i, j // 64] |= np.uint64(1) << np.uint64(j % 64)
    return b


@njit(cache=True)
def initialize(h, s, n, seed):
    np.random.seed(seed)
    hr, piv = rref(pack(h), n, np.random.permutation(n))
    r = len(piv)
    d = n - r
    used = np.zeros(n, np.uint8)
    for c in piv:
        used[c] = 1
    free = np.empty(d, np.int64)
    z = 0
    for c in range(n):
        if not used[c]:
            free[z] = c
            z += 1
    sf = s[:, free].copy()
    sr, spiv = rref(pack(sf), d, np.arange(d))
    k = d - len(spiv)
    tw = (k + 63) // 64
    labels = np.zeros((d, tw), np.uint64)
    flag = np.zeros(d, np.uint8)
    for c in spiv:
        flag[c] = 1
    t = 0
    for c in range(d):
        if not flag[c]:
            labels[c, t // 64] |= np.uint64(1) << np.uint64(t % 64)
            for i in range(len(spiv)):
                if sr[i, c // 64] & (np.uint64(1) << np.uint64(c % 64)):
                    labels[spiv[i], t // 64] |= np.uint64(1) << np.uint64(t % 64)
            t += 1
    qmap = np.zeros((n, tw), np.uint64)
    for i in range(d):
        for j in range(tw):
            qmap[free[i], j] = labels[i, j]
    g, free, weights = make_basis(hr, piv, n, qmap)
    return g, free, weights, k


@njit(cache=True)
def nontrivial(g, i, w):
    for j in range(w, g.shape[1]):
        if g[i, j]:
            return True
    return False


@njit(cache=True)
def scan(g, weights, w):
    best = 1 << 30
    b = -1
    for i in range(len(weights)):
        if weights[i] < best and nontrivial(g, i, w):
            best = weights[i]
            b = i
    if b < 0:
        return np.zeros(w, np.uint64), best
    return g[b, :w].copy(), best


@njit(cache=True)
def walk(g, free, weights, n, steps, sparsity):
    d, ww = g.shape
    w = (n + 63) // 64
    occupied = np.zeros(n, np.uint8)
    for c in free:
        occupied[c] = 1
    bestv, best = scan(g, weights, w)
    for it in range(steps):
        c = np.random.randint(n)
        while occupied[c]:
            c = np.random.randint(n)
        b = c // 64
        mask = np.uint64(1) << np.uint64(c % 64)
        a = -1
        for _ in range(64):
            u = np.random.randint(d)
            if g[u, b] & mask:
                a = u
                break
        if a < 0:
            continue
        if np.random.random() < sparsity:
            for _ in range(6):
                u = np.random.randint(d)
                if (g[u, b] & mask) and weights[u] < weights[a]:
                    a = u
        occupied[free[a]] = 0
        occupied[c] = 1
        free[a] = c
        for i in range(d):
            if i != a and (g[i, b] & mask):
                wi = 0
                for j in range(w):
                    g[i, j] ^= g[a, j]
                    wi += popcount(g[i, j])
                for j in range(w, ww):
                    g[i, j] ^= g[a, j]
                weights[i] = wi
                if wi < best and nontrivial(g, i, w):
                    best = wi
                    bestv[:] = g[i, :w]
    return bestv, best


@njit(cache=True)
def supports(a):
    m, n = a.shape
    lens = np.sum(a, axis=1).astype(np.int64)
    width = 0
    for x in lens:
        width = max(width, x)
    inds = np.zeros((m, width), np.int64)
    for i in range(m):
        z = 0
        for j in range(n):
            if a[i, j]:
                inds[i, z] = j
                z += 1
    return inds, lens


@njit(cache=True)
def descent(v, inds, lens, rounds):
    x = v.copy()
    weight = 0
    for q in x:
        weight += popcount(q)
    m = len(lens)
    for _ in range(rounds):
        changed = False
        offset = np.random.randint(max(1, m))
        for ii in range(m):
            i = (ii + offset) % m
            overlap = 0
            for z in range(lens[i]):
                c = inds[i, z]
                if x[c // 64] & (np.uint64(1) << np.uint64(c % 64)):
                    overlap += 1
            delta = lens[i] - 2 * overlap
            if delta < 0:
                for z in range(lens[i]):
                    c = inds[i, z]
                    x[c // 64] ^= np.uint64(1) << np.uint64(c % 64)
                weight += delta
                changed = True
        if not changed:
            break
    return x, weight


def unpack(v, n):
    return np.flatnonzero(np.unpackbits(v.view(np.uint8), bitorder="little")[:n])


@njit(cache=True)
def sparse_rref(a, n, choice):
    a = a.copy()
    m, w = a.shape
    weights = np.zeros(m, np.int64)
    for i in range(m):
        for z in range(w):
            weights[i] += popcount(a[i, z])
    piv = np.empty(min(m, n), np.int64)
    r = 0
    while r < m:
        p = -1
        cost = 1e30
        for i in range(r, m):
            if weights[i] > 0:
                c = weights[i] * (1.0 + choice * np.random.random())
                if c < cost:
                    cost = c
                    p = i
        if p < 0:
            break
        cols = np.empty(n, np.int64)
        length = 0
        for c in range(n):
            if a[p, c // 64] & (np.uint64(1) << np.uint64(c % 64)):
                cols[length] = c
                length += 1
        c = cols[np.random.randint(length)]
        bestcost = 1e30
        for _ in range(min(16, length)):
            cc = cols[np.random.randint(length)]
            b = cc // 64
            mask = np.uint64(1) << np.uint64(cc % 64)
            deg = 0
            for i in range(r, m):
                if a[i, b] & mask:
                    deg += 1
            ccost = deg * (0.75 + 0.5 * np.random.random())
            if ccost < bestcost:
                bestcost = ccost
                c = cc
        for z in range(w):
            a[p, z], a[r, z] = a[r, z], a[p, z]
        weights[p], weights[r] = weights[r], weights[p]
        b = c // 64
        mask = np.uint64(1) << np.uint64(c % 64)
        for i in range(m):
            if i != r and a[i, b] & mask:
                wi = 0
                for z in range(w):
                    a[i, z] ^= a[r, z]
                    wi += popcount(a[i, z])
                weights[i] = wi
        piv[r] = c
        r += 1
    return a[:r], piv[:r]


@njit(cache=True)
def scan_rref(hr, piv, n, qmap):
    w = (n + 63) // 64
    tw = qmap.shape[1]
    occupied = np.zeros(n, np.uint8)
    for c in piv:
        occupied[c] = 1
    v = np.zeros(w, np.uint64)
    best = n + 1
    for c in range(n):
        if occupied[c]:
            continue
        wt = 1
        tag = qmap[c].copy()
        b = c // 64
        mask = np.uint64(1) << np.uint64(c % 64)
        for i in range(len(piv)):
            if hr[i, b] & mask:
                wt += 1
                for z in range(tw):
                    tag[z] ^= qmap[piv[i], z]
        if wt < best:
            nonzero = False
            for z in range(tw):
                if tag[z]:
                    nonzero = True
            if nonzero:
                best = wt
                v[:] = 0
                v[b] |= mask
                for i in range(len(piv)):
                    if hr[i, b] & mask:
                        cc = piv[i]
                        v[cc // 64] |= np.uint64(1) << np.uint64(cc % 64)
    return v, best


@njit(cache=True)
def heat_order(hi, hl, ci, cl, n, steps, mode):
    x = np.zeros(n)
    if mode == 0:
        x[np.random.randint(n)] = 1.0
    elif mode == 1:
        for _ in range(3):
            x[np.random.randint(n)] = np.random.normal()
    else:
        for c in range(n):
            x[c] = np.random.normal()
    y = np.zeros(len(hl))
    for it in range(steps):
        for i in range(len(hl)):
            acc = 0.0
            for z in range(hl[i]):
                acc += x[hi[i, z]]
            y[i] = acc
        xx = np.zeros(n)
        for c in range(n):
            norm = 0.0
            for z in range(cl[c]):
                i = ci[c, z]
                xx[c] += y[i] - x[c]
                norm += hl[i] - 1
            if norm > 0:
                xx[c] /= norm
        mean = np.mean(xx)
        scale = 0.0
        for c in range(n):
            xx[c] -= mean
            scale += xx[c] * xx[c]
        scale = np.sqrt(scale)
        if scale > 0:
            xx /= scale
        x = xx
    for c in range(n):
        x[c] += 1e-10 * np.random.random()
    return np.argsort(x)


@njit(cache=True)
def pair_scan(g, weights, w, limit):
    v, best = scan(g, weights, w)
    bound = min(best, limit)
    for i in range(len(weights)):
        for j in range(i):
            if abs(weights[i] - weights[j]) >= bound:
                continue
            nonzero = False
            for t in range(w, g.shape[1]):
                if g[i, t] != g[j, t]:
                    nonzero = True
                    break
            if not nonzero:
                continue
            wt = 0
            for t in range(w):
                wt += popcount(g[i, t] ^ g[j, t])
                if wt >= bound:
                    break
            if wt < bound:
                bound = wt
                best = wt
                for t in range(w):
                    v[t] = g[i, t] ^ g[j, t]
    return v, best


@njit(cache=True)
def collision_scan(g, weights, w, piv, n, limit):
    v, best = pair_scan(g, weights, w, limit)
    d = len(weights)
    total = d * (d - 1) // 2
    bits = 10
    while (1 << bits) < total and bits < 21:
        bits += 1
    keys = np.zeros(d, np.int64)
    chosen = np.zeros(n, np.uint8)
    for t in range(bits):
        c = piv[np.random.randint(len(piv))]
        for _ in range(24):
            cc = piv[np.random.randint(len(piv))]
            if chosen[cc]:
                continue
            cnt = 0
            bb = cc // 64
            mask = np.uint64(1) << np.uint64(cc % 64)
            for i in range(d):
                if g[i, bb] & mask:
                    cnt += 1
            c = cc
            if cnt > d // 5 and cnt < 4 * d // 5:
                break
        chosen[c] = 1
        bb = c // 64
        mask = np.uint64(1) << np.uint64(c % 64)
        for i in range(d):
            if g[i, bb] & mask:
                keys[i] |= 1 << t
    head = np.full(1 << bits, -1, np.int32)
    nxt = np.empty(total, np.int32)
    ai = np.empty(total, np.int32)
    aj = np.empty(total, np.int32)
    pos = 0
    comparisons = 0
    budget = max(5000, 3 * total)
    bound = min(best, limit)
    for i in range(d):
        for j in range(i):
            key = keys[i] ^ keys[j]
            rec = head[key]
            count = 0
            while rec >= 0 and count < 64 and comparisons < budget:
                count += 1
                comparisons += 1
                a = ai[rec]
                b = aj[rec]
                rec = nxt[rec]
                if i == a or i == b or j == a or j == b:
                    continue
                nonzero = False
                for t in range(w, g.shape[1]):
                    if g[i, t] ^ g[j, t] ^ g[a, t] ^ g[b, t]:
                        nonzero = True
                        break
                if not nonzero:
                    continue
                wt = 0
                for t in range(w):
                    wt += popcount(g[i, t] ^ g[j, t] ^ g[a, t] ^ g[b, t])
                    if wt >= bound:
                        break
                if wt < bound:
                    bound = wt
                    best = wt
                    for t in range(w):
                        v[t] = g[i, t] ^ g[j, t] ^ g[a, t] ^ g[b, t]
            ai[pos] = i
            aj[pos] = j
            nxt[pos] = head[key]
            head[key] = pos
            pos += 1
    return v, best


@njit(cache=True)
def tabu(v, inds, lens, ci, cl, n, steps, tenure, jitter):
    x = np.zeros(n, np.uint8)
    for c in range(n):
        if v[c // 64] & (np.uint64(1) << np.uint64(c % 64)):
            x[c] = 1
    overlaps = np.zeros(len(lens), np.int64)
    for i in range(len(lens)):
        for z in range(lens[i]):
            overlaps[i] += x[inds[i, z]]
    wt = np.sum(x)
    best = wt
    bx = x.copy()
    until = np.zeros(len(lens), np.int64)
    for step in range(steps):
        a = -1
        score = 1e30
        for i in range(len(lens)):
            delta = lens[i] - 2 * overlaps[i]
            if until[i] > step and wt + delta >= best:
                continue
            cost = delta + np.random.random() * jitter
            if cost < score:
                score = cost
                a = i
        if a < 0:
            continue
        wt += lens[a] - 2 * overlaps[a]
        for z in range(lens[a]):
            c = inds[a, z]
            diff = 1 - 2 * int(x[c])
            x[c] ^= 1
            for t in range(cl[c]):
                overlaps[ci[c, t]] += diff
        until[a] = step + tenure + np.random.randint(1, 1 + max(1, tenure // 2))
        if wt < best:
            best = wt
            bx[:] = x
        if step % 4096 == 4095:
            x[:] = bx
            wt = best
            for i in range(len(lens)):
                overlaps[i] = 0
                for z in range(lens[i]):
                    overlaps[i] += x[inds[i, z]]
    return pack(bx.reshape(1, n))[0], best


@njit(cache=True)
def heat_field(hi, hl, ci, cl, n, steps, mode):
    x = np.zeros(n)
    if mode == 0:
        x[np.random.randint(n)] = 1.0
    elif mode == 1:
        for _ in range(3):
            x[np.random.randint(n)] = np.random.normal()
    else:
        for c in range(n):
            x[c] = np.random.normal()
    y = np.zeros(len(hl))
    for it in range(steps):
        for i in range(len(hl)):
            acc = 0.0
            for z in range(hl[i]):
                acc += x[hi[i, z]]
            y[i] = acc
        xx = np.zeros(n)
        for c in range(n):
            norm = 0.0
            for z in range(cl[c]):
                i = ci[c, z]
                xx[c] += y[i] - x[c]
                norm += hl[i] - 1
            if norm > 0:
                xx[c] /= norm
        mean = np.mean(xx)
        scale = 0.0
        for c in range(n):
            xx[c] -= mean
            scale += xx[c] * xx[c]
        scale = np.sqrt(scale)
        if scale > 0:
            xx /= scale
        x = xx
    for c in range(n):
        x[c] += 1e-10 * np.random.random()
    return x


@njit(cache=True)
def stabilizer_pairs(ci, cl, m):
    overlaps = np.zeros((m, m), np.int32)
    for c in range(len(cl)):
        for a in range(cl[c]):
            i = ci[c, a]
            for b in range(a):
                j = ci[c, b]
                if i < j:
                    overlaps[j, i] += 1
                else:
                    overlaps[i, j] += 1
    count = 0
    for i in range(m):
        for j in range(i):
            if overlaps[i, j] > 0:
                count += 1
    ai = np.empty(count, np.int32)
    aj = np.empty(count, np.int32)
    ov = np.empty(count, np.int32)
    pos = 0
    for i in range(m):
        for j in range(i):
            if overlaps[i, j] > 0:
                ai[pos] = i
                aj[pos] = j
                ov[pos] = overlaps[i, j]
                pos += 1
    return ai, aj, ov


@njit(cache=True)
def pair_descent(v, sp, sw, ai, aj, ov, rounds):
    x = v.copy()
    w = len(x)
    m = len(sw)
    weight = 0
    for z in range(w):
        weight += popcount(x[z])
    delta = np.empty(m, np.int64)
    for it in range(rounds):
        a = -1
        b = -1
        best_delta = 0
        for i in range(m):
            overlap = 0
            for z in range(w):
                overlap += popcount(x[z] & sp[i, z])
            delta[i] = sw[i] - 2 * overlap
            if delta[i] < best_delta:
                best_delta = delta[i]
                a = i
        for p in range(len(ai)):
            i = ai[p]
            j = aj[p]
            lower = delta[i] + delta[j] - 2 * ov[p]
            if lower >= best_delta:
                continue
            intersection = 0
            for z in range(w):
                intersection += popcount(x[z] & sp[i, z] & sp[j, z])
            dd = lower + 4 * intersection
            if dd < best_delta:
                best_delta = dd
                a = i
                b = j
        if a < 0:
            break
        for z in range(w):
            x[z] ^= sp[a, z]
            if b >= 0:
                x[z] ^= sp[b, z]
        weight += best_delta
    return x, weight


@njit(cache=True)
def pair_shortlist(g, weights, w, count, limit):
    vectors = np.zeros((count, w), np.uint64)
    costs = np.full(count, 1 << 30, np.int64)
    worst = 0
    bound = limit
    for i in range(len(weights)):
        if weights[i] < bound and nontrivial(g, i, w):
            vectors[worst] = g[i, :w]
            costs[worst] = weights[i]
            worst = np.argmax(costs)
            bound = min(limit, costs[worst])
    for i in range(len(weights)):
        for j in range(i):
            if abs(weights[i] - weights[j]) >= bound:
                continue
            wt = 0
            for z in range(w):
                wt += popcount(g[i, z] ^ g[j, z])
            if wt >= bound:
                continue
            nonzero = False
            for z in range(w, g.shape[1]):
                if g[i, z] != g[j, z]:
                    nonzero = True
                    break
            if not nonzero:
                continue
            costs[worst] = wt
            for z in range(w):
                vectors[worst, z] = g[i, z] ^ g[j, z]
            worst = np.argmax(costs)
            bound = min(limit, costs[worst])
    return vectors, costs


@njit(cache=True)
def pool_scan(g, weights, w, limit, inds, lens, sp, ai, aj, ov):
    v, best = scan(g, weights, w)
    vectors, costs = pair_shortlist(g, weights, w, 4, limit)
    for j in np.argsort(costs):
        if costs[j] >= limit:
            continue
        vv, wt = descent(vectors[j], inds, lens, 20)
        vv, wt = pair_descent(vv, sp, lens, ai, aj, ov, 64)
        if wt < best:
            v = vv
            best = wt
    return v, best


@njit(cache=True)
def pool_scan_triples(g, weights, w, limit, inds, lens, sp, ai, aj, ov):
    v, best = pool_scan(g, weights, w, limit, inds, lens, sp, ai, aj, ov)
    bits = 10
    while (1 << bits) < 2 * len(weights):
        bits += 1
    vectors, costs = triple_shortlist(g, weights, w, np.arange(w * 64), w * 64, 4, limit, bits)
    for j in np.argsort(costs):
        if costs[j] >= limit:
            continue
        vv, wt = descent(vectors[j], inds, lens, 20)
        vv, wt = pair_descent(vv, sp, lens, ai, aj, ov, 64)
        if wt < best:
            v = vv
            best = wt
    return v, best


@njit(cache=True)
def folded_trial(hp, dim, tags, masks, order, w, limit, inds, lens, sp, ai, aj, ov):
    hr, piv = rref(hp, dim, order)
    gg, ff, ww = make_basis(hr, piv, dim, tags)
    eg, ew = expand_basis(gg, masks)
    return pool_scan(eg, ew, w, limit, inds, lens, sp, ai, aj, ov)


@njit(cache=True)
def systematic_pool(hr, piv, n, qmap, limit, inds, lens, sp, ai, aj, ov, triples):
    g, free, weights = parity_basis(hr, piv, n, qmap)
    pw = (len(piv) + 63) // 64
    best = n + 1
    row = -1
    for i in range(len(weights)):
        if weights[i] < best and nontrivial(g, i, pw):
            row = i
            best = weights[i]
    ids0 = np.array([row, -1, -1], np.int64)
    v = lift_combination(g, ids0, piv, free, n)
    ids, costs = pair_combinations(g, weights, pw, 4, limit)
    for j in np.argsort(costs):
        if costs[j] >= limit:
            continue
        vv = lift_combination(g, ids[j], piv, free, n)
        vv, wt = descent(vv, inds, lens, 20)
        vv, wt = pair_descent(vv, sp, lens, ai, aj, ov, 64)
        if wt < best:
            v = vv
            best = wt
    if triples:
        bits = 10
        while (1 << bits) < 2 * len(weights):
            bits += 1
        ids, costs = triple_combinations(g, weights, pw, len(piv), 4, limit, bits)
        for j in np.argsort(costs):
            if costs[j] >= limit:
                continue
            vv = lift_combination(g, ids[j], piv, free, n)
            vv, wt = descent(vv, inds, lens, 20)
            vv, wt = pair_descent(vv, sp, lens, ai, aj, ov, 64)
            if wt < best:
                v = vv
                best = wt
    return v, best


@njit(cache=True)
def systematic_collision(hr, piv, n, qmap, limit, inds, lens, sp, ai, aj, ov):
    g, free, weights = parity_basis(hr, piv, n, qmap)
    pw = (len(piv) + 63) // 64
    row = -1
    best = n + 1
    for i in range(len(weights)):
        if weights[i] < best and nontrivial(g, i, pw):
            row = i
            best = weights[i]
    v = lift_combination(g, np.array([row, -1, -1, -1], np.int64), piv, free, n)
    ids, costs = four_shortlist(g, weights, pw, len(piv), 4, limit, np.arange(len(piv)))
    for j in np.argsort(costs):
        if costs[j] >= limit:
            continue
        vv = lift_combination(g, ids[j], piv, free, n)
        vv, wt = descent(vv, inds, lens, 20)
        vv, wt = pair_descent(vv, sp, lens, ai, aj, ov, 64)
        if wt < best:
            v = vv
            best = wt
    return v, best


@njit(cache=True)
def focused_collision(hr, piv, n, qmap, anchor, limit, inds, lens, sp, ai, aj, ov):
    g, free, weights = parity_basis(hr, piv, n, qmap)
    pw = (len(piv) + 63) // 64
    row = -1
    best = n + 1
    for i in range(len(weights)):
        if weights[i] < best and nontrivial(g, i, pw):
            row = i
            best = weights[i]
    v = lift_combination(g, np.array([row, -1, -1, -1], np.int64), piv, free, n)
    preferred = np.empty(len(piv), np.int64)
    count = 0
    for i in range(len(piv)):
        c = piv[i]
        if not (anchor[c // 64] & (np.uint64(1) << np.uint64(c % 64))):
            preferred[count] = i
            count += 1
    ids, costs = four_shortlist(g, weights, pw, len(piv), 4, limit, preferred[:count])
    for j in np.argsort(costs):
        if costs[j] >= limit:
            continue
        vv = lift_combination(g, ids[j], piv, free, n)
        vv, wt = descent(vv, inds, lens, 20)
        vv, wt = pair_descent(vv, sp, lens, ai, aj, ov, 64)
        if wt < best:
            v = vv
            best = wt
    return v, best


@njit(cache=True)
def logical_label(v, qmap):
    result = np.zeros(qmap.shape[1], np.uint64)
    for c in range(qmap.shape[0]):
        if v[c // 64] & (np.uint64(1) << np.uint64(c % 64)):
            for z in range(len(result)):
                result[z] ^= qmap[c, z]
    return result


def warmup(ctx):
    for hx, hz in ctx.toy_codes().values():
        h = np.ascontiguousarray(hz, dtype=np.uint8)
        s = np.ascontiguousarray(hx, dtype=np.uint8)
        n = h.shape[1]
        hp, hi, hl, hci, hcl = matrix_data(h)
        sp, si, sl, sci, scl = matrix_data(s)
        local_order(hi, hl, hci, hcl, n, 0)
        component_masks([(hi, hl, hci, hcl), (hi, hl, hci, hcl), (si, sl, sci, scl)], n)
        seed_search(13)
        order = traversal(hi, hl, hci, hcl, n, 0)
        initialize_packed(hp, sp, n, order)
        combine_graph(hi, hl, hci, hcl, si, sl, sci, scl)
        g, f, weights, k = initialize(h, s, n, 13)
        if k > 0:
            w = (n + 63) // 64
            scan(g, weights, w)
            qmap = np.zeros((n, (k + 63) // 64), np.uint64)
            qmap[f] = g[:, w:]
            v, _ = walk(g, f, weights, n, 4, 0.7)
            inds, lens = supports(s)
            descent(v, inds, lens, 3)
            ci, cl = supports(s.T.copy())
            ai, aj, ov = stabilizer_pairs(ci, cl, len(lens))
            pair_descent(v, pack(s), lens, ai, aj, ov, 10)
            tabu(v, inds, lens, ci, cl, n, 2, 8, 2.0)
            hi, hl = supports(h)
            hci, hcl = supports(h.T.copy())
            order = heat_order(hi, hl, hci, hcl, n, 4, 2)
            heat_field(hi, hl, hci, hcl, n, 4, 2)
            modes((hi, hl, hci, hcl), n, 16)
            hr, piv = rref(pack(h), n, order)
            rref(pack(h), n, order, len(piv))
            scan_rref(hr, piv, n, qmap)
            gg, ff, ww = make_basis(hr, piv, n, qmap)
            pair_scan(gg, ww, w, n)
            pool_scan(gg, ww, w, n + 1, inds, lens, pack(s), ai, aj, ov)
            pool_scan_triples(gg, ww, w, n + 1, inds, lens, pack(s), ai, aj, ov)
            systematic_pool(hr, piv, n, qmap, n + 1, inds, lens, pack(s), ai, aj, ov, True)
            systematic_collision(hr, piv, n, qmap, n + 1, inds, lens, pack(s), ai, aj, ov)
            focused_collision(hr, piv, n, qmap, v, n + 1, inds, lens, pack(s), ai, aj, ov)
            logical_label(v, qmap)
            projection_trial(hr, piv, n, qmap, v, n + 1, inds, lens, pack(s), ai, aj, ov, False, 13, 17, n + 1)
            projection_trial(hr, piv, n, qmap, v, n + 1, inds, lens, pack(s), ai, aj, ov, True, 13, 17, n + 1)
            collision_scan(gg, ww, w, piv, n, n)
            scan_rref(*sparse_rref(pack(h), n, 0.5), n, qmap)
            si, sl = supports(s)
            signatures(hi, hl, hci, hcl, si, sl, ci, cl, n, 0, 8)
            structural_colors(hi, hl, hci, hcl, si, sl, ci, cl, n)
            verify_edges(h, s, hi, hl, si, sl, np.arange(n + len(hl) + len(sl)))
            restrictions.domains(
                [(hi, hl, hci, hcl), (hi, hl, hci, hcl), (si, sl, ci, cl)], n, np.random.default_rng(13)
            )
            restrictions.bipartition(np.array([[0, 1]], np.int64), n, np.zeros(n, np.int64))
            restrictions.component_ids(hi, hl, np.ones(n, np.uint8))
            restrictions.enumerate_kernel(gg[: min(3, len(gg))], w)
            restrictions.lift(v, np.arange(n), n)
            walk(gg, ff, ww, n, 4, 0.0)
            mapping, dim = orbit_map(np.arange(n), 1)
            hh, tags, masks = folded_data(hi, hl, mapping, dim, qmap)
            folded_trial(pack(hh), dim, tags, masks, np.arange(dim), w, n + 1, inds, lens, pack(s), ai, aj, ov)


@njit(cache=True)
def projection_shortlist(hr, piv, n, qmap, anchor, limit, focused):
    g, free, weights = parity_basis(hr, piv, n, qmap)
    pw = (len(piv) + 63) // 64
    row = -1
    best = n + 1
    for i in range(len(weights)):
        if weights[i] < best and nontrivial(g, i, pw):
            row = i
            best = weights[i]
    v = lift_combination(g, np.array([row, -1, -1, -1], np.int64), piv, free, n)
    preferred = np.arange(len(piv))
    if focused:
        count = 0
        for i in range(len(piv)):
            c = piv[i]
            if not (anchor[c // 64] & (np.uint64(1) << np.uint64(c % 64))):
                preferred[count] = i
                count += 1
        preferred = preferred[:count]
    ids, costs = four_shortlist(g, weights, pw, len(piv), 4, limit, preferred)
    return g, free, v, best, ids, costs


def projection_trial(
    hr, piv, n, qmap, anchor, limit, inds, lens, sp, ai, aj, ov, focused, sample_seed, polish_seed, incumbent
):
    """Search one information set with the four-row shortlist and polish its candidates.

    With `focused`, the shortlist keys use only pivot positions outside the support of `anchor`, the current best
    logical, when there are enough of them. The shortlist is drawn with `sample_seed`, and each candidate is polished
    with a seed derived from `polish_seed` and its rows, so its result does not depend on the other candidates.
    Returns (best vector, its weight, record); the record holds timings and, per candidate, its weight before and
    after polishing, whether it lies in the class of `anchor` and its overlap with `anchor`."""
    seed_search(sample_seed)
    started = time.perf_counter()
    g, free, v, best, ids, costs = projection_shortlist(hr, piv, n, qmap, anchor, limit, focused)
    sample_seconds = time.perf_counter() - started
    anchor_tag = logical_label(anchor, qmap)
    candidates = []
    polish_seconds = 0.0
    winning_arity = 1
    for position, j in enumerate(np.argsort(costs)):
        if costs[j] >= limit:
            continue
        vv = lift_combination(g, ids[j], piv, free, n)
        raw = int(costs[j])
        arity = int(np.sum(ids[j] >= 0))
        polish_draw = int(polish_seed)
        for information_row in ids[j]:
            if information_row >= 0:
                polish_draw = ((polish_draw ^ (int(information_row) + 1)) * 1664525 + 1013904223) & 0x7FFFFFFF
        seed_search(polish_draw)
        started = time.perf_counter()
        vv, wt = descent(vv, inds, lens, 20)
        vv, wt = pair_descent(vv, sp, lens, ai, aj, ov, 64)
        polish_seconds += time.perf_counter() - started
        wt = int(wt)
        intersection = sum((int(x) & int(y)).bit_count() for x, y in zip(vv, anchor))
        union = sum((int(x) | int(y)).bit_count() for x, y in zip(vv, anchor))
        same = bool(np.array_equal(logical_label(vv, qmap), anchor_tag))
        candidates.append(
            {
                "arity": arity,
                "raw": raw,
                "descended": wt,
                "same_class": same,
                "intersection": intersection,
                "union": union,
                "jaccard": intersection / max(1, union),
            }
        )
        if wt < best:
            v = vv
            best = wt
            winning_arity = arity
    record = {
        "focused": bool(focused),
        "incumbent": int(incumbent),
        "returned": int(best),
        "winning_arity": winning_arity,
        "improved": bool(best < incumbent),
        "four_improved": bool(best < incumbent and winning_arity == 4),
        "sample_seconds": sample_seconds,
        "polish_seconds": polish_seconds,
        "candidates": candidates,
    }
    return v, best, record


def solve(Hx, Hz, sector, ctx):
    h, s = (Hz, Hx) if sector == "X" else (Hx, Hz)
    h = np.ascontiguousarray(h, dtype=np.uint8)
    s = np.ascontiguousarray(s, dtype=np.uint8)
    n = h.shape[1]
    seed = int(getattr(ctx, "seed", 0) or 0) % (2**31 - 1)
    rng = np.random.default_rng(seed)
    streams = StageSeeds(seed)
    policy = ProjectionPolicy(seed, getattr(ctx, "projection_options", None))
    stage_seconds = {}
    completed_bases = 0
    projection_records = []
    projection_observer = getattr(ctx, "projection_observer", None)
    search_observer = getattr(ctx, "search_observer", None)

    def stage(name, fn, *args):
        seed_search(streams.next(name))
        started = time.perf_counter()
        result = fn(*args)
        stage_seconds[name] = stage_seconds.get(name, 0.0) + time.perf_counter() - started
        return result

    seed_search(streams.next("startup"))
    hp, hi, hl, hci, hcl = matrix_data(h)
    sp, inds, lens, sci, scl = matrix_data(s)
    order = traversal(hi, hl, hci, hcl, n, 0)
    g, f, weights, k = initialize_packed(hp, sp, n, order)
    if k <= 0:
        return
    h_rank = n - len(g)
    wpack = (n + 63) // 64
    qmap = np.zeros((n, (k + 63) // 64), np.uint64)
    qmap[f] = g[:, wpack:]
    v, best = scan(g, weights, wpack)
    bestv = v.copy()
    ctx.submit(unpack(v, n))
    if best <= 1:
        return
    v, w = stage("initial-polish", descent, v, inds, lens, 30)
    if w < best:
        best = w
        bestv = v.copy()
        ctx.submit(unpack(v, n))
    graphs = [combine_graph(hi, hl, hci, hcl, inds, lens, sci, scl), (hi, hl, hci, hcl), (inds, lens, sci, scl)]
    ai, aj, ov = stabilizer_pairs(sci, scl, len(lens))
    v, w = stage("initial-pair-polish", pair_descent, bestv, sp, lens, ai, aj, ov, 64)
    if w < best:
        best = int(w)
        bestv = v.copy()
        ctx.submit(unpack(v, n))
    restricted_rng = np.random.default_rng(seed ^ 0x38D71A)
    restricted_pending = iter(restrictions.domains(graphs, n, restricted_rng))
    restricted_groups = []
    restriction_cursor = 0

    def restricted_proposal(rv, weight, idx):
        nonlocal best, bestv
        if weight >= best + max(8, best // 4):
            return
        vv = restrictions.lift(rv, idx, n)
        if weight < best:
            best = int(weight)
            bestv = vv.copy()
            ctx.submit(unpack(vv, n))
        vv, weight = stage("restriction-polish", descent, vv, inds, lens, 20)
        vv, weight = stage("restriction-pair-polish", pair_descent, vv, sp, lens, ai, aj, ov, 64)
        if weight < best:
            best = int(weight)
            bestv = vv.copy()
            ctx.submit(unpack(vv, n))

    def prepare_restricted(idx):
        dim = len(idx)
        sub = np.ascontiguousarray(h[:, idx])
        sub = np.ascontiguousarray(sub[np.any(sub, axis=1)])
        rh, rp = rref(pack(sub), dim, restricted_rng.permutation(dim))
        rg, rf, rw = make_basis(rh, rp, dim, np.ascontiguousarray(qmap[idx]))
        if not np.any(rg[:, (dim + 63) // 64 :]):
            return
        if len(rg) <= 18:
            rv, weight = restrictions.enumerate_kernel(rg, (dim + 63) // 64)
        else:
            rv, weight = stage("restriction-collision", collision_scan, rg, rw, (dim + 63) // 64, rp, dim, dim + 1)
            restricted_groups.append([idx, rg, rf, rw, int(weight), 0, {tuple(rv)}])
        restricted_proposal(rv, weight, idx)

    restriction_start = ctx.elapsed()
    for idx in restricted_pending:
        if ctx.elapsed() - restriction_start > 0.015 or ctx.time_left() < 0.04:
            restricted_pending = iter([idx] + list(restricted_pending))
            break
        prepare_restricted(idx)
    # A short burst of pivot-exchange walks on the restricted codes: an exchange there is cheap, so the walks
    # visit many information sets per second.
    for batch in range(128):
        if not restricted_groups or ctx.elapsed() - restriction_start > 0.035 or ctx.time_left() < 0.04:
            break
        group = restricted_groups[batch % len(restricted_groups)]
        idx, rg, rf, rw, quality, calls, seen = group
        steps = min(1024, max(16, 400000 // max(1, len(rg) * rg.shape[1])))
        rv, weight = stage("restriction-walk", walk, rg, rf, rw, len(idx), steps, 0.0)
        if batch % 4 == 3:
            eligible = np.ones(len(idx), np.uint8)
            eligible[rf] = 0
            rv2, weight2 = stage(
                "restriction-collision",
                collision_scan,
                rg,
                rw,
                (len(idx) + 63) // 64,
                np.flatnonzero(eligible),
                len(idx),
                int(weight),
            )
            if weight2 < weight:
                rv, weight = rv2, weight2
        group[4] = min(quality, int(weight))
        group[5] += 1
        key = tuple(rv)
        if key not in seen:
            seen.add(key)
            restricted_proposal(rv, weight, idx)
    iteration = 0
    # candidate depths, one drawn at random per iteration (empirical)
    depths = np.array([2, 3, 4, 6, 8, 12, 16], dtype=np.int64)
    last_tabu = 0.0
    degree_h = hcl.astype(np.float64)
    degree_s = scl.astype(np.float64)
    degree_delta = degree_h - degree_s
    degree_variable = np.ptp(degree_delta) > 0
    spectra = None
    fold_rng = np.random.default_rng(seed ^ 0x5A17C9)
    folds = None
    fold_cursor = 0
    fold_calls = 0
    spectral_iteration = 0
    order_race = OrderRace()
    order_rng = np.random.default_rng(seed ^ 0x61D34F)
    diversity_rng = np.random.default_rng(seed ^ 0x3B7A29)
    order_parts = None
    even_allowed = ENABLE_DIVERSITY and parity_useful(g, weights, wpack, lens)
    even_hp = None
    even_rank = -1
    component_turn = False
    even_turn = False

    def information_set(order):
        nonlocal order_parts, even_hp, even_rank, component_turn, completed_bases
        if component_turn:
            if order_parts is None:
                order_parts = component_masks(graphs, n)
            component_turn = bool(order_parts)
            if component_turn:
                ranks = np.empty(n, np.float64)
                ranks[order] = np.arange(n, dtype=np.float64) / n
                part = order_parts[int(diversity_rng.integers(len(order_parts)))]
                ranks[part] -= 0.25
                order = np.argsort(ranks)
        search_hp = hp
        search_rank = h_rank
        if even_turn:
            if even_hp is None:
                even_hp = np.vstack((hp, pack(np.ones((1, n), np.uint8))))
            search_hp = even_hp
            search_rank = even_rank
        reduced, pivots = rref(search_hp, n, order, search_rank)
        completed_bases += 1
        if even_turn and even_rank < 0:
            even_rank = len(pivots)
        return reduced, pivots

    focused_calls = 0
    focused_gains = 0
    collision_calls = 0
    class_recurrence = 0.5

    def collision_search(hr, piv):
        nonlocal focused_calls, focused_gains, collision_calls
        focused = policy.choose(ctx.elapsed(), class_recurrence)
        if focused is None:
            return stage(
                "pair-only-pool",
                systematic_pool,
                hr,
                piv,
                n,
                qmap,
                best + max(8, best // 4),
                inds,
                lens,
                sp,
                ai,
                aj,
                ov,
                False,
            )
        collision_calls += 1
        focused_calls += int(focused)
        limit = best + max(8, best // 4)
        sample_seed = streams.next("projection-sample")
        polish_seed = streams.next("projection-polish")
        if projection_observer is not None:
            projection_observer(hr, piv, qmap, bestv, limit, sample_seed, polish_seed, float(class_recurrence))
        v, w, record = projection_trial(
            hr, piv, n, qmap, bestv, limit, inds, lens, sp, ai, aj, ov, focused, sample_seed, polish_seed, best
        )
        focused_gains += int(focused and w < best)
        record["recurrence"] = float(class_recurrence)
        projection_records.append(record)
        return v, w

    while ctx.time_left() > 0.025:
        if iteration % 16 == 15 and ctx.time_left() > 0.04:
            idx = next(restricted_pending, None)
            if idx is not None:
                prepare_restricted(idx)
            if restricted_groups:
                group = restricted_groups[restriction_cursor % len(restricted_groups)]
                restriction_cursor += 1
                idx, rg, rf, rw, quality, calls, seen = group
                if calls < 64 or quality < best + max(8, best // 4):
                    steps = min(1024, max(16, 400000 // max(1, len(rg) * rg.shape[1])))
                    rv, weight = stage("restriction-walk", walk, rg, rf, rw, len(idx), steps, 0.0)
                    group[4] = min(quality, int(weight))
                    group[5] += 1
                    key = tuple(rv)
                    if key not in seen:
                        if len(seen) >= 64:
                            seen.clear()
                        seen.add(key)
                        restricted_proposal(rv, weight, idx)
        if folds is None and ctx.elapsed() > 0.08:
            folds = []
            for hh, tags, masks, degree in stage("fold-discovery", discover, h, s, graphs, qmap, fold_rng):
                dim = hh.shape[1]
                fh, fp = rref(pack(hh), dim, np.arange(dim))
                fg, ff, fw = make_basis(fh, fp, dim, tags)
                if np.any(fg[:, (dim + 63) // 64 :]):
                    folds.append([fh, dim, tags, masks, n + 1, 0])
        if folds and (fold_calls < 64 * len(folds) or iteration % 8 == 7):
            fold = folds[fold_cursor % len(folds)]
            fold_cursor += 1
            if fold[5] < 64 or fold[4] <= best + max(8, best // 4):
                fh, dim, tags, masks = fold[:4]
                v, w = stage(
                    "fold-pool",
                    folded_trial,
                    fh,
                    dim,
                    tags,
                    masks,
                    fold_rng.permutation(dim),
                    wpack,
                    best + max(8, best // 4),
                    inds,
                    lens,
                    sp,
                    ai,
                    aj,
                    ov,
                )
                fold[4] = min(fold[4], int(w))
                fold[5] += 1
                fold_calls += 1
                if w < best:
                    best = int(w)
                    bestv = v.copy()
                    ctx.submit(unpack(v, n))
                if fold_calls < 64 * len(folds):
                    continue
        component_turn = ENABLE_DIVERSITY and ctx.elapsed() > 0.2 and iteration % 10 == 3
        even_turn = even_allowed and ctx.elapsed() > 0.2 and iteration % 10 == 8
        race_turn = False
        if degree_variable and iteration < 8:
            axis = degree_delta if iteration < 4 else (degree_h if iteration < 6 else degree_s)
            sign = 1.0 if iteration % 2 else -1.0
            order = np.argsort(sign * axis + rng.random(n) * float(rng.choice([1.0, 2.0, 4.0])))
            hr, piv = information_set(order)
            v, w = stage(
                "systematic-pool",
                systematic_pool,
                hr,
                piv,
                n,
                qmap,
                best + max(8, best // 4),
                inds,
                lens,
                sp,
                ai,
                aj,
                ov,
                ctx.elapsed() > 0.5,
            )
        elif ctx.elapsed() > 0.20 and iteration % 5 in (1, 3):
            if spectra is None:
                spectra = [stage("spectrum-" + str(i), modes, graph, n, 64) for i, graph in enumerate(graphs)]
            order = stage("order-race", order_race.next, graphs, spectra, n, order_rng, best)
            hr, piv = information_set(order)
            if iteration % 3 == 0 and ctx.elapsed() > 0.5:
                v, w = collision_search(hr, piv)
            else:
                v, w = stage(
                    "systematic-pool",
                    systematic_pool,
                    hr,
                    piv,
                    n,
                    qmap,
                    best + max(8, best // 4),
                    inds,
                    lens,
                    sp,
                    ai,
                    aj,
                    ov,
                    ctx.elapsed() > 0.5,
                )
            race_turn = True
        elif ctx.elapsed() > 0.20 and iteration % 2 == 1:
            if spectra is None:
                spectra = [stage("spectrum-" + str(i), modes, graph, n, 64) for i, graph in enumerate(graphs)]
            gi = spectral_iteration % 3
            ev, vec = spectra[gi]
            d = len(ev)
            cycle = spectral_iteration // 3
            if cycle < d:
                field = vec[d - 1 - cycle].copy()
                if cycle % 2:
                    field = -field
            else:
                low = int(rng.integers(d // 2, d))
                width = int(rng.choice([1, 2, 4, 8]))
                high = min(d, low + width)
                field = rng.normal(size=high - low) @ vec[low:high]
            field += rng.random(n) * 1e-10
            order = np.argsort(field)
            hr, piv = information_set(order)
            if spectral_iteration % 5 == 4:
                v, w = collision_search(hr, piv)
            else:
                v, w = stage(
                    "systematic-pool",
                    systematic_pool,
                    hr,
                    piv,
                    n,
                    qmap,
                    best + max(8, best // 4),
                    inds,
                    lens,
                    sp,
                    ai,
                    aj,
                    ov,
                    ctx.elapsed() > 0.5,
                )
            spectral_iteration += 1
        elif iteration % 32 == 0:
            hr, piv = stage("sparse-order", sparse_rref, hp, n, float(rng.choice([0.0, 0.5, 2.0])))
            completed_bases += 1
            v, w = stage(
                "systematic-pool",
                systematic_pool,
                hr,
                piv,
                n,
                qmap,
                best + max(8, best // 4),
                inds,
                lens,
                sp,
                ai,
                aj,
                ov,
                ctx.elapsed() > 0.5,
            )
        elif iteration % 16 == 0:
            v, w = stage("main-walk", walk, g, f, weights, n, 64, 0.8)
        else:
            depth = int(depths[rng.integers(len(depths))])
            mode = int(rng.choice(3, p=[0.15, 0.15, 0.7]))
            gi = 0 if rng.random() < 0.7 else int(rng.integers(1, 3))
            field = stage("heat-order", heat_field, *graphs[gi], n, depth, mode)
            order = np.argsort(field)
            hr, piv = information_set(order)
            if iteration % 3 == 0 and ctx.elapsed() > 0.5:
                v, w = collision_search(hr, piv)
            else:
                v, w = stage(
                    "systematic-pool",
                    systematic_pool,
                    hr,
                    piv,
                    n,
                    qmap,
                    best + max(8, best // 4),
                    inds,
                    lens,
                    sp,
                    ai,
                    aj,
                    ov,
                    ctx.elapsed() > 0.5,
                )
        if w < best + max(8, best // 4):
            v, w = stage("outer-polish", descent, v, inds, lens, 20)
            v, w = stage("outer-pair-polish", pair_descent, v, sp, lens, ai, aj, ov, 64)
        if w < best + max(8, best // 4):
            tag = logical_label(v, qmap)
            class_recurrence = 0.95 * class_recurrence + 0.05 * float(np.array_equal(tag, logical_label(bestv, qmap)))
        if race_turn and not component_turn and not even_turn and w <= n:
            order_race.observe(int(w))
        if w < best:
            best = int(w)
            bestv = v.copy()
            ctx.submit(unpack(v, n))
            if ctx.elapsed() - last_tabu > 0.25 and ctx.time_left() > 0.05 and len(lens) > 0:
                last_tabu = ctx.elapsed()
                tv, tw = stage("tabu-polish", tabu, bestv, inds, lens, sci, scl, n, 1000, 8, 2.0)
                tv, tw = stage("tabu-pair-polish", pair_descent, tv, sp, lens, ai, aj, ov, 64)
                if tw < best:
                    best = int(tw)
                    bestv = tv.copy()
                    ctx.submit(unpack(tv, n))
        if search_observer is not None:
            search_observer(
                iteration, ctx.elapsed(), v, int(w), bestv, int(best), float(class_recurrence), dict(streams.counts)
            )
        iteration += 1
    summary = {
        "class_recurrence": round(class_recurrence, 4),
        "collision_calls": collision_calls,
        "focused_calls": focused_calls,
        "focused_gains": focused_gains,
        "completed_bases": completed_bases,
        "iterations": iteration,
        "stage_seconds": stage_seconds,
        "projection_polish_seconds": sum(r["polish_seconds"] for r in projection_records),
        "projection_sample_seconds": sum(r["sample_seconds"] for r in projection_records),
        "projection_four_gains": sum(r["four_improved"] for r in projection_records),
        "order_samples": order_race.counts.tolist(),
    }
    ctx.log(summary)
    report = getattr(ctx, "projection_report", None)
    if report is not None:
        report(summary, projection_records)
