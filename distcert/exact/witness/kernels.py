"""Compiled kernels of the upper-bound search on bit-packed vectors.

They scan a kernel basis and sums of pairs of its vectors for light nontrivial logical operators, change the
information set by random pivot exchanges, lighten a candidate by adding one or two stabilizers (greedy descent and
tabu search), and derive column orders from heat diffusion on a Tanner graph.
"""

import numpy as np
from numba.extending import register_jitable
from numba import njit, types
from numba.extending import intrinsic
from .basis import rref, make_basis
from .orbit_search import expand_basis
from .systematic_search import parity_basis, pair_combinations, triple_combinations
from .systematic_search import lift_combination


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


@njit(cache=True, no_cfunc_wrapper=True)
def pack(a):
    m, n = a.shape
    b = np.zeros((m, (n + 63) // 64), np.uint64)
    for i in range(m):
        for j in range(n):
            if a[i, j]:
                b[i, j // 64] |= np.uint64(1) << np.uint64(j % 64)
    return b


@register_jitable(cache=True, no_cfunc_wrapper=True)
def nontrivial(g, i, w):
    for j in range(w, g.shape[1]):
        if g[i, j]:
            return True
    return False


@njit(cache=True, no_cfunc_wrapper=True)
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


@njit(cache=True, no_cfunc_wrapper=True)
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


@njit(cache=True, no_cfunc_wrapper=True)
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


@njit(cache=True, no_cfunc_wrapper=True)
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


@njit(cache=True, no_cfunc_wrapper=True)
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


@njit(cache=True, no_cfunc_wrapper=True)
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


@njit(cache=True, no_cfunc_wrapper=True)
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


@njit(cache=True, no_cfunc_wrapper=True)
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


@njit(cache=True, no_cfunc_wrapper=True)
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


@njit(cache=True, no_cfunc_wrapper=True)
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


@njit(cache=True, no_cfunc_wrapper=True)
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


@njit(cache=True, no_cfunc_wrapper=True)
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


@njit(cache=True, no_cfunc_wrapper=True)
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


@register_jitable(cache=True, no_cfunc_wrapper=True)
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


@njit(cache=True, no_cfunc_wrapper=True)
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


@njit(cache=True, no_cfunc_wrapper=True)
def folded_trial(hp, dim, tags, masks, order, w, limit, inds, lens, sp, ai, aj, ov):
    hr, piv = rref(hp, dim, order)
    gg, ff, ww = make_basis(hr, piv, dim, tags)
    eg, ew = expand_basis(gg, masks)
    return pool_scan(eg, ew, w, limit, inds, lens, sp, ai, aj, ov)


@njit(cache=True, no_cfunc_wrapper=True)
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
