"""Upper-bound search for one sector, written as a generator that yields between steps.

search looks for light nontrivial logical operators and reports each improvement through ctx.submit; the caller
interleaves its steps with other work. It samples information sets under many column orders and combines a few
systematic kernel vectors, searches restricted and symmetry-folded subcodes, and lightens candidates by adding
stabilizers. The logical class of every candidate is read exactly from its quotient label.
"""

import time
import numpy as np
from ...common.projection_control import StageSeeds, ProjectionPolicy
from .orders import OrderRace, component_masks, local_order, parity_useful, modes
from .shortlist import four_shortlist, multiprobe_shortlist
from .basis import matrix_data, traversal, initialize_packed, seed_search, combine_graph, rref
from .basis import make_basis
from numba import njit
from . import restriction_search as restrictions
from .systematic_search import parity_basis, lift_combination
from .orbit_search import discover, signatures, verify_edges, orbit_map, folded_data
from .orbit_search import structural_colors, refine
from .kernels import collision_scan, descent, folded_trial, heat_field, heat_order, nontrivial
from .kernels import pack, pair_descent, pair_scan, pool_scan, scan, scan_rref, sparse_rref
from .kernels import stabilizer_pairs, supports, systematic_pool, tabu, unpack, walk


ENABLE_DIVERSITY = False


@njit(cache=True, no_cfunc_wrapper=True)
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
        if ENABLE_DIVERSITY:
            component_masks([(hi, hl, hci, hcl), (hi, hl, hci, hcl), (si, sl, sci, scl)], n)
        seed_search(13)
        order = traversal(hi, hl, hci, hcl, n, 0)
        combine_graph(hi, hl, hci, hcl, si, sl, sci, scl)
        g, f, weights, k = initialize_packed(hp, sp, n, order)
        if k > 0:
            w = (n + 63) // 64
            scan(g, weights, w)
            qmap = np.zeros((n, (k + 63) // 64), np.uint64)
            qmap[f] = g[:, w:]
            v, _ = walk(g, f, weights, n, 4, 0.7)
            unpack(v, n)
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
            systematic_pool(hr, piv, n, qmap, n + 1, inds, lens, pack(s), ai, aj, ov, True)
            logical_label(v, qmap)
            projection_trial(hr, piv, n, qmap, v, n + 1, inds, lens, pack(s), ai, aj, ov, False, 13, 17, n + 1)
            projection_trial(hr, piv, n, qmap, v, n + 1, inds, lens, pack(s), ai, aj, ov, True, 13, 17, n + 1)
            projection_trial(hr, piv, n, qmap, v, n + 1, inds, lens, pack(s), ai, aj, ov, True, 13, 17, n + 1, True)
            collision_scan(gg, ww, w, piv, n, n)
            scan_rref(*sparse_rref(pack(h), n, 0.5), n, qmap)
            si, sl = supports(s)
            signatures(hi, hl, hci, hcl, si, sl, ci, cl, n, 0, 8)
            colors = structural_colors(hi, hl, hci, hcl, si, sl, ci, cl, n)
            refine(hi, hl, hci, hcl, si, sl, ci, cl, n, colors, 4)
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


@njit(cache=True, no_cfunc_wrapper=True)
def projection_shortlist(hr, piv, n, qmap, anchor, limit, focused, multiprobe=False):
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
    if multiprobe:
        ids, costs = multiprobe_shortlist(g, weights, pw, len(piv), 4, limit, preferred)
    else:
        ids, costs = four_shortlist(g, weights, pw, len(piv), 4, limit, preferred)
    return g, free, v, best, ids, costs


def projection_trial(
    hr,
    piv,
    n,
    qmap,
    anchor,
    limit,
    inds,
    lens,
    sp,
    ai,
    aj,
    ov,
    focused,
    sample_seed,
    polish_seed,
    incumbent,
    multiprobe=False,
):
    """Search one reduced basis for light combinations of up to four kernel vectors and polish them.

    Returns the lightest vector found, its weight and a record of the candidates. The shortlist and each
    candidate's polishing are seeded separately, so a candidate's result does not depend on the ones before it.
    """
    seed_search(sample_seed)
    started = time.perf_counter()
    g, free, v, best, ids, costs = projection_shortlist(hr, piv, n, qmap, anchor, limit, focused, multiprobe)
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


def search(Hx, Hz, sector, ctx):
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
    probe_mode = getattr(ctx, "probe_mode", None)

    def stage(name, fn, *args):
        seed_search(streams.next(name))
        started = time.perf_counter()
        result = fn(*args)
        stage_seconds[name] = stage_seconds.get(name, 0.0) + time.perf_counter() - started
        return result

    defer_startup_seed = getattr(ctx, "defer_startup_seed", False)
    if not defer_startup_seed:
        seed_search(streams.next("startup"))
    hp, hi, hl, hci, hcl = matrix_data(h)
    sp, inds, lens, sci, scl = matrix_data(s)
    yield
    if defer_startup_seed:
        seed_search(streams.next("startup"))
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
    yield
    v, w = stage("initial-polish", descent, v, inds, lens, 30)
    if w < best:
        best = w
        bestv = v.copy()
        ctx.submit(unpack(v, n))
    graphs = [combine_graph(hi, hl, hci, hcl, inds, lens, sci, scl), (hi, hl, hci, hcl), (inds, lens, sci, scl)]
    ai, aj, ov = stabilizer_pairs(sci, scl, len(lens))
    yield
    v, w = stage("initial-pair-polish", pair_descent, bestv, sp, lens, ai, aj, ov, 64)
    if w < best:
        best = int(w)
        bestv = v.copy()
        ctx.submit(unpack(v, n))
    incumbent = getattr(ctx, "incumbent", None)
    if probe_mode in ("anchor", "both") and incumbent is not None and len(incumbent) < best:
        bestv = np.zeros(wpack, np.uint64)
        for qubit in incumbent:
            bestv[qubit // 64] |= np.uint64(1) << np.uint64(qubit % 64)
        best = len(incumbent)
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
        yield
    # Pivot walks in the small restricted subcodes are cheap and visit many more information sets per second.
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
        yield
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
    probe_calls = 0
    probe_gains = 0
    focused_gains = 0
    collision_calls = 0
    class_recurrence = 0.5

    def collision_search(hr, piv):
        nonlocal focused_calls, focused_gains, collision_calls, probe_calls, probe_gains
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
        probe = probe_mode in ("probe", "both") and collision_calls % 2 == 1
        v, w, record = projection_trial(
            hr, piv, n, qmap, bestv, limit, inds, lens, sp, ai, aj, ov, focused, sample_seed, polish_seed, best, probe
        )
        probe_calls += int(probe)
        probe_gains += int(probe and record["four_improved"])
        focused_gains += int(focused and w < best)
        record["recurrence"] = float(class_recurrence)
        projection_records.append(record)
        return v, w

    while ctx.time_left() > 0.025:
        yield
        incumbent = getattr(ctx, "incumbent", None)
        if incumbent is not None and len(incumbent) < best:
            bestv = np.zeros(wpack, np.uint64)
            for qubit in incumbent:
                bestv[qubit // 64] |= np.uint64(1) << np.uint64(qubit % 64)
            best = len(incumbent)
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
            discovered = stage("fold-discovery", discover, h, s, graphs, qmap, fold_rng)
            yield
            for hh, tags, masks, degree in discovered:
                dim = hh.shape[1]
                fh, fp = rref(pack(hh), dim, np.arange(dim))
                fg, ff, fw = make_basis(fh, fp, dim, tags)
                if np.any(fg[:, (dim + 63) // 64 :]):
                    folds.append([fh, dim, tags, masks, n + 1, 0])
                yield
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
        "probe_calls": probe_calls,
        "probe_gains": probe_gains,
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
