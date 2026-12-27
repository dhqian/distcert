"""General search of the exact mode: upper-bound witnesses and lower-bound certificates for both sectors.

Run holds the code (sparse tables of Hz and Hx, echelon forms, symmetries and a possible duality) and the best upper
bound, and runs the witness searches. Proof holds the proof of one sector: it chooses the qubit order, the kernel and
the extra checks, and writes the certificate level by level. run_solver, called by driver, interleaves the
witness searches with the proofs and passes some families of codes to the modules specialised for them.
"""

import gc
import numpy as np
from . import learn
from . import mixed_degree_setup
from . import pattern_opening
from . import mixed_degree
from . import pattern_continuation
from . import pattern_copies
from . import opening_masks
from . import coloring
from . import regular36_symmetric
from . import regular36_dual
from . import deg5_search
from . import deg4_late_levels
from . import deg4_paired
from . import asymmetric
from . import deg3_deg6_search
from . import dense
from . import copies
from . import grid_dual
from . import grid_shift
from . import class_split
from . import polish
from . import collisions
from . import large_levels
from . import packed_search
from . import unequal_rows
from .action import group, subgroups, cycle_colors
from .spread import heat, improve, explore, patch_search, subgraph, sample, project, anchored
from .spread import clustered, shared_seeds, diffuse
from .complete import complete, regularize, transpose
from .mask_choices import masks as pack_masks
from .perimeter import tables, distances, flux
from .kit import paired_blocks as block_pair, crowded, handoff
from .coloring import unique_rows
from .incidence import adjacency
from .witness_algebra import forward, sparse, factor, systematic, short_pairs, walk, even_kernel
from .mixed import repeat_order
from .slices import local, restrict, components, fold_component, small_words
from .trees import mask_storage
from .cover import deck, covering, translate, profiles
from .trees import varint, sequence, prepare, stack, expand, peel, mask_tables, proximity, triples
from .trees import orbit_order, weighted_order, adjacent_costs
from numba import njit
from .main_kernel import configure, rapid, compact, radial, narrow, narrow_memory, swap_tree, mend_tree
from .main_kernel import train_repairs, sampler, assemble, short_tree
from .main_kernel_packing import compile_rows


@njit(cache=True, no_cfunc_wrapper=True)
def distant(rows, cols, order, syms):
    roots, orbit = orbit_order(order, syms)
    size = len(cols)
    if len(roots) > 8:
        return order
    dist = np.full(size, size, np.int32)
    todo = np.empty(size, np.int32)
    todo[0] = roots[0]
    dist[roots[0]] = 0
    end = 1
    start = 0
    while start < end:
        col = todo[start]
        start += 1
        for idx in range(1, cols[col, 0] + 1):
            row = cols[col, idx]
            for pos in range(1, rows[row, 0] + 1):
                other = rows[row, pos]
                if dist[other] == size:
                    dist[other] = dist[col] + 1
                    todo[end] = other
                    end += 1
    key = orbit * (size + 1) - dist
    for idx in range(len(roots)):
        key[roots[idx]] = idx - 3 * size
    return np.argsort(key, kind="mergesort").astype(np.int32)


def make_header(order, checks, syms, extra):
    body = varint(len(order)) + varint(checks) + b"\x01" + sequence(order).tobytes()
    if len(extra):
        body += varint(len(extra))
        body += sequence(extra[np.arange(extra.shape[1]) <= extra[:, :1]]).tobytes()
    else:
        body += b"\x00"
    body += varint(len(syms))
    for img in syms:
        body += sequence(img).tobytes()
    body += bytes(6)
    return b"FDLB\x05" + len(body).to_bytes(4, "little") + body


@njit(cache=True, no_cfunc_wrapper=True)
def suffix_for(rows, orbit, count):
    result = np.zeros((count, len(rows)), np.uint32)
    for idx in range(len(rows)):
        for pos in range(1, rows[idx, 0] + 1):
            result[orbit[rows[idx, pos]], idx] |= 1 << (pos - 1)
    for step in range(count - 2, -1, -1):
        for idx in range(len(rows)):
            result[step, idx] |= result[step + 1, idx]
    return result


def screen(proof):
    data, cols, stabs, stabcols, span, tables = proof.problem
    reps = data[2]
    best = None
    limit = 32000
    cheap = proof.stretch and len(reps) * 32 < len(cols)
    pool = reps[cols[reps, 0] == 4] if cheap else reps
    samples = min(len(pool), 10)
    depth = 8 if cheap else 9
    if cheap and samples:
        starts = data[3][pool[np.arange(samples) * len(pool) // samples]]
        orders = coloring.plans(data[0], cols, reps, data[3], starts)
    for idx in range(samples):
        order = proof.order
        col = int(pool[idx * len(pool) // samples])
        if cheap:
            order = orders[idx]
        elif col != reps[0]:
            order = peel(proof.run.full[proof.side][0], cols, proof.syms, col)
        roots, groups = orbit_order(order, proof.syms)
        suffix = suffix_for(data[0], groups, len(reps))
        candidate = data[:2] + (roots, groups) + data[4:]
        masks = tables[:2] + (suffix,) + tables[3:]
        state = proof.allocate(len(cols), len(data[0]), len(stabs), depth)
        size, status = rapid(
            depth, proof.run.buf, candidate, cols, stabs, stabcols, span, masks, state, 5000, proof.mode
        )
        if status == 1 and size < limit:
            best = order
            limit = size if idx or cheap else int(size * 0.965)
        if status != 1 and not idx:
            return None
    return best


def trial_root(proof, cutoff=0.055):
    run = proof.run
    side = proof.side
    rows, cols = run.full[side]
    roots = proof.problem[0][2]
    best = None
    limit = 160000
    for first in roots:
        chosen = np.r_[first, roots[roots != first]].astype(np.int32)
        starts = np.r_[chosen, proof.order]
        key = distances(rows, cols, starts, int(cols[0, 0]))
        key[chosen] = np.arange(len(roots)) - len(roots)
        order = np.argsort(key, kind="stable").astype(np.int32)
        pilot = Proof(run, side, proof.syms, order=order)
        state = stack(run.size, len(rows), len(pilot.problem[2]), 12)
        size, status = expand(12, run.buf, *pilot.problem, state, 18000, pilot.mode)
        if status == 1 and size < limit:
            best, limit = pilot, size
        if run.ctx.elapsed() > cutoff:
            break
    return best


class Proof:
    header = staticmethod(make_header)

    def __init__(self, run, side, syms, bound=0, order=None):
        self.run = run
        self.side = side
        self.name = "XZ"[side]
        rows, cols = run.full[side]
        stabs, stabcols = run.full[1 - side]
        dense = (
            run.dual is not None
            and not run.expanded
            and run.even[side]
            and 5 <= cols[:, 0].min() <= cols[:, 0].max() <= 10
            and rows.shape[1] <= 15
        )
        syms = np.array(syms[:16], np.int32).reshape(-1, len(cols))
        initial = order is None
        self.fans = mixed_degree_setup.eligible(run, side, rows, cols, syms)
        self.repair = None
        self.sampling = False
        self.singletons = (
            run.dual is None
            and not run.expanded
            and not len(syms)
            and rows.shape[1] <= 10
            and cols[:, 0].min() == 1
            and cols.shape[1] <= 7
            and stabcols.shape[1] <= 11
            and np.ptp(rows[:, 0]) > 0
        )
        if initial:
            if (
                not run.expanded
                and run.dual is None
                and cols[:, 0].min() <= 2
                and cols.shape[1] <= 7
                and rows.shape[1] <= 10
                and np.ptp(rows[:, 0])
            ):
                scale = 1.0 if cols[:, 0].min() and all(mat[:, 0].min() for _, mat in run.full) else 0.5
                order = weighted_order(rows, cols, syms, 1.25 if self.singletons else scale, self.singletons)
            elif run.expanded and run.dual is None and len(syms) and len(cols) <= 4 * 64:
                order = packed_search.crowded(rows, cols, syms)
            else:
                order = peel(rows, cols, syms, -1)
                if dense and np.ptp(cols[:, 0]):
                    order = repeat_order(rows, cols, order)
            if run.crossed or self.fans:
                order = learn.contact_order(rows, cols, *orbit_order(order, syms))
            if cols[:, 0].min() == cols[:, 0].max() == 3 and stabs.shape[1] <= 7:
                order = distant(rows, cols, order, syms)
                if run.dual is not None and run.even[side] and np.all(stabcols[:, 0] == 3):
                    roots, _ = orbit_order(order, syms)
                    if len(roots) <= 8:
                        key = distances(stabs, stabcols, order, 3)
                        key[roots] = np.arange(len(roots)) - len(roots)
                        order = np.argsort(key, kind="stable").astype(np.int32)
        original = len(run.adj[side][0])
        self.split = b"\x13" + varint(len(syms)) + bytes(range(len(syms)))
        data = prepare(rows, cols, stabs, order, syms, run.rng.bit_generator.random_raw(len(rows)))
        if self.singletons:
            adjacent_costs(rows, cols, stabcols, data[3], data[6])
        echelon, marked, rank, tag, rev = run.fac[1 - side]
        masks = rows.shape[1] <= 32
        if masks:
            joint, edge, suffix, multiple = mask_tables(data[0], cols, data[3], data[2])
        else:
            joint = edge = suffix = np.empty((0, 0), np.uint32)
            multiple = False
        self.single_intersection = masks and not multiple
        self.bound = bound
        self.state = None
        self.cost = 0.0
        self.volume = self.growth = 0
        self.stream_buffer = None
        self.previous = 0.0
        self.rate = 0.0
        self.wide = rows.shape[1] > 12
        self.jump = False
        self.step = 2 if run.even[side] else 1
        minimum = cols[:, 0].min()
        maximum = cols[:, 0].max()
        stretch = (
            not run.expanded
            and run.dual is not None
            and self.step == 1
            and minimum == 3
            and maximum == 4
            and rows.shape[1] <= 9
            and len(rows) <= 1000
        )
        bonus = 8 if 3 <= minimum <= 5 and maximum <= 10 and rows.shape[1] < 16 else 0
        if minimum == 3 and maximum >= 5 and rows.shape[1] <= 11 and not multiple:
            bonus = 0
        limit = min(24, max(6, rows.shape[1] - 1))
        self.mode = 1000 * limit + 300 + bonus
        self.paired_four = False
        self.retry_levels = 0
        self.late = None
        self.switch_size = None
        if (
            not run.expanded
            and run.dual is not None
            and run.even[side]
            and 4 <= minimum <= maximum <= 10
            and 11 <= rows.shape[1] <= 15
            and len(rows) * run.size <= 12000000
            and side == 0
        ):
            self.switch_size = 5000000 if minimum == maximum else 24000000
        self.kernel = expand
        self.allocate = stack
        self.short = None
        self.short_source = None
        self.triple = False
        if maximum == 3 and minimum == 3 and stabs.shape[1] <= 7:
            self.mode = 1000 * limit + 100300
            if masks:
                self.kernel = triples
                self.triple = True
        elif maximum <= 4 and minimum >= 3 and maximum != minimum and not multiple:
            self.mode = 1000 * limit + 300
        if masks:
            self.mode += 1000000
            if minimum < maximum <= 10 or maximum <= 4 and minimum >= 4:
                self.mode += 2000000000
        pairs = np.empty((0, 0), np.int16)
        self.restore_pairs = False
        brisk = (
            run.dual is not None
            and not run.expanded
            and self.step == 1
            and 4 <= minimum < maximum <= 6
            and rows.shape[1] <= 8
            and len(rows) ** 2 < 1000000
        )
        if (stretch or brisk) and rows.shape[1] <= 8 and len(rows) ** 2 < 1000000:
            self.restore_pairs = True
            self.mode += 370000000 if stretch else 390000000
        elif masks and minimum >= 3 and minimum < maximum <= 6 and rows.shape[1] <= 8 and len(rows) ** 2 < 1000000:
            pairs = proximity(rows, cols, joint)
            self.mode += (37 if maximum <= 4 else 39) * 10000000
        if run.expanded:
            self.mode = 2001100300 + 1000 * limit
        elif masks and rows.shape[1] >= 16 and minimum >= 4:
            self.mode = 4001000300 + 1000 * limit + (3 if maximum <= 10 else 0)
        elif masks and minimum == maximum and minimum >= 5:
            self.mode = 4001000308 + 1000 * limit
        elif masks and minimum == maximum == 4 and len(rows) ** 2 < 1000000 and rows.shape[1] <= 13:
            pairs = proximity(rows, cols, joint)
            self.paired_four = run.dual is None
            self.mode = (271100300 if self.paired_four else 171000300) + 1000 * limit
        elif masks and run.dual is None and maximum <= 6 and 8 <= rows.shape[1] <= 10 and minimum >= 2:
            self.mode = 1100304 + 1000 * limit
        elif masks and maximum == minimum == 4:
            self.mode = 1000308 + 1000 * limit
        forecast = (
            not run.expanded
            and masks
            and rows.shape[1] >= 10
            and minimum >= 4
            and maximum <= 10
            and run.size <= 1024
            and self.mode // 1000000000 == 4
        )
        trim = (
            forecast
            and run.dual is None
            and not len(syms)
            and run.size <= 512
            and rows.shape[1] >= 16
            and maximum - minimum >= 3
        )
        tools = pack_masks(rows, 512 if trim else run.size, run.expanded or forecast)
        if forecast:
            self.mode += 40000000000
        self.deep_mode = 9001000303 + 1000 * limit if trim else None
        self.lean = trim or self.singletons or (run.expanded and not len(syms) and masks)
        self.preview_pair = trim
        if dense:
            deep = (21 if multiple else 175 if run.size <= 256 else 183) * 1000000000000 + 4001000300 + 1000 * limit
            if multiple and minimum < maximum:
                self.mode = 2001000308 + 1000 * limit
                self.deep_mode = deep
            else:
                self.mode = deep
        self.order, self.syms = order, syms
        if (
            masks
            and not run.expanded
            and run.dual is not None
            and self.step == 2
            and minimum == 3
            and rows.shape[1] <= 11
            and len(rows) ** 2 <= 9000000
        ):
            shells = tables(data[0], cols, order, edge, True, False)
            extra = shells[1]
            if maximum <= 5:
                pairs = proximity(rows, cols, joint)
                self.kernel = expand
                self.mode = 2171100300 + 1000 * limit
            elif maximum > 6:
                self.mode = 2001000308 + 1000 * limit
        else:
            shells = (np.empty((0, 2), np.int32), np.empty((0, 0), np.int32), np.empty((0, 0), np.uint16))
            extra = run.refs[side][original:]
        self.stretch = stretch
        self.linked = None
        self.prefix = b"" if stretch else make_header(order, original, syms, extra)
        self.initial_header = self.prefix
        self.problem = (
            data,
            cols,
            stabs,
            stabcols,
            (echelon, marked, rev),
            (joint, edge, suffix, pairs, run.refs[1 - side], tools, shells),
        )
        estimate = len(data[2]) * max(1, rows.shape[1] - 2) ** 2
        self.first = 3 if estimate > 40000 else (4 if self.step == 2 else 5)
        if self.singletons or trim:
            self.first = 6
        if run.expanded and not len(syms) and estimate < 65000:
            self.first = 11
        self.periphery = len(shells[0]) and 6 < maximum <= 10
        self.learning = int(run.crossed or (not stretch and bool(len(shells[0]))))
        if self.periphery:
            self.first = 8
            self.standard = self.kernel, self.problem, self.mode
            configure(self, -2, 0, 0)
        if self.paired_four and rows.shape[1] <= 10:
            self.standard = self.kernel, self.problem, self.mode
            configure(self, -1, 27, 0)
            self.first = 11 if self.step == 1 else 10
            self.floor, self.speed = (2.54, 31300000.0) if self.step == 1 else (2.64**self.step, 30000000.0)
        pilot = (
            initial
            and dense
            and not multiple
            and minimum == maximum
            and run.size <= 256
            and 2 <= len(data[2]) <= 4
            and run.upper > 12
        )
        self.early = pilot and minimum == 5 and forecast and len(rows) < 32768 and len(stabs) < 32768
        if pilot and not self.early:
            winner = trial_root(self)
            if winner is not None:
                self.__dict__.update(winner.__dict__)
                self.first = 12
        isolated = (
            minimum <= 2
            and run.dual is None
            and not run.expanded
            and maximum <= 6
            and any(mat[:, 0].min() == 0 for _, mat in run.full)
        )
        if rows.shape[1] <= 10 and len(rows) <= 1000 and self.step == 1 and isolated:
            self.standard = self.kernel, self.problem, self.mode
            configure(self, 4, 48, 56)
            self.floor, self.speed = 2.9, 23000000.0
            self.first = 9
        elif (
            rows.shape[1] <= 10
            and len(rows) ** 2 <= 1000000
            and maximum <= 10
            and self.step == 1
            and (run.expanded and len(syms) or minimum < maximum and minimum >= 2)
        ):
            self.use_rapid(minimum, maximum)
            if brisk and len(data[2]) <= 4:
                if not multiple and len(data[2]) > 1 and not np.ptp(rows[:, 0]):
                    if initial and cols[data[2][0], 0] < maximum:
                        order = order[np.argsort(-cols[order, 0], kind="stable")]
                        self.__init__(run, side, syms, bound, order)
                        return
                    self.repair = False
                self.first = 13
            if initial and run.dual is not None and minimum == 3 and maximum <= 4 and 6 <= len(data[2]) <= 64:
                choice = screen(self)
                if choice is not None and choice is not order:
                    self.__init__(run, side, syms, bound, choice)
                    return
            if stretch:
                guide = flux(data[0], cols, data[2], data[3])
                shells = tables(data[0], cols, order, edge, True, False, guide)
                self.prefix = self.initial_header = make_header(order, original, syms, shells[1])
                self.problem = (*self.problem[:-1], (*self.problem[-1][:-1], shells))
                kernel, base, mode = self.standard
                self.standard = kernel, (*base[:-1], (*base[-1][:-1], shells)), mode
                self.exchange = None
                if len(data[2]) * 32 < run.size:
                    self.first = 11

    def use_rapid(self, minimum, maximum):
        self.standard = self.kernel, self.problem, self.mode
        if self.run.expanded:
            configure(self, 1, 46, 54)
        elif minimum >= 4:
            configure(self, 1, 50, 54)
        elif minimum == 3 and maximum <= 4:
            configure(self, 4, 42, 56)
        elif minimum == 2:
            configure(self, 4, 48, 53)
        else:
            configure(self, 4, 42, 54)
        self.first = 8 if len(self.problem[0][2]) > 10 else 10
        if self.kernel is compact:
            self.first = 9
            self.floor = min(2.57, 2.46 + 0.013 * self.run.size / len(self.problem[0][2]))
            self.speed = 22000000.0
        elif self.run.expanded:
            self.floor, self.speed = 2.86, 14000000.0
        elif self.run.dual is not None:
            self.floor, self.speed = (2.23 if minimum <= 3 else 1.99), 31000000.0
        elif minimum <= 2:
            self.floor, self.speed = 2.10, 31600000.0
        else:
            self.floor, self.speed = 2.89, 26500000.0

    def advance(self, quota):
        run = self.run
        if self.state is None:
            self.spent = 0.0
            self.sent = 0
            target = min(run.upper - 1, self.bound + int(self.jump) if self.bound else self.first)
            self.jump = False
            if isinstance(self.late, crowded.Tree) and run.ctx.elapsed() >= 1.0:
                target = min(target, self.bound)
            if self.step == 2:
                target -= target & 1
            if self.late is None and target >= 10 and not getattr(self, "orbit_tested", False):
                self.orbit_tested = True
                self.late = crowded.make(self)
                if self.late is not None:
                    self.prefix = self.late.header
            if self.preview_pair and target >= 9 and self.late is None and asymmetric.eligible(run):
                self.late = asymmetric.make(run.source[self.side], run.source[1 - self.side])
                self.prefix = self.late.header
            elif (
                self.switch_size
                and self.late is None
                and target >= 16
                and self.bound >= 14
                and (five := deg5_search.make(self)) is not None
            ):
                self.late = five
                self.prefix = self.late.header
            elif self.switch_size and self.volume >= self.switch_size and self.late is None:
                self.late = deg4_late_levels.make(self, target) or large_levels.make(*run.source, self.syms)
                self.prefix = self.late.header
            elif isinstance(self.late, deg4_late_levels.Tree) and target > deg4_late_levels.MAX_LEVEL:
                self.late = large_levels.make(*run.source, self.syms)
                self.prefix = self.late.header
            pilot = (
                target == 16
                and self.learning == 1
                and self.bound
                and self.run.upper >= 22
                and self.single_intersection
                and learn.regular(self)
            )
            if self.learning and self.bound and not pilot:
                if self.fans:
                    mixed_degree_setup.advance(self, target)
                else:
                    learn.switch(self, target)
            elif (
                self.fans
                and self.kernel is mixed_degree_setup.odd_extra_kernel.expand
                and (self.volume > 10000000 or self.problem[-1][-1][7] & 16)
            ):
                mixed_degree_setup.reprice(self)
            if self.stretch and self.kernel is rapid and target >= 15:
                self.mode = 34056
            if (
                self.deep_mode is not None
                and self.bound
                and (self.volume >= 8000000 or self.deep_mode >= 10**12 and run.ctx.elapsed() >= 0.95)
            ):
                self.mode = self.deep_mode
                self.deep_mode = None
            self.target = target
            if self.kernel in (rapid, compact) or (self.kernel is expand and self.lean and self.volume < 3000000):
                if self.short_source is not self.problem:
                    self.short = narrow(self.problem)
                    self.short_source = self.problem
            else:
                self.short = None
                self.short_source = None
            if (
                self.stretch
                and self.short is not None
                and self.kernel is rapid
                and target >= 19
                and self.exchange is None
            ):
                data, cols, stabs, stabcols, span, layout = self.problem
                masks = compile_rows(data[0], cols, layout[1], layout[-1], 2)
                self.exchange = (*self.short[:-1], (self.short[-1], masks))
            if (
                self.stretch
                and self.short is not None
                and self.kernel is rapid
                and target == 17
                and self.linked is None
            ):
                layout = self.short[-1]
                links = layout[0] | (layout[3].astype(np.uint16) << 8)
                self.linked = (*self.short[:-1], (links, *layout[1:]))
            if self.sampling and self.kernel is rapid:
                self.repair, extra = assemble(self.repair)
                self.sampling = False
                self.prefix = make_header(self.order, len(self.problem[0][0]), self.syms, extra)
            elif (
                self.repair is False
                and self.kernel is rapid
                and self.short is not None
                and target == 18
                and run.ctx.elapsed() < 0.033
            ):
                self.repair = sampler(self.short)
                self.sampling = True
            elif (
                self.repair is False
                and self.kernel is rapid
                and self.short is not None
                and target >= 20
                and self.bound >= 17
            ):
                sample = min(self.bound - 1, 18)
                self.repair, extra, witness = train_repairs(self.short, run.buf, self.mode, sample)
                if witness is not None:
                    run.submit(self.side, witness)
                self.prefix = make_header(self.order, len(self.problem[0][0]), self.syms, extra)
            dims = run.size, len(run.full[self.side][0]), len(run.full[1 - self.side][0]), target
            if self.late is not None:
                self.state = self.late.level(int(target))
            else:
                self.state = self.allocate(*dims) if self.short is None else narrow_memory(*dims, self.kernel is expand)
                self.prefix += b"\x01" + varint(target) + self.split
        start = run.ctx.elapsed()
        if self.late is not None:
            block = next(self.state)
            status = int(self.late.done)
            if self.late.witness is not None:
                run.submit(self.side, self.late.witness)
                status = -1
        else:
            output = run.buf
            if self.repair and self.kernel is rapid:
                length, status = mend_tree(self.target, run.buf, *self.repair, self.state, quota, self.mode)
            elif self.stretch and self.kernel is rapid and self.target >= 19 and self.exchange is not None:
                length, status = swap_tree(self.target, run.buf, *self.exchange, self.state, quota, self.mode)
            elif self.target == 17 and self.kernel is rapid and self.linked is not None:
                length, status = short_tree(self.target, run.buf, *self.linked, self.state, quota, self.mode)
            else:
                if self.kernel is expand and run.dual is not None and self.sent >= 16 << 20:
                    if self.stream_buffer is None:
                        self.stream_buffer = np.empty(4 << 20, np.uint8)
                    output = self.stream_buffer
                    quota *= len(output) // len(run.buf)
                length, status = self.kernel(
                    self.target, output, *(self.short or self.problem), self.state, quota, self.mode
                )
            block = output[:length].tobytes()
            if status < 0:
                run.submit(self.side, self.state[6][:-status])
        self.sent += len(block)
        run.ctx.proof(self.name, self.prefix + block)
        self.spent += run.ctx.elapsed() - start
        self.prefix = b""
        if status:
            self.state = None
            if status > 0:
                self.previous = self.cost
                if self.previous:
                    power = self.step / (self.target + self.step - self.bound)
                    self.rate = (self.spent / self.previous) ** power
                    self.growth = (self.sent / max(1, self.volume)) ** power
                self.cost = self.spent
                self.volume = self.sent
                self.bound = self.target + self.step
                cutoff = 3600000 if self.paired_four else 4800000 if run.expanded else 64000000
                if self.kernel is compact:
                    if self.mode >= 10000:
                        self.retry_levels += 1
                    if self.volume > 8000000:
                        self.mode = 10000
                elif self.kernel is radial and self.volume > 240000 or self.kernel is rapid and self.volume > cutoff:
                    self.kernel, self.problem, self.mode = self.standard
                    if self.restore_pairs:
                        layout = self.problem[-1]
                        pairs = proximity(*run.full[self.side], layout[0])
                        self.problem = (*self.problem[:-1], (*layout[:3], pairs, *layout[4:]))
                    self.allocate = stack
                if run.expanded and self.kernel is expand and self.volume > 4800000:
                    self.mode = self.mode % 1000000000 + 7000000000
            else:
                self.first = self.bound


class Run:
    def __init__(self, hx, hz, ctx, lazy=False):
        self.ctx = ctx
        self.source = hz, hx
        self.rng = np.random.default_rng(ctx.seed)
        self.size = hx.shape[1]
        self.upper = self.size + 1
        lookup = getattr(ctx, "incidence", None)
        self.adj = [adjacency(lookup(side)) for side in range(2)] if lookup else [sparse(hz), sparse(hx)]
        self.full = self.adj
        self.refs = [np.empty((0, 12), np.int32)] * 2
        self.expanded = False
        self.crossed = False
        self.orders = [np.argsort(cols[:, 0], kind="stable").astype(np.int32) for rows, cols in self.adj]
        self.edges = sum(int(rows[:, 0].sum()) for rows, cols in self.adj)
        self.fac = [None, None]
        self.even = [False, False]
        if not lazy or self.edges <= 30000:
            self.eliminate(0)
        self.eliminate(1)
        self.buf = np.empty(262144, np.uint8)
        self.bases = [None, None]
        self.steps = 0
        self.gens = []
        self.dual = None
        self.patch = None
        self.rounds = 0
        self.coverage = None
        self.starts = None
        self.component_group = None
        self.degrees = [cols[:, 0].astype(np.float64) for _, cols in self.adj]

    def eliminate(self, side):
        if self.fac[side] is None:
            self.fac[side] = factor(self.adj[side][0], self.orders[side], self.rng.bit_generator.random_raw(self.size))
            self.even[side] = even_kernel(*self.fac[side][:2])

    def submit(self, side, support):
        if 0 < len(support) < self.upper + 32:
            support = improve(self.full[1 - side][0], np.asarray(support, np.int32), self.size)
            if len(support) < self.upper:
                self.upper = len(support)
                self.ctx.submit("XZ"[side], support.tolist())

    def basis(self, side):
        self.eliminate(side)
        basis, even = systematic(*self.fac[side][:3], self.orders[side], self.fac[1 - side][3])
        self.bases[side] = basis
        self.even[side] = even
        pair_work = len(basis[0]) * basis[0].size
        self.submit(side, short_pairs(basis, self.upper, pair_work < 3000000))

    def orbit_search(self, deadline):
        roots, orbit = self.proofs[0].problem[0][2:4]
        if len(roots) > 4:
            return
        for idx in range(len(roots)):
            for other in range(idx + 1):
                if idx != other and len(roots) <= 2:
                    continue
                chosen = np.flatnonzero((orbit == idx) | (orbit == other))
                if self.ctx.elapsed() > deadline:
                    return
                restrict(self, 0, chosen, 0)

    def symmetries(self):
        bound = 0
        mixed = None
        if not self.gens:
            enriched = regularize(self.adj)
            if enriched:
                self.full, self.refs = enriched
                self.expanded = True
                if self.size > 4 * 64:
                    self.starts = coloring.starts(self.full)
            if self.starts is None and (
                self.expanded
                or np.array_equal(self.full[0][1][:, 0], self.full[1][1][:, 0])
                or not unique_rows(*self.full[0], *self.full[1])
            ):
                self.gens, self.dual = group(self.full, self.expanded)
        if self.dual is not None:
            self.even[0] = self.even[1]
            if not getattr(self.ctx, "dual", False):
                self.ctx.duality(self.dual.tolist())
            if (
                getattr(self, "bundle", None) is not None
                and self.even[0]
                and self.upper > 12
                and self.bundle[3] == 3
                and mixed_degree_setup.eligible(self, 0, *self.adj[0], self.gens)
            ):
                mixed = mixed_degree.opening(self)
                if mixed is None and 6 < self.bundle[2] <= 9:
                    bound = pattern_opening.opening(self, make_header)
            if (
                getattr(self, "bundle", None) is not None
                and self.even[0]
                and self.upper > 10
                and self.bundle[3] == 4
                and not self.expanded
            ):
                bound = pattern_copies.prove(self, make_header)
        elif (
            not self.expanded
            and self.gens
            and not any(self.even)
            and all(
                3 == cols[:, 0].min() < cols[:, 0].max() <= 8
                and rows.shape[1] <= 11
                and len(rows) ** 2 <= 2500000
                and not np.ptp(rows[:, 0])
                for rows, cols in self.adj
            )
        ):
            syms = np.asarray(self.gens[:16], np.int32)
            roots, _ = orbit_order(self.orders[0], syms)
            self.crossed = 12 <= len(roots) <= 512 and len(roots) < self.size
        self.proofs = [Proof(self, side, self.gens) for side in range(1 if self.dual is not None else 2)]
        if hasattr(self.ctx, "proof_run"):
            self.ctx.proof_run = self
            self.ctx.regular_dual = self.dual is not None and all(not np.ptp(degree) for degree in self.degrees)
        if mixed is not None:
            proof = self.proofs[0]
            proof.bound, proof.volume = mixed
            if proof.bound and proof.bound < self.upper and proof.learning:
                if proof.periphery:
                    pattern_opening.train(proof, mixed_degree_setup)
                    mixed_degree_setup.install(proof, True)
                    mixed_degree_setup.reprice(proof)
                    if proof.bound == 18:
                        pattern_continuation.take_over(self, proof, Proof)
                elif proof.bound >= 16 and self.bundle[2] == 5:
                    current = proof.bound
                    proof.bound = 16
                    mixed_degree_setup.advance(proof, 18)
                    proof.bound = current
        if bound:
            proof = self.proofs[0]
            proof.bound = bound
            if bound == 14 and self.bundle[3] == 3:
                pattern_opening.train(proof, mixed_degree_setup)

    def search(self, scale):
        side = self.steps % len(self.proofs)
        self.steps += 1
        if self.bases[side] is None:
            self.basis(side)
        state = self.bases[side]
        steps = scale // state[0].size + 1
        ans = walk(state, self.upper, steps, int(self.rng.integers(1 << 31)))
        self.submit(side, ans)

    def joint(self):
        width = max(rows.shape[1] for rows, cols in self.adj)
        both = np.vstack([np.pad(rows, ((0, 0), (0, width - rows.shape[1]))) for rows, cols in self.adj])
        for side in range(2):
            ans = sample(both, self.fac[1 - side][3], self.orders[side], self.size + 1, self.size)
            self.submit(side, ans)
            if self.upper**2 < 2 * self.size:
                return True
        return False

    def spread(self, deadline, attempts):
        varying = np.ptp(self.degrees[0])
        for _ in range(attempts):
            if self.ctx.elapsed() >= deadline:
                break
            if deadline < 0.08 and self.proofs[0].preview_pair and self.upper**2 < 0.70 * self.size:
                break
            turn = self.rounds // len(self.proofs)
            side = self.rounds % len(self.proofs)
            self.rounds += 1
            degree = self.degrees[side]
            if len(self.proofs) == 2 and varying and not self.expanded and turn < 4 and degree.min() < 2:
                field = diffuse(*self.adj[side], self.rng.integers(self.size, size=2), 8, 0)
                field *= 1.0 + 0.04 * self.rng.random(self.size)
                score = degree + self.degrees[1 - side] - field / max(1.0e-12, field.max()) * 0.9
                perm = np.argsort(score).astype(np.int32)
                self.submit(side, sample(self.adj[side][0], self.fac[1 - side][3], perm, self.size + 1, self.size))
                continue
            if self.expanded:
                steps = 3 + (turn % 3)
                seeds = self.rng.integers(self.size, size=1)
                if not self.gens:
                    if self.coverage is None:
                        self.coverage = np.zeros((2, self.size))
                    seeds[0] = np.argmin(self.coverage[side] + self.rng.random(self.size) * 0.00001)
                    steps = 3 + ((self.rounds - 1) % 3)
                    if self.starts is not None and turn < min(48, self.size // 8):
                        seeds[0] = self.starts[side][turn]
                        steps = 4
                field = diffuse(*self.full[side], seeds, steps, 0)
                if self.coverage is not None:
                    self.coverage[side] += field
                perm = np.argsort(-field * (1.0 + 0.25 * self.rng.random(self.size))).astype(np.int32)
                support = sample(self.adj[side][0], self.fac[1 - side][3], perm, self.size + 1, self.size)
                self.submit(side, support)
                continue
            if (
                varying
                and len(self.proofs) == 2
                and (degree.mean() >= 8 or turn % 6 == 2 or degree.min() < 2 and turn < 6)
            ):
                mix = (0.3, 0.4, 0.5, 0.35, 0.25)[turn % 5] if degree.mean() >= 8 else -1.0
                jitter = 0.1 if mix > 0 and turn % 3 else 1.0
                score = degree - mix * self.degrees[1 - side] + jitter * self.rng.random(self.size)
                perm = np.argsort(score).astype(np.int32)
                support = sample(
                    self.adj[side][0], self.fac[1 - side][3], perm, self.upper, 216 if mix > 0 else self.size
                )
                self.submit(side, support)
                continue
            bias = int(bool(varying) and (turn % 3 == 1 or degree.mean() >= 5))
            steps = (8, 7, 14, 12, 18, 10)[turn % 6]
            sources = (5, 2, 7, 2, 15, 10)[turn % 6]
            graph = int(turn % 6 in (1, 2) and len(self.proofs) == 1)
            rank = self.fac[side][2]
            pairs = self.size if (self.size - rank) ** 2 * rank < 290000000 else 160
            heat(self, side, steps, sources, bias, pairs, graph)

    def paired_heat(self):
        stop = self.ctx.elapsed() + 0.007
        for turn in range(8):
            side = 1 - turn % 2
            start = self.rng.integers(self.size, size=1)
            field = diffuse(*self.adj[1 - side], start, 14, 0)
            order = np.argsort(field).astype(np.int32)
            self.submit(side, sample(self.adj[side][0], self.fac[1 - side][3], order, self.size + 1, self.size))
            if (turn >= 3 and self.upper**2 <= self.size) or self.ctx.elapsed() > stop:
                break

    def fold(self, deadline, products=False):
        gens = self.gens
        if products:
            inverses = [np.argsort(img) for img in gens[:5]]
            gens = [first[other] for first in gens[:5] for other in inverses + gens[:5]]
        for groups, count, order in subgroups(gens):
            if count**2 * len(self.adj[0][0]) > 180000000 or order >= self.upper:
                continue
            for side in range(len(self.proofs)):
                if self.ctx.elapsed() > deadline:
                    return
                ans = explore(
                    self.adj[side][0],
                    self.fac[1 - side][3],
                    groups,
                    count,
                    order,
                    self.upper,
                    80000,
                    int(self.rng.integers(1 << 31)),
                )
                self.submit(side, ans)

    def forecast(self, proof):
        now = self.ctx.elapsed()
        if proof.step != 1 or proof.bound < 8 or self.upper <= proof.bound + 1:
            return
        if not all(item.bound == proof.bound and item.step == 1 and item.growth for item in self.proofs):
            return
        volume = sum(item.volume for item in self.proofs)
        if (
            len(self.proofs) == 2
            and now < 1.0
            and self.upper > proof.bound + 2
            and all(item.kernel is compact and item.state is None and item.retry_levels == 0 for item in self.proofs)
            and volume > 10600000
            and now + volume * 2.75 / 1.0e7 > 3.0
            and now + volume * 4.65 / 6.4e6 < 10.5
        ):
            for item in self.proofs:
                item.mode = 10000
                item.jump = 1
            return
        if (
            len(self.proofs) == 2
            and 3.0 < now < 30.0
            and min(item.retry_levels for item in self.proofs) == 1
            and all(item.state is None for item in self.proofs)
        ):
            load = sum(max(item.cost, item.volume / 6.4e6) for item in self.proofs)
            if now + load * 2.75 > 30.0 and now + load * 2.95**2 < 99.0:
                for item in self.proofs:
                    item.jump = 1
            return
        growth = sum(item.volume * item.growth for item in self.proofs) / volume
        if (
            self.expanded
            and not self.gens
            and len(self.proofs) == 2
            and 3.0 < now < 9.0
            and 1.4 <= growth <= 2.1
            and self.upper > proof.bound + 2
            and all(
                item.kernel is expand and item.mode // 1000000000 == 7 and item.state is None for item in self.proofs
            )
        ):
            load = sum(max(item.cost, item.volume / 8.2e6) for item in self.proofs)
            if now + 2.25 * load > 10.0 and now + 5.76 * load < 31.5:
                for item in self.proofs:
                    item.jump = 1
            return
        if not 1.65 <= growth <= 4.8:
            return
        compute = sum(item.cost for item in self.proofs)
        if self.crossed and proof.bound >= 13:
            if self.upper - proof.bound == 2:
                predicted = max(compute, volume / 7.8e6) * min(growth, 3.5) ** 2
                if now + predicted < 31.0 or now + predicted * 1.35 > 76.0:
                    for item in self.proofs:
                        item.jump = 1
            return
        if self.expanded:
            cost = max(compute, volume / 7600000)
        else:
            cost = max(compute, volume / 10300000)
        paired = len(self.proofs) == 2
        if self.expanded and paired and not self.gens and now < 1.0:
            step = compute * max(2.1, growth)
            if now + step * growth < 1.03 and now + step * growth**2 >= 0.95:
                for item in self.proofs:
                    item.jump = 1
            return
        if self.expanded and paired and not self.gens and now < 10.0:
            return
        if self.expanded and paired and growth < 2.66 and proof.bound >= 13:
            if proof.bound % 2 == 0 and cost * growth**2 < 100 - now:
                for item in self.proofs:
                    item.jump = 1
            return
        for boundary, horizon in ((1, 3), (3, 10), (10, 30), (30, 100)):
            if now >= boundary:
                continue
            need = cost * growth**2
            if now + 0.85 * min(cost, compute * 1.1) * growth > boundary and now + need < 1.03 * horizon:
                for item in self.proofs:
                    item.jump = 1
            break

    def opening(self, proof):
        if (
            not proof.lean
            or len(self.proofs) != 2
            or proof.state is not None
            or not all(
                item.bound == proof.bound and item.lean and item.step == 1 and item.volume and item.state is None
                for item in self.proofs
            )
        ):
            return
        now = self.ctx.elapsed()
        total = sum(item.volume for item in self.proofs)
        skip = None
        if self.expanded and not proof.previous and now < 0.22:
            if total * 2.24**4 < 22100000 and now + total * 2.24**4 / 23500000 < 1.09:
                if (
                    self.size > 256
                    and all(item.kernel is expand for item in self.proofs)
                    and all(
                        len(rows) <= 1000 and rows.shape[1] <= 10 and 3 <= cols[:, 0].min() == cols[:, 0].max() <= 10
                        for rows, cols in self.full
                    )
                ):
                    skip = 3
                    for item in self.proofs:
                        item.standard = item.kernel, item.problem, item.mode
                        configure(item, 1, 48, 50)
                        item.floor, item.speed = 2.28, 22000000.0
        elif proof.preview_pair and proof.bound == 7 and now < 0.021 and total < 40000:
            skip = 2
        elif proof.preview_pair and proof.bound == 10 and now < 0.30:
            skip = int(
                now < 0.13
                and total < 1320000
                and self.upper >= 12
                and all(isinstance(item.late, asymmetric.Tree) and item.late.reused for item in self.proofs)
            )
        elif proof.singletons and proof.bound == 7 and now < 0.037 and total < 30500:
            skip = 5
        elif proof.singletons and proof.bound == 13 and now < 0.22:
            skip = 1
        if skip is not None:
            for item in self.proofs:
                item.jump = skip

    def lower(self, deadline, stop=None, pair_window=False):
        sampled = False
        while self.ctx.elapsed() < deadline:
            proof = min(self.proofs, key=lambda item: item.bound)
            if proof.bound >= self.upper:
                return True
            if stop is not None and proof.bound >= stop:
                return False
            if (
                proof.switch_size
                and proof.state is None
                and proof.bound == 16
                and proof.bound < self.upper
                and handoff.regular(proof)
            ):
                return True
            if self.edges > 42000 and proof.state is None and proof.bound == 18 and handoff.large_dual(proof):
                return True
            if (
                self.expanded
                and not self.gens
                and proof.bound >= 16
                and proof.state is None
                and packed_search.long_pair(self)
            ):
                return True
            pending = proof.singletons and proof.jump == 2
            if deadline > 0.1 and proof.state is None and self.ctx.elapsed() > 0.16 and not pending:
                self.forecast(proof)
            if (
                deadline > 0.1
                and self.ctx.elapsed() < 0.95
                and proof.state is None
                and proof.previous
                and not pending
                and proof.bound < self.upper - proof.step
                and proof.bound >= 8
                and all(item.bound == proof.bound and item.step == proof.step and item.previous for item in self.proofs)
            ):
                estimate = sum(item.cost * max(2.0, item.rate) ** 2 for item in self.proofs)
                margin = 0.93 if len(proof.problem[0][2]) > self.size // 2 else 0.69
                if proof.step == 1 and len(self.proofs) == 1 and not proof.wide:
                    margin = 0.92
                if proof.paired_four:
                    margin = 1.08 if self.upper - proof.bound <= 4 else 0.88
                if self.expanded and not self.gens and proof.cost > 0.015:
                    margin = 0.0
                if estimate < margin * (1.0 - self.ctx.elapsed()):
                    for item in self.proofs:
                        item.jump = item.step
            if (
                deadline <= 0.1
                and proof.state is None
                and proof.triple
                and proof.step == 2
                and proof.bound >= 10
                and proof.previous
                and len(self.proofs) == 1
                and proof.bound < self.upper - 2
            ):
                if proof.cost * max(5.0, proof.rate) ** 2 < 1.05 * (deadline - self.ctx.elapsed()):
                    proof.jump = 2
            if (
                deadline <= 0.1
                and proof.state is None
                and proof.step == 2
                and len(self.proofs) == 1
                and proof.bound >= 10
                and proof.previous
                and proof.bound < self.upper - 2
            ):
                now = self.ctx.elapsed()
                rate = max(4.5, proof.rate)
                cap = 16600000 if proof.triple else 29000000
                if (
                    now + proof.cost * rate * 0.72 > 0.1
                    and now + proof.cost * rate**2 < 0.91
                    and proof.volume * proof.growth**2 < cap
                ):
                    proof.jump = 2
            if (
                deadline <= 0.1
                and proof.state is None
                and proof.bound == 10
                and proof.step == 2
                and len(self.proofs) == 1
                and proof.periphery
                and proof.cost * 36 < deadline - self.ctx.elapsed()
            ):
                proof.jump = 2
            if (
                proof.paired_four
                and proof.step == 2
                and proof.state is None
                and proof.previous
                and 0.02 < self.ctx.elapsed() < 0.2
                and proof.bound < self.upper - 2
                and all(item.bound == proof.bound and item.step == 2 for item in self.proofs)
            ):
                predicted = sum(item.cost * max(5.0, min(7.5, item.rate)) ** 2 for item in self.proofs)
                if predicted < 1.12 * (1.0 - self.ctx.elapsed()):
                    for item in self.proofs:
                        item.jump = 2
            if (
                deadline <= 0.1
                and proof.bound == 12
                and proof.state is None
                and not proof.previous
                and all(
                    item.kernel is rapid and item.paired_four and item.step == 2 and item.bound == proof.bound
                    for item in self.proofs
                )
            ):
                volume = sum(item.volume for item in self.proofs)
                if volume * 5.4**3 < 4.1e6 and self.ctx.elapsed() < 0.025:
                    for item in self.proofs:
                        item.jump = 4
            if (
                deadline <= 0.1
                and proof.state is None
                and proof.step == 1
                and 5 <= proof.bound < self.upper - proof.step
                and all(item.bound == proof.bound and item.step == proof.step and item.previous for item in self.proofs)
            ):
                floor = 2.05
                estimate = sum(item.cost * max(floor, item.rate) ** 2 for item in self.proofs)
                if estimate < (0.52 if proof.wide else 0.94) * (deadline - self.ctx.elapsed()):
                    for item in self.proofs:
                        item.jump = item.step
                elif (
                    proof.wide
                    and len(self.proofs) == 2
                    and proof.bound >= 8
                    and estimate < 0.70
                    and sum(item.cost * item.growth for item in self.proofs) > 1.25 * (0.1 - self.ctx.elapsed())
                ):
                    for item in self.proofs:
                        item.jump = 1
            rapid_stream = all(item.kernel in (rapid, compact) for item in self.proofs)
            if (
                proof.state is None
                and proof.triple
                and proof.learning == 2
                and proof.target == 16
                and proof.step == 2
                and len(self.proofs) == 1
                and self.upper > 20
            ):
                enough = proof.problem[-1][5][0][0] >= 1024
                proof.jump = 2 if enough and proof.volume < 570000 and self.ctx.elapsed() < 0.17 else 0
            if (
                deadline <= 0.1
                and proof.state is None
                and proof.bound >= 9
                and self.upper >= proof.bound + 3
                and all(
                    item.singletons and item.step == 1 and item.bound == proof.bound and item.previous
                    for item in self.proofs
                )
            ):
                compute = sum(item.cost for item in self.proofs)
                volume = sum(item.volume for item in self.proofs)
                now = self.ctx.elapsed()
                if proof.bound == 9 and self.upper >= 13 and volume * 2.26**4 < 2300000 and now < 0.039:
                    for item in self.proofs:
                        item.jump = 3
                elif now + compute * 2.4**3 < 0.095 and now + compute * 2.1**4 > 0.1:
                    for item in self.proofs:
                        item.jump = 2
                elif now + compute * 1.9 >= 0.1 and now + compute * 2.58**3 < 0.92 and volume * 2.58**3 < 19000000:
                    for item in self.proofs:
                        item.jump = 2
                    if self.upper > proof.bound * 1.6:
                        return False
            early = deadline <= 0.1 and rapid_stream
            if (
                rapid_stream
                and proof.state is None
                and proof.bound >= 9
                and self.ctx.elapsed() < 0.93
                and not (proof.kernel is compact and proof.mode >= 10000)
                and all(item.bound == proof.bound for item in self.proofs)
            ):
                cost = sum(item.volume / item.speed for item in self.proofs)
                compute = sum(item.cost for item in self.proofs)
                if compute >= 0.018 and proof.previous:
                    rate = max(proof.floor, sum(item.growth for item in self.proofs) / len(self.proofs))
                    remaining = 0.96 - self.ctx.elapsed()
                    if self.expanded:
                        rate = 2.78
                    volume = sum(item.volume for item in self.proofs)
                    cap = 21800000 if proof.floor == 2.10 else 26300000
                    skip = 0
                    while (
                        (skip + 1) * proof.step < self.upper - proof.bound
                        and compute * rate ** (skip + 2) < remaining
                        and volume * (1 + rate ** (skip + 2)) < cap
                    ):
                        skip += 1
                    for item in self.proofs:
                        item.jump = skip * item.step
                    if (
                        proof.floor == 2.10
                        and self.upper >= proof.bound + 3
                        and len(self.proofs) == 2
                        and volume * 10.8 < 29000000
                        and self.ctx.elapsed() + compute * 10.0 < 0.88
                    ):
                        for item in self.proofs:
                            item.jump = 2
                elif early and (
                    proof.kernel is compact
                    or proof.paired_four
                    and proof.step == 1
                    or cost > 0.002
                    or (proof.previous or proof.floor in (2.9, 2.10))
                    and cost > 0.001
                ):
                    rate = sum(item.growth for item in self.proofs) / len(self.proofs)
                    rate = max(proof.floor, min(rate, proof.floor * 1.03))
                    remaining = 0.099 - self.ctx.elapsed()
                    skip = 0
                    while cost * rate ** (skip + 2) < remaining and (skip + 1) * proof.step < self.upper - proof.bound:
                        skip += 1
                    for item in self.proofs:
                        item.jump = skip * item.step
                    if (
                        len(self.proofs) == 2
                        and proof.bound == 10
                        and not proof.previous
                        and self.ctx.elapsed() < 0.021
                        and cost < 0.0027
                        and any(degree.min() == 0 for degree in self.degrees)
                    ):
                        for item in self.proofs:
                            item.jump = 3
                    if (
                        len(self.proofs) == 2
                        and all(item.floor == 2.10 for item in self.proofs)
                        and proof.bound == 9
                        and not proof.previous
                        and cost < 0.0021
                        and self.ctx.elapsed() < 0.026
                    ):
                        for item in self.proofs:
                            item.jump = 5
                if (
                    early
                    and self.crossed
                    and not proof.previous
                    and proof.floor == 2.89
                    and cost < 0.0021
                    and self.ctx.elapsed() < 0.020
                ):
                    for item in self.proofs:
                        item.jump = 3
            if (
                not early
                and not sampled
                and deadline <= 0.1
                and self.edges <= 30000
                and proof.state is None
                and not (proof.triple and self.dual is not None and self.upper**2 <= 1.7 * self.size)
                and proof.bound >= 8
                and self.upper > 1.35 * proof.bound
                and not self.expanded
                and all(item.bound == proof.bound and item.previous for item in self.proofs)
            ):
                remaining = deadline - self.ctx.elapsed()
                estimate = sum(item.cost * max(2.0, item.rate) for item in self.proofs)
                if remaining > 0.004 and estimate > 1.4 * remaining:
                    sampled = True
                    until = min(deadline - 0.001, self.ctx.elapsed() + 0.030)
                    if (
                        len(self.proofs) == 2
                        and all(item.singletons and item.state is None for item in self.proofs)
                        and self.upper**2 < self.size * 1.6
                    ):
                        polish.initialize(self)
                        polish.search(self, until, True)
                    else:
                        self.spread(until, 96)
            if (
                self.expanded
                and not self.gens
                and deadline <= 0.1
                and not sampled
                and proof.state is None
                and all(item.bound == proof.bound and item.volume for item in self.proofs)
                and self.ctx.elapsed() + 2.1 * sum(item.cost for item in self.proofs) > deadline
            ):
                sampled = True
                self.spread(deadline - 0.001, 96)
            if proof.lean and proof.bound and self.ctx.elapsed() < 0.30:
                self.opening(proof)
            if proof.stretch and proof.state is None and self.ctx.elapsed() < 0.2:
                large = len(proof.problem[0][2]) * 32 < self.size
                if not proof.bound and large and proof.first == 11 and self.ctx.elapsed() < 0.022 and self.upper > 16:
                    proof.first = 14
                elif proof.bound == 15 and large and proof.first == 14:
                    forecast = self.ctx.elapsed() + max(8.6 * proof.cost, proof.volume * 1.61e-7)
                    proof.jump = 2 if forecast < 0.092 and proof.volume < 410000 else 1
                elif proof.bound == 12 and large and proof.first == 11:
                    forecast = self.ctx.elapsed() + proof.volume * 43 / 34000000.0
                    proof.jump = 4 if forecast < 0.097 else 3
                elif proof.bound == 18 and large and proof.volume < 3700000 and self.upper >= 20:
                    proof.jump = 1
                elif proof.bound in (16, 17) and large and self.upper >= 20:
                    factor = 29 if proof.bound == 16 else 12.7
                    margin = 0.035 if proof.bound == 16 else 0.073
                    approved = proof.volume * factor < 27300000 and self.ctx.elapsed() < 0.123 and proof.cost < margin
                    proof.jump = (19 if approved else 18) - proof.bound
                elif proof.bound == 16:
                    proof.jump = min(2, proof.jump)
                elif proof.bound == 17 and proof.volume * 16 > 26800000:
                    proof.jump = min(1, proof.jump)
            if (
                self.dual is not None
                and proof.kernel is rapid
                and proof.floor == 1.99
                and proof.state is None
                and self.ctx.elapsed() < 0.14
            ):
                if (
                    proof.bound == 14
                    and proof.volume < 55000
                    and (self.ctx.elapsed() < 0.040 or proof.repair is False and self.ctx.elapsed() < 0.11)
                ):
                    proof.jump = 4
                elif proof.bound == 19:
                    if (
                        proof.repair is not None
                        and self.upper >= 23
                        and proof.volume < 2150000
                        and self.ctx.elapsed() < 0.125
                        and proof.cost < 0.084
                    ):
                        proof.jump = 3
                    else:
                        proof.jump = min(2, proof.jump)
            if proof.fans and proof.state is None:
                proof.jump = 0
                if mixed_degree_setup.opening(proof) and self.upper > 18:
                    proof.jump = 2
                if proof.periphery and proof.bound == 10:
                    proof.jump = 2 if proof.cost * 40 < 0.092 - self.ctx.elapsed() else 0
            batch = proof.paired_four or proof.kernel is rapid and (proof.first == 13 or self.crossed or proof.stretch)
            proof.advance(10000 if deadline <= 0.1 and not batch else 90000)
            if (
                proof.fans
                and proof.state is None
                and proof.bound == 18
                and proof.target == 16
                and pattern_continuation.take_over(self, proof, Proof)
            ):
                return True
            if (
                pair_window
                and proof.state is None
                and proof.previous
                and proof.volume >= 4000000
                and proof.cost * max(proof.rate, 2.0) > 1.0 - self.ctx.elapsed()
            ):
                return False
            if (
                proof.state is None
                and proof.bound in (18, 20)
                and proof.bound == proof.target + 2
                and self.upper - proof.bound >= 4
                and self.ctx.time_left() > 0.25
                and learn.regular(proof)
                and regular36_symmetric.take_over(self)
            ):
                return True
        return False


def warmup(ctx):
    grid_dual.warmup(ctx)
    grid_shift.warmup(ctx)
    block_pair.warmup(ctx)
    crowded.warmup(ctx)
    mixed_degree.warmup(ctx)
    deg4_paired.warmup()
    deg3_deg6_search.warmup()
    pattern_opening.warmup()
    pattern_continuation.warmup()
    pattern_copies.warmup()
    regular36_symmetric.warmup()
    regular36_dual.warmup(ctx)
    deg5_search.warmup()
    deg4_late_levels.warmup()
    packed_search.mixed.warmup(ctx)
    unequal_rows.warmup(ctx)
    class_split.warmup(ctx)
    hx, hz = ctx.toy_codes()["toric3"]
    asymmetric.warmup(hz, hx)
    list(large_levels.make(hz, hx, []).level(4))
    large_levels.routes(np.zeros((1, 5), np.int32), np.zeros((1, 1), np.uint32))
    run = Run(hx, hz, ctx)
    unique_rows(*run.adj[0], *run.adj[1])
    polish.tournament(*run.adj[0], np.array([0], np.int64))
    run.basis(0)
    run.symmetries()
    state = forward(run.adj[0][0], run.fac[1][3], run.orders[0])
    small_words(state, run.size + 1)
    project(run.adj[0][0], run.orders[0], run.fac[1][3], run.size)
    sources = collisions.pairs(np.arange(run.size, dtype=np.int32).reshape(1, -1))
    collisions.coverage(*run.adj[0], sources)
    polish.candidates(state, *run.adj[1], run.size + 1)
    collisions.join(state, 8, run.size + 1, 10000)
    dense.warmup(ctx)
    masks = np.empty((0, run.size), np.int32)
    packed_search.crowded(*run.adj[0], masks)
    weighted_order(*run.adj[0], masks, 1.0, False)
    repeat_order(*run.adj[0], run.orders[0])
    learn.contact_order(*run.adj[0], *orbit_order(run.orders[0], masks))
    distances(*run.adj[0], run.orders[0], 3)
    trained = Proof(run, 0, run.gens)
    mixed_degree_setup.warm(Proof(run, 0, run.gens))
    learn.attach(trained)
    learn.train(trained, 4, 0.3)
    trained.advance(100)
    sample_pair = np.ones((3, 6), np.uint8)
    dummy = Run(sample_pair, sample_pair, ctx)
    dummy.dual = np.arange(dummy.size, dtype=np.int32)
    tiny = Proof(dummy, 0, [])
    learn.attach(tiny)
    learn.enable(tiny)
    learn.arrange(*tiny.problem[2:4], tiny.order, tiny.problem[0][2], tiny.problem[-1][5][0], 6, 0.1)
    learn.train(tiny, 4, 0.3)
    tiny.learning = 0
    learn.deg3_w6_kernel.install(tiny)
    tiny.advance(1)
    complete(*run.adj[0])
    cycle_colors(*run.adj[0])
    transpose(run.adj[0][0], run.size)
    problem = run.proofs[0].problem
    coloring.plans(problem[0][0], problem[1], problem[0][2], problem[0][3], np.zeros(1, np.int32))
    adjacent_costs(*run.adj[0], run.adj[1][1], problem[0][3], problem[0][6].copy())
    tables(problem[0][0], problem[1], run.proofs[0].order, problem[-1][1], True, False)
    guide = flux(problem[0][0], problem[1], problem[0][2], problem[0][3])
    tables(problem[0][0], problem[1], run.proofs[0].order, problem[-1][1], True, False, guide)
    distant(problem[0][0], problem[1], run.orders[0], np.empty((0, run.size), np.int32))
    proximity(problem[0][0], problem[1], problem[-1][0])
    run.proofs[0].advance(100)
    short = narrow(problem)
    state = narrow_memory(run.size, len(problem[0][0]), len(problem[2]), 4, True)
    expand(4, run.buf, *short, state, 1, 1006300)
    pilot = Proof(run, 0, run.gens)
    pilot.use_rapid(3, 4)
    state = pilot.allocate(run.size, len(problem[0][0]), len(problem[2]), 4)
    rapid(4, run.buf, *pilot.problem, state, 1, pilot.mode)
    compact_problem = narrow(pilot.problem)
    train_repairs(compact_problem, run.buf, pilot.mode, 4)
    layout = pilot.problem[-1]
    extra = compile_rows(pilot.problem[0][0], pilot.problem[1], layout[1], layout[-1], 2)
    problem_swap = (*compact_problem[:-1], (compact_problem[-1], extra))
    state = narrow_memory(run.size, len(problem[0][0]), len(problem[2]), 4, False)
    swap_tree(4, run.buf, *problem_swap, state, 1, 34056)
    state = narrow_memory(run.size, len(problem[0][0]), len(problem[2]), 4, False)
    short_tree(4, run.buf, *compact_problem, state, 0, 34056)
    suffix_for(problem[0][0], problem[0][3], len(problem[0][2]))
    pilot.advance(100)
    small = Proof(run, 0, run.gens)
    run.expanded = True
    data, cols, stabs, stabcols, span, masks = small.problem
    small.problem = data, cols, stabs, stabcols, span, (*masks[:5], pack_masks(data[0], run.size, True), masks[6])
    small.use_rapid(3, 4)
    small.advance(100)
    problem_ebb = narrow(
        (data, cols, stabs, stabcols, span, (*masks[:5], pack_masks(data[0], run.size, True), masks[6]))
    )
    touch = opening_masks.incidence(problem_ebb[0][0], problem_ebb[1])
    opening_masks.advance(4, run.buf, problem_ebb, touch, narrow_memory(run.size, len(data[0]), len(stabs), 4, False))
    run.expanded = False
    wide = Proof(run, 0, run.gens)
    configure(wide, -2, 8, 0)
    wide.advance(100)
    triples(4, run.buf, *problem, stack(run.size, len(problem[0][0]), len(problem[2]), 4), 1, 1006300)
    run.search(100)
    components(*run.adj[0])
    parts = np.zeros(run.size, np.int32)
    graph, colors, ok = covering(run.adj[0][0], run.adj[1][0], parts, parts, 1, 1)
    translate(graph, colors, colors, 0, run.size)
    profiles(graph, colors, run.size, 1, 1)
    restrict(run, 0, np.arange(run.size), 100)
    explore(run.adj[0][0], run.fac[1][3], np.arange(run.size, dtype=np.int32), run.size, 1, run.size, 1, 22)
    subgraph(*run.adj[0], np.arange(run.size))
    heat(run, 0, 3, 1, 0, 40)
    shared_seeds(*run.adj[0], *run.adj[1], *problem[0][2:4])
    next(subgroups([np.arange(run.size, dtype=np.int32)[::-1].copy()]))
    run.basis(1)
    run.refs = [np.zeros((len(rows), 12), np.int32) for rows, cols in run.full]
    warm = packed_search.Engine(run.proofs[0])
    warm.prepare(2)
    warm.emit()
    warm = packed_search.Engine(run.proofs[0], width=12)
    warm.prepare(2)
    warm.emit()
    mask_storage.reserve(4096)
    prepare(
        *run.adj[0],
        run.adj[1][0],
        run.orders[0],
        np.empty((0, run.size), np.int32),
        np.zeros(len(run.adj[0][0]), np.uint64),
    )
    mask_tables(problem[0][0], problem[1], problem[0][3], problem[0][2])
    gc.collect()


def wide_component(run):
    for rows, cols in run.adj:
        degrees = cols[:, 0]
        if rows.shape[1] > 32 or rows[:, 0].mean() < 16 or degrees.min() < 5 or degrees.max() <= 1.3 * degrees.mean():
            return False
    return True


def grid_opening(run):
    ctx = run.ctx
    if (
        run.upper <= 6
        or any(run.even)
        or run.dual is not None
        or getattr(ctx, "dual", False)
        or not hasattr(ctx, "incidence")
        or ctx.elapsed() >= 0.060
        or not wide_component(run)
    ):
        return False
    xrows, zrows = ctx.incidence(1)[:2], ctx.incidence(0)[:2]
    image = grid_dual.find_from_csr(run.size, xrows, zrows)
    if image is None:
        return False
    ctx.duality(image.tolist())
    shift = grid_shift.from_csr(run.size, *xrows, *zrows)
    generators = [] if shift is None else [shift]
    proof = Proof(run, 0, generators, order=run.orders[0][::-1].copy())
    run.proofs = [proof]
    # Draw the random values that a proof of sector Z would have used, so that the later steps see the same
    # random stream as when both sectors are set up.
    run.rng.bit_generator.random_raw(len(run.full[1][0]))
    proof.first = 6 if generators else 5
    while ctx.elapsed() < 0.098:
        proof.advance(10000)
        if proof.state is None:
            if proof.bound != proof.target + 1 or run.upper <= proof.bound:
                break
            if generators:
                estimate = max(4 * proof.cost, 2e-7 * proof.volume)
                if proof.target >= 9 or ctx.elapsed() + estimate >= 0.098:
                    break
                continue
            if proof.target != 5:
                break
            estimate = max(8 * proof.cost, 6.5e-7 * proof.volume)
            proof.jump = run.upper > 7 and ctx.elapsed() + estimate < 0.098
    if proof.state is not None:
        ctx.proof(proof.name, b"\x03")
        proof.state = None
    return True


def wide_opening(run):
    if run.upper <= 6 or run.ctx.elapsed() >= 0.048 or any(run.even) or not wide_component(run):
        return
    first, second = run.proofs
    for proof in (first, second):
        if proof is second and run.ctx.elapsed() + first.cost > 0.097:
            second.first = 5
            return
        proof.first = 6
        while True:
            proof.advance(10000)
            if proof.state is None:
                if not proof.bound:
                    proof.first = 4
                    return
                break
            now = run.ctx.elapsed()
            if proof is first:
                if now < 0.072:
                    continue
                if now < 0.078:
                    first.first = second.first = 5
                else:
                    first.first = 4
            else:
                remaining = first.cost * max(0.0, 1.0 - second.sent / first.volume)
                if now < 0.084 or now + remaining < 0.098:
                    continue
                second.first = 5 if now < 0.089 else 4
            run.ctx.proof(proof.name, b"\x03")
            proof.state = None
            return


def run_solver(Hx, Hz, ctx):
    run = Run(Hx, Hz, ctx, lazy=True)
    if copies.prepare(run):
        return
    big = run.edges > 30000
    component = local(run, 0, 320000 if big else 1400000)
    if not component or run.upper > run.size:
        run.basis(0)
    if component:
        if big and run.upper**2 > run.size // 2:
            fold_component(run, 0, ctx.elapsed() + 0.008)
        if (
            big
            and run.size // 18 < run.upper**2 < run.size // 3
            and not (run.degrees[0].min() == 3 and run.upper**2 <= run.size // 10)
        ):
            patch_search(run, 0, ctx.elapsed() + 0.011, 8)
        run.gens, run.dual = deck(run.adj, run)
    if run.dual is None:
        run.eliminate(0)
    if big and not run.gens and not (component and grid_opening(run)):
        run.proofs = [Proof(run, side, [], order=run.orders[side][::-1].copy()) for side in range(2)]
        for proof in run.proofs:
            proof.first = 4
        if component:
            wide_opening(run)
        if run.lower(0.098):
            return
        for proof in run.proofs:
            if proof.state is not None:
                ctx.proof(proof.name, b"\x03")
    run.symmetries()
    if copies.repeated(run):
        return
    if learn.regular(run.proofs[0]) and run.upper > 14 and regular36_dual.opening(run):
        return
    paired = run.dual is None and all(proof.paired_four and proof.kernel is rapid for proof in run.proofs)
    light = (
        run.dual is None
        and not big
        and not run.expanded
        and run.upper**2 <= run.size
        and all(proof.kernel is rapid and proof.floor == 2.10 for proof in run.proofs)
    )
    if run.dual is None and not big and not paired and not light:
        run.basis(1)
    wide = run.degrees[0].mean() >= 8 and run.dual is None
    lane = (
        wide
        and not big
        and not run.expanded
        and not run.gens
        and not np.ptp(run.degrees[0])
        and not np.ptp(run.degrees[1])
        and run.upper**2 > 4 * run.size
    )
    if lane:
        ctx.opening("X", 0.014)
        run.upper = min(run.upper, ctx.best_weight or run.upper)
    if (
        run.dual is None
        and not run.expanded
        and not big
        and not wide
        and not light
        and np.ptp(run.degrees[0])
        and np.any(run.degrees[0] != run.degrees[1])
    ):
        for side in range(2):
            score = run.degrees[1 - side] - run.degrees[side]
            order = np.argsort(score, kind="stable").astype(np.int32)
            run.submit(side, sample(run.adj[side][0], run.fac[1 - side][3], order, run.size + 1, run.size))
    if paired:
        run.paired_heat()
        if deg4_paired.eligible(run):
            return deg4_paired.paired(run)
    elif (
        run.dual is not None
        and not big
        and dense.eligible(run)
        and collisions.eligible(run)
        and run.upper**2 > 2 * run.size
    ):
        collisions.search(run, 10)
    elif run.expanded:
        if run.gens:
            run.spread(ctx.elapsed() + 0.005, 72)
        else:
            run.spread(ctx.elapsed() + 0.010, 32)
    elif lane or (
        all(proof.kernel is rapid for proof in run.proofs)
        and run.upper**2 <= run.size * (1.0 if run.dual is None else 0.82)
    ):
        pass
    elif not component:
        regular = run.dual is not None and not np.ptp(run.degrees[0])
        if regular and run.degrees[0][0] >= 4:
            clustered(run, 0.035)
        run.orbit_search(min(0.064, max(0.024, ctx.elapsed() + 0.005)))
        ready = run.upper**2 <= run.size and run.degrees[0].max() == 3 and run.dual is not None
        if wide and np.ptp(run.degrees[0]) and run.size - run.fac[0][2] - run.fac[1][2] > 0:
            ready = run.joint()
        if not ready and regular and run.degrees[0][0] == 3:
            anchored(run, run.proofs[0].problem[0][2], 0, 12, False, run.size, 0.017)
        if regular and run.degrees[0][0] >= 4 and run.upper**2 <= run.size * 1.7:
            ready = True
        if not ready and run.upper * 14 > run.fac[0][2]:
            run.fold(ctx.elapsed() + 0.005)
            until = max(0.035 if wide else 0.023, ctx.elapsed() + 0.004)
            run.spread(min(0.050, until), 64 if wide else 14)
        if run.gens and not ready and run.upper**2 > run.size:
            run.fold(min(0.024, ctx.elapsed() + 0.003), True)
        stop = 0.009 if run.upper * 12 <= run.fac[0][2] else 0.015
        if run.bases[0][0].size <= 400 and run.degrees[0].min() >= 5:
            stop = 0.035
        if ready or run.dual is not None and run.degrees[0].max() == 3:
            stop = 0.0
        elif run.degrees[0].min() <= 3 and run.bases[0][0].size < 600:
            stop = min(stop, 0.010)
        while ctx.elapsed() < stop:
            run.search(350000)
    elif run.upper**2 * 2 > run.size and not big:
        if run.dual is not None and run.upper**2 > run.size * 0.8:
            until = max(ctx.elapsed() + 0.013, 0.029)
            roots = run.proofs[0].problem[0][2]
            roots = roots[np.argsort(-run.degrees[0][roots])]
            anchored(run, roots, 0, 5, True, 256, until, 0.42)
            for turn in range(12):
                if ctx.elapsed() > until or run.upper**2 < run.size * 0.42:
                    break
                heat(run, 0, 14, 7, 0, run.size, 1)
                if run.upper**2 < run.size * 0.4:
                    break
        else:
            run.spread(ctx.elapsed() + (0.016 if run.upper**2 > run.size * 0.85 else 0.006), 24)
    if run.dual is not None and dense.eligible(run):
        return dense.solve(run, Hx, Hz)
    if packed_search.eligible(run, compact):
        return packed_search.paired(run)
    if run.crossed and deg3_deg6_search.eligible(run, rapid):
        return deg3_deg6_search.paired(run)
    proof = run.proofs[0]
    if proof.early:
        opening_masks.opening(proof)
        if proof.bound >= run.upper:
            return
        selected = trial_root(proof, ctx.elapsed() + 0.055)
        if selected is not None:
            selected.bound = proof.bound
            selected.first = 12
            run.proofs[0] = selected
    if run.lower(0.099):
        return
    if class_split.take_over(run, Hx, Hz):
        return
    if wide and dense.eligible(run):
        return dense.solve(run, Hx, Hz)
    paired_pool = (
        not big
        and not run.expanded
        and run.dual is None
        and min(degree.min() for degree in run.degrees) == 1
        and all(rows.shape[1] <= 13 and cols.shape[1] <= 9 for rows, cols in run.adj)
        and run.upper > min(proof.bound for proof in run.proofs) * 1.6
    )
    if paired_pool:
        ctx.paired_pool = True
        if not hasattr(run, "polished"):
            polish.initialize(run)
        polish.search(run, 0.155)
    elif run.proofs[0].triple and run.dual is not None and run.upper**2 <= 1.7 * run.size:
        pass
    elif run.expanded and not run.gens:
        run.spread(ctx.elapsed() + (0.021 if run.upper**2 < 1.33 * run.size else 0.045), 128)
    elif (
        not big
        and run.upper > min(proof.bound for proof in run.proofs) * 1.6
        and not wide
        and not run.expanded
        and not run.proofs[0].paired_four
    ):
        run.spread(0.132, 80)
        run.fold(min(0.14, ctx.elapsed() + 0.008), True)
    elif component:
        patch_search(run, 0, 0.14, 64)
    if run.expanded and block_pair.take_over(run):
        return
    if not big and unequal_rows.eligible(run):
        return unequal_rows.paired(run)
    pending_pairs = run.component_group is not None and run.dual is not None and run.upper**2 > run.size // 3
    stream = None
    while ctx.time_left() > 0:
        begin = ctx.elapsed()
        tight = run.upper <= min(proof.bound for proof in run.proofs) * 1.55
        if pending_pairs and stream is None and not tight and 0.1 < begin < 0.96:
            proof = run.proofs[0]
            if (
                proof.state is None
                and proof.previous
                and proof.step == 2
                and proof.volume >= 4000000
                and proof.cost * max(proof.rate, 2.0) > 1.0 - begin
            ):
                stream = collisions.Stream(run)
                pending_pairs = stream.advance(min(0.98, begin + 0.20))
                continue
        if pending_pairs and not tight and begin >= 1.0:
            if stream is None:
                stream = collisions.Stream(run)
            pending_pairs = stream.advance(begin + 0.040)
            if run.lower(min(ctx.time_limit, ctx.elapsed() + 0.115)):
                return
            continue
        allowance = min(0.025 if tight else 0.05, (0.012 if tight else 0.12) * begin)
        if (
            0.2 < begin < 3
            and isinstance(run.proofs[0].late, deg5_search.Tree)
            and run.upper <= 2 * run.proofs[0].bound
        ):
            allowance = 0.0
        if (
            wide
            and run.upper**2 <= 2 * run.size
            or run.expanded
            and (run.gens or begin > 1.0)
            or begin > 0.25
            and tight
            or begin > 0.2
            and run.dual is not None
            and run.upper**2 <= 1.7 * run.size
        ):
            allowance = 0.0 if begin < 3 or tight else 0.004
        if run.dual is None and not run.expanded and run.upper**2 <= 2.0 * run.size and begin < 1.0:
            allowance = 0.008 if run.proofs[0].wide and not wide else 0.0
        if run.expanded and not run.gens:
            allowance = (
                (0.003 if run.upper**2 < 1.33 * run.size else 0.01) if begin < 1.0 else 0.028 if begin < 3.0 else 0.004
            )
        if run.proofs[0].triple and run.dual is not None and run.upper**2 <= 1.7 * run.size and begin < 1.0:
            allowance = 0.0
        if paired_pool and run.upper > min(proof.bound for proof in run.proofs) + 2:
            polish.search(run, begin + min(0.032, allowance))
            allowance = 0.0
        while ctx.elapsed() - begin < allowance:
            if run.expanded and not run.gens:
                run.spread(ctx.elapsed() + 0.004, 16)
            elif not big and run.steps % 3 != 2 and (wide or begin < 2):
                run.spread(ctx.elapsed() + 0.005, 24)
                run.steps += 1
            elif big and component and run.steps % 3 != 2:
                patch_search(run, 0, ctx.elapsed() + 0.005, 12)
                run.steps += 1
            else:
                run.search(1500000)
        window = pending_pairs and stream is None and not tight and begin < 0.96 and run.proofs[0].step == 2
        if run.lower(min(ctx.time_limit, ctx.elapsed() + min(0.45, 0.75 * begin)), pair_window=window):
            return
