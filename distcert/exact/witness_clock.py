"""Time sharing between the proof search and the upper-bound witness search of the exact mode.

Combined wraps the search context: it keeps the best witness of each sector, caches the incidence structures of Hz
and Hx, and whenever the proof search writes certificate data it may advance the witness search of
witness.restartable (one Witness per sector) for a short slice, so that the witness search gets a bounded share
of the elapsed time.
"""

import time
import numpy as np
from .witness import restartable
from .incidence import scan


class Witness:
    probe_mode = "both"
    defer_startup_seed = True

    def __init__(self, parent, side):
        self.parent, self.side = parent, side
        self.used = 0.0
        self.start = None
        self.seed = (int(parent.ctx.seed) + 209458 + 263 * (side == "Z")) % (2**31 - 1)
        self.it = restartable.search(parent.hx, parent.hz, side, self)

    def submit(self, support):
        return self.parent.submit(self.side, support)

    @property
    def incumbent(self):
        return self.parent.best.get(self.side)

    def log(self, *args):
        pass

    def elapsed(self):
        return self.used + (time.perf_counter() - self.start if self.start is not None else 0.0)

    def time_left(self):
        return self.parent.ctx.time_left()

    def advance(self, end, need_first=False):
        self.start = time.perf_counter()
        try:
            while self.it is not None and self.time_left() > 0.004:
                if time.perf_counter() >= end and (not need_first or self.incumbent is not None):
                    break
                next(self.it)
        except StopIteration:
            self.it = None
        finally:
            self.used += time.perf_counter() - self.start
            self.start = None


class Combined:
    def __init__(self, hx, hz, ctx):
        self.hx, self.hz, self.ctx = hx, hz, ctx
        self.elapsed = ctx.elapsed
        self.time_left = ctx.time_left
        self.best = {}
        self.dual = False
        self.lanes = {s: Witness(self, s) for s in "XZ"}
        self.spent = 0.0
        self.turn = 0
        self.due = 0.18
        self.proof_run = None
        self.regular_dual = False
        self.component_sampler = None
        self.paired_pool = False
        self.blocked = 0.0
        self.scans = [None, None]

    def incidence(self, side):
        if self.scans[side] is None:
            self.scans[side] = scan((self.hz, self.hx)[side])
        return self.scans[side]

    def __getattr__(self, name):
        return getattr(self.ctx, name)

    def duality(self, image):
        if self.dual:
            return
        self.dual = True
        return self.ctx.duality(image)

    def submit(self, sector, support):
        w = len(support)
        if sector not in self.best or w < len(self.best[sector]):
            self.best[sector] = np.asarray(support, dtype=np.int32).copy()
            if self.ctx.best_weight is None or w < self.ctx.best_weight:
                return self.ctx.submit(sector, [int(q) for q in support])
        return False

    def submit_if_better(self, sector, support):
        return self.submit(sector, support)

    def opening(self, side, seconds):
        lane = self.lanes[side]
        lane.advance(time.perf_counter() + seconds, need_first=True)

    def restart(self):
        elapsed = self.ctx.elapsed()
        if elapsed < self.due or self.ctx.time_left() < 0.06:
            return
        if self.component_sampler is not None:
            allowance = min(0.35, 0.26 * elapsed) + min(4.0, 0.15 * elapsed)
            credit = min(0.012 + 0.003 * elapsed, 0.075, allowance - self.spent)
            while self.ctx.elapsed() - elapsed < credit and self.ctx.time_left() > 0.005:
                run = self.proof_run
                run.submit(0, self.component_sampler.sample(run.upper))
                self.turn += 1
            self.spent += self.ctx.elapsed() - elapsed
            self.due = self.ctx.elapsed() + 0.011
            return
        weight = self.ctx.best_weight
        if weight:
            if elapsed < 1.01 and weight**2 <= 2 * self.hx.shape[1]:
                return
            if self.proof_run is not None:
                lower = min(proof.bound for proof in self.proof_run.proofs)
                block_ready = (
                    getattr(self.proof_run, "paired_blocks", False) and elapsed >= 0.85 and 7 * lower >= 4 * weight
                )
                light_dual = self.regular_dual and elapsed >= 1.0 and weight**2 <= 1.7 * self.hx.shape[1]
                light_pair = not self.dual and not self.paired_pool and lower > 0 and weight**2 <= 2 * self.hx.shape[1]
                if light_dual or light_pair or block_ready or 5 * lower >= 4 * weight:
                    self.due = elapsed + 0.25
                    return
        sides = ["X"] if self.dual else ["X", "Z"]
        sides = [s for s in sides if self.lanes[s].it is not None]
        if not sides:
            return
        sides.sort(key=lambda s: len(self.best[s]) if s in self.best else 0)
        share = 0.16 if not weight or weight**2 >= self.hx.shape[1] else 0.095
        credit = share * elapsed - self.spent
        if self.paired_pool:
            credit += min(0.10 * elapsed, 0.5 * self.blocked)
        if credit < 0.002:
            self.due = elapsed + 0.02
            return
        s = sides[self.turn % len(sides)]
        lane = self.lanes[s]
        old = lane.used
        quota = min(0.016 + 0.002 * elapsed, 0.13, credit)
        lane.advance(min(time.perf_counter() + quota, self.ctx.deadline - 0.008))
        self.spent += lane.used - old
        self.turn += 1
        self.due = self.ctx.elapsed() + 0.025

    def proof(self, side, data):
        if self.paired_pool:
            start = self.elapsed()
            self.ctx.proof(side, data)
            self.blocked += max(0.0, self.elapsed() - start - 0.0005)
        else:
            self.ctx.proof(side, data)
        self.restart()

    def finish(self):
        self.ctx.log("witness turns", self.turn, round(self.spent, 4), self.ctx.best_weight)
