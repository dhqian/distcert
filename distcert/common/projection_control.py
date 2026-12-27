"""Seed streams and the choice of four-row shortlists in the information-set searches.

StageSeeds derives a deterministic seed from the run seed, a stage name and the number of earlier calls of that
stage. ProjectionPolicy decides, for each collision search, whether to use only the single-row and pair
shortlist (None), a four-row shortlist keyed on all pivot positions (False) or one keyed on the pivot positions
outside the current best logical (True); with `adaptive`, the focused share grows with how often new candidates
fall in the class of the best logical.
"""

import zlib
import numpy as np

GLOBAL_PROJECTIONS = True
FOCUSED_PROJECTIONS = True
FIXED_FOCUSED_FRACTION = 0.5
RECURRENCE_ADAPTIVE = True
ACTIVATION_SECONDS = 0.5


class StageSeeds:
    def __init__(self, seed):
        self.seed = int(seed)
        self.counts = {}

    def next(self, stage):
        count = self.counts.get(stage, 0)
        self.counts[stage] = count + 1
        value = (self.seed ^ zlib.crc32(stage.encode("ascii")) ^ ((count + 1) * 0x9E3779B9)) & 0xFFFFFFFF
        value = ((value ^ (value >> 16)) * 0x85EBCA6B) & 0xFFFFFFFF
        return (value ^ (value >> 13)) & 0x7FFFFFFF


class ProjectionPolicy:
    def __init__(self, seed, options=None):
        options = options or {}
        self.global_enabled = bool(options.get("global", GLOBAL_PROJECTIONS))
        self.focused_enabled = bool(options.get("focused", FOCUSED_PROJECTIONS))
        self.adaptive = bool(options.get("adaptive", RECURRENCE_ADAPTIVE))
        self.fraction = float(options.get("fraction", FIXED_FOCUSED_FRACTION))
        if not 0.0 <= self.fraction <= 1.0:
            raise ValueError("focused fraction must lie in [0,1]")
        self.rng = np.random.default_rng(seed ^ 0x7D192B)

    def probability(self, elapsed, recurrence):
        if elapsed < ACTIVATION_SECONDS or not self.focused_enabled:
            return 0.0
        if not self.global_enabled:
            return 1.0
        return 0.1 + 0.8 * recurrence if self.adaptive else self.fraction

    def choose(self, elapsed, recurrence):
        draw = self.rng.random()
        if not self.global_enabled and (not self.focused_enabled or elapsed < ACTIVATION_SECONDS):
            return None
        return draw < self.probability(elapsed, recurrence)
