"""Hand-off of the remaining levels of a lower-bound proof to specialised proof engines.

The exact search calls shells, regular, crossed, large_dual and small_orbits at fixed points of its level loop. Each
returns False unless the code has the structure that its engine (deg3_w6, heavy_columns, mixed_weight, stepped or
orbit_graph) needs. Otherwise the engine writes the certificates of the remaining levels, up to the best known upper
bound and within the time budget, under the symmetries and qubit orbits already computed for the sector, and the
function returns True.
"""

import numpy as np

from ..fiber_algebra import row_words
from . import mixed_weight, heavy_columns, orbit_graph, learned_checks, stepped, deg3_w6
from ..crowded import orbit_pairs
from .support import packed_basis, recurrent


class Lane:
    """Connects an engine to the proof of one sector: certificate output, witness submission and the time budget."""

    def __init__(self, proof):
        self.item = proof
        self.run = proof.run
        self.time_left = self.run.ctx.time_left

    def proof(self, data):
        self.run.ctx.proof(self.item.name, data)

    def submit(self, support):
        self.run.submit(self.item.side, support)

    def begin(self, header):
        """Start a new certificate in the stream, after an ABORT if a level is still open."""
        if self.item.state is not None:
            self.proof(b"\x03")
            self.item.state = None
        self.proof(header)


def partition(proof):
    """The orbits of the sector's symmetry group on the qubits, ordered by their smallest qubit."""
    roots, labels = proof.problem[0][2:4]
    groups = [np.flatnonzero(labels == index) for index in range(len(roots))]
    groups.sort(key=lambda group: group[0])
    return groups


def shells(proof):
    run = proof.run
    if (
        deg3_w6.mask_width(run.size) not in deg3_w6.WIDTHS[:2]
        or proof.state is not None
        or not hasattr(run.ctx, "incidence")
        or run.upper <= proof.bound
    ):
        return False
    sources = tuple(run.ctx.incidence(side)[3] for side in range(2))
    lane = Lane(proof)
    lane.elapsed = run.ctx.elapsed
    lane.upper_bound = run.upper
    deg3_w6.solve(*run.source, sources, proof.syms, partition(proof), lane)
    return True


def regular(proof):
    run = proof.run
    if (
        not proof.single_intersection
        or proof.step != 2
        or run.dual is None
        or (run.size + 63) // 64 != 4
        or len(proof.problem[0][2]) > 4
        or not np.all(run.degrees[0] == 5)
    ):
        return False
    check, stab = map(np.ascontiguousarray, run.source)
    plan = heavy_columns.prepare(check, stab, partition=(proof.syms, partition(proof)))
    if len(plan[2]) != 1 or not heavy_columns.five(plan[2][0]):
        return False
    lane = Lane(proof)
    lane.begin(plan[0])
    params = [heavy_columns.config(plan[2][0])]
    params[0][9] = 10
    bases = []
    while proof.bound < run.upper and lane.time_left() > 0:
        if not heavy_columns.level(lane, stab, bases, plan, int(proof.bound), params):
            break
        proof.bound += proof.step
    return True


def crossed(run):
    if run.size > 12 * 64 or not all(np.all(rows[:, 0] == 9) and recurrent(rows, cols) == 7 for rows, cols in run.adj):
        return False
    lanes = [Lane(item) for item in run.proofs]
    for lane in lanes:
        item = lane.item
        lane.engine = mixed_weight.Solver(run.source[item.side], run.source[1 - item.side], partition(item), item.syms)
    for lane in lanes:
        lane.begin(lane.engine.head)
    target = min(run.upper - 1, min(item.bound for item in run.proofs) + 1)
    while run.ctx.time_left() > 0:
        lane = min(lanes, key=lambda side: side.item.bound)
        if lane.item.bound >= run.upper:
            break
        level = int(min(run.upper - 1, max(target, lane.item.bound)))
        if lane.engine.layer(level, lane):
            lane.item.bound = level + 1
    return True


def orbit_search(check, stab, groups, syms):
    size = len(check[2]) - 1
    _, basis = packed_basis(row_words(*stab[:2], size), size)
    return orbit_graph.Search(check, stab, groups, syms, basis)


def large_dual(proof):
    run = proof.run
    if (
        run.dual is None
        or run.expanded
        or proof.step != 2
        or proof.side != 0
        or len(proof.problem[0][2]) * 8 >= run.size
        or not hasattr(run.ctx, "incidence")
    ):
        return False
    (rows, cols), (lines, dual) = run.adj
    degree = cols[:, 0].astype(np.int64)
    if (
        degree.min() < 5
        or not np.ptp(degree)
        or not np.all(degree % 2)
        or degree.max() < 8
        or degree.max() > 32
        or dual.shape[1] > 33
        or rows.shape[1] > 33
        or lines.shape[1] > 65
        or 15 * len(rows) ** 2 >= 500_000_000
    ):
        return False
    _, refs = orbit_pairs(cols, len(rows))
    if not len(refs) or len(refs) >= 64 * len(rows):
        return False
    overlap = int(degree @ (degree - 1)) / (2 * len(refs)) - 1
    if not 0.025 < overlap <= 0.18:
        return False
    check, stab = run.ctx.incidence(0), run.ctx.incidence(1)
    _, basis = packed_basis(row_words(*stab[:2], run.size), run.size)
    maximum = min(124, int(run.upper) - 1)
    engine = stepped.Prover(check, stab, partition(proof), proof.syms, basis, maximum, False)
    if not engine.wide or any(len(part[0][-1]) < 8 or len(part[0][-1]) == 16 for part in engine.parts.values()):
        return False
    lane = Lane(proof)
    lane.begin(engine.header)
    pending = bytearray()

    def emit(chunk):
        if not pending and len(chunk) >= 262144:
            lane.proof(chunk)
        else:
            pending.extend(chunk)
            if len(pending) >= 262144 or chunk in (b"\x02", b"\x03"):
                lane.proof(bytes(pending))
                pending.clear()
        if lane.time_left() <= 0:
            raise TimeoutError

    while proof.bound <= maximum and proof.bound < run.upper and lane.time_left() > 0:
        try:
            nodes = engine.level(int(proof.bound), emit)
        except TimeoutError:
            return True
        if nodes < 0:
            lane.submit(np.flatnonzero(engine.original == 1))
            break
        proof.bound += proof.step
        run.upper = min(run.upper, run.ctx.best_weight or run.upper)
    return True


def small_orbits(run):
    if (
        run.size > 16 * 64
        or run.upper > 124
        or not hasattr(run.ctx, "incidence")
        or any(len(rows) > 1024 or not rows[:, 0].min() for rows, cols in run.adj)
    ):
        return False
    lanes = [Lane(item) for item in run.proofs]
    scans = [run.ctx.incidence(side) for side in range(2)]
    for lane in lanes:
        item = lane.item
        groups = partition(item)
        if max(map(len, groups)) > 6:
            return False
        graph = orbit_search(scans[item.side], scans[1 - item.side], groups, item.syms)
        if not graph.small:
            return False
        graph.refresh(item.syms)
        lane.engine = graph
    for lane in lanes:
        lane.begin(lane.engine.head)
    lower = min(item.bound for item in run.proofs)
    shifted = False
    while lower < run.upper and run.ctx.time_left() > 0:
        if lower < 18:
            target = 17
        elif lower == 18:
            shifted = all(len(lane.engine.defs) for lane in lanes) and run.ctx.elapsed() < 1.0
            target = lower + int(shifted)
        elif shifted and run.ctx.elapsed() >= 3.0:
            shifted = False
            target = lower
        else:
            target = lower + 1
        for lane in lanes:
            item = lane.item
            level = int(min(run.upper - 1, target))
            if item.bound > level:
                continue
            graph = lane.engine
            if not len(graph.defs) and run.upper - level > 5 and run.ctx.elapsed() < 2.5:
                graph.samples = learned_checks.allocate(len(graph.tables[0]))
            nodes = graph.level(level, lane.proof)
            if nodes < 0:
                lane.submit(np.flatnonzero(graph.state))
            else:
                item.bound = level + 1
            if run.ctx.time_left() <= 0:
                return True
            if len(graph.samples[0]) and nodes >= 0:
                graph.shells(item.syms)
                lane.proof(graph.head)
        lower = min(item.bound for item in run.proofs)
    return True


def warmup(ctx):
    from ...incidence import scan

    stab, check = ctx.toy_codes()["steane"]
    groups = [[bit] for bit in range(check.shape[1])]
    solver = mixed_weight.Solver(check, stab, groups, [])
    solver.layer(2, ctx)
    rows, columns = solver.data[:2]
    recurrent(rows, columns)
    mixed_weight.select_shells(np.zeros((0, 10), np.int32), columns, np.zeros(0, bool), 1, 0)
    data = np.zeros(4, np.uint8)
    numbers = np.zeros(4, np.int32)
    heavy_columns.translate(data, 0, 0, data, numbers, numbers)
    plan = heavy_columns.prepare(check, stab, partition=([], groups))
    stage = plan[2][0]
    heavy_columns.generate(
        stage, heavy_columns.memory(stage), (heavy_columns.config(stage),), 2, data, 0, np.zeros(64, np.int64)
    )
    graph = orbit_search(scan(check), scan(stab), groups, [])
    graph.refresh([])
    graph.level(2, ctx.proof, direct=True)
    stab, check = ctx.toy_codes()["toric3"]
    size = check.shape[1]
    first, second = scan(check), scan(stab)
    _, basis = packed_basis(row_words(*second[:2], size), size)
    stepped.Prover(first, second, [list(range(size))], [], basis, 4, False).level(2, ctx.proof)
    deg3_w6.warmup(ctx)
