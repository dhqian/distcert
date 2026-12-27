"""Proof search for codes in which every qubit lies in four checks and four stabilizers.

It applies to codes with at most 1024 rows of weight at most eight, Tanner-graph automorphisms and no X-Z duality.
paired first advances the general search to a moderate level and then proves both sectors with engine.Tree,
alternating between them. train and reroot choose the order of the qubit orbits by short trial searches, and a
training run collects the votes from which structure.select picks the extra checks.
"""

import numpy as np
from . import engine
from .engine import Tree


class Checks:
    def __init__(self, matrix, links, pivots, even):
        self.matrix = matrix
        self.size = matrix.shape[1]
        self.rows = np.ascontiguousarray(links[:, 1:], dtype=np.uint16)
        self.widths = links[:, 0].copy()
        self.pivots = pivots
        self.full = even


def warmup():
    links = np.tile(np.array([4, 0, 1, 2, 3], np.int32), (4, 1))
    check = Checks(np.ones((4, 4), np.uint8), links, np.zeros((4, 1), np.uint64), True)
    tree = Tree(check, check, [], [[idx] for idx in range(4)])
    tree.price[3] = 1
    tree.begin(4)
    tree.step()
    tree.learn()


def eligible(run):
    return (
        not run.expanded
        and run.dual is None
        and bool(run.gens)
        and run.even[0] == run.even[1]
        and all(len(rows) <= 1024 and rows.shape[1] <= 9 and np.all(cols[:, 0] == 4) for rows, cols in run.adj)
        and all(np.array_equal(order, np.arange(run.size)) for order in run.orders)
    )


def sides_of(run):
    first, second = [Checks(run.source[side], run.adj[side][0], run.fac[side][0], run.even[side]) for side in range(2)]
    return [("X", first, second), ("Z", second, first)]


def root_groups(proof):
    roots, orbit = proof.problem[0][2:4]
    groups = [np.flatnonzero(orbit == idx) for idx in range(len(roots))]
    return sorted(groups, key=lambda group: group[0])


def order_priority(check, orbits):
    priority = np.zeros(len(orbits))
    matrix = check.matrix
    for idx, group_ids in enumerate(orbits):
        col = group_ids[0]
        incident = matrix[matrix[:, col] != 0]
        repeats = int((incident.sum(0) > 1).sum()) - 1
        priority[idx] = -0.025 * len(group_ids) * repeats
    return priority


def aligned(check, orbits, priority):
    order, offsets = engine.layout(check, orbits, priority)
    sequence = {members[0]: idx for idx, members in enumerate(orbits)}
    weights = np.zeros(check.size)
    matrix = check.matrix.astype(float)
    result = list(orbits)
    for step, col in enumerate(order[offsets[:-1]]):
        index = sequence[col]
        members = orbits[index].copy()
        best = int(np.argmax(weights[members]))
        members[0], members[best] = members[best], members[0]
        result[index] = members
        source = np.zeros(check.size)
        source[members[0]] = 0.5**step
        for iteration in range(3):
            source = matrix.T @ (matrix @ source) - 4 * source
        weights += source
    return result


def screen(check, stab, orbits, base, probe=11):
    tree = Tree(check, stab, [], orbits, base)
    tree.price[3:5] = 1, 2
    ceiling = 1 << 60
    best = base
    for index in range(len(orbits)):
        if base[index] < 0:
            continue
        priority = base.copy()
        priority[index] += check.size * 20
        tree.order, tree.offsets = engine.layout(check, orbits, priority)
        tree.begin(probe)
        _, status = tree.step()
        if status != 1:
            continue
        visits = tree.stats[:, 0]
        cost = visits.sum() + 0.5 * visits[0]
        if cost < ceiling:
            best = priority
            ceiling = cost
    return best


def reroot(check, stab, generators, orbits, probe=13):
    base = order_priority(check, orbits)
    prefixes = [()]
    winner = None
    ceiling = 1 << 60
    for step in range(2):
        choices = []
        for prefix in prefixes:
            for orbit in range(len(orbits)):
                if orbit in prefix or base[orbit] < 0:
                    continue
                order = prefix + (orbit,)
                priority = base.copy()
                for pos, index in enumerate(order):
                    priority[index] = check.size * (20 - pos * 5)
                trial = Tree(check, stab, generators, orbits, priority)
                trial.price[3] = 1
                trial.begin(probe)
                _, status = trial.step()
                if status != 1:
                    continue
                visits = trial.stats[:, 0]
                cost = visits.sum() + 0.25 * visits[0]
                choices.append((cost, order))
                if cost < ceiling:
                    winner = trial
                    ceiling = cost
        prefixes = [entry[1] for entry in sorted(choices)[:2]]
    return winner


def reset_trees(sides, generators, orbits, trees, ctx):
    for index, (sector, check, stab) in enumerate(sides):
        candidate = reroot(check, stab, generators, orbits)
        if candidate is None:
            continue
        previous = trees[index][1]
        candidate.price[4] = 6
        candidate.begin(16)
        for chunk in range(20):
            _, status = candidate.step()
            if status:
                break
        candidate.learn()
        candidate.bound = previous.bound
        trees[index] = (sector, candidate)
        ctx.proof(sector, candidate.header)


def train(check, stab, generators, orbits, target):
    priority = order_priority(check, orbits)
    if not check.full and len(orbits) <= 32 and check.size <= 512:
        priority = screen(check, stab, orbits, priority)
        orbits = aligned(check, orbits, priority)
    tree = Tree(check, stab, generators, orbits, priority)
    tree.price[3] = 1
    if not check.full:
        tree.price[4] = 4
    tree.begin(target)
    for chunk in range(4):
        _, status = tree.step()
        if status:
            break
    tree.learn()
    tree.price[4] = 5
    return tree


def opening(run, even):
    goal = 12
    for stage in range(2):
        for proof in run.proofs:
            if proof.bound >= min(run.upper, goal):
                continue
            proof.jump = max(0, goal - proof.step - proof.bound)
            while run.ctx.time_left() > 0:
                proof.advance(90000)
                if proof.state is None:
                    break
            if run.ctx.time_left() <= 0:
                return True
        if min(proof.bound for proof in run.proofs) >= run.upper:
            return True
        if stage == 0:
            volume = sum(proof.volume for proof in run.proofs)
            if min(proof.bound for proof in run.proofs) < goal or volume > 150000:
                break
            if even:
                goal = 18 if volume < 26000 else 16
            else:
                goal = 16 if volume < 82000 else 15
    return False


def together(trees, target, ctx):
    pending = list(trees)
    for sector, tree in pending:
        # empirical settings of branch.py for this stage
        tree.price[0] = 5
        tree.price[4] = 6
        tree.price[8:] = [9, 14, 64, 1024, 160, 1]
        tree.begin(target)
    size = 0
    while pending:
        next_round = []
        for sector, tree in pending:
            if ctx.time_left() <= 0:
                return 0
            body, status = tree.step()
            if status < 0:
                ctx.submit(sector, tree.stack[8][:-status].tolist())
            ctx.proof(sector, body)
            size += len(body)
            if not status:
                next_round.append((sector, tree))
        pending = next_round
    return size


def paired(run):
    ctx = run.ctx
    even = run.even[0]
    if opening(run, even):
        return
    if run.upper**2 > run.size:
        run.paired_heat()
    generators = run.proofs[0].syms
    orbits = root_groups(run.proofs[0])
    sides = sides_of(run)
    trees = []
    for proof, (sector, check, stab) in zip(run.proofs, sides):
        tree = train(check, stab, generators, orbits, 12 if even else 13)
        tree.bound = proof.bound
        trees.append((sector, tree))
        ctx.proof(sector, tree.header)
    volume = sum(proof.volume for proof in run.proofs)
    while ctx.time_left() > 0:
        for proof, (_, tree) in zip(run.proofs, trees):
            proof.bound = tree.bound
        bound = min(tree.bound for sector, tree in trees)
        upper = ctx.best_weight or run.upper
        if bound >= upper or bound >= 120:
            return
        goal = bound + 1
        if not even and bound == 16 and volume < 5000000:
            goal = 18
        elif not even and bound < 17 and volume < 5000000:
            goal = min(bound + 3, 17)
        elif not even and bound == 17 and volume < 10000000:
            goal = bound + 2
        elif not even and bound == 19 and upper - bound >= 4 and len(orbits) <= 32:
            reset_trees(sides, generators, orbits, trees, ctx)
        elif not even and bound == 20 and upper - bound >= 2 and volume * 2.95**2 < 11000000 * ctx.time_left():
            goal = bound + 2
        goal = min(goal, upper)
        if not even and goal in (18, 19) and all(tree.bound < goal for sector, tree in trees):
            volume = together(trees, goal - 1, ctx)
            if not volume:
                return
            continue
        volume = 0
        for sector, tree in trees:
            goal = min(goal, ctx.best_weight or upper)
            if goal <= tree.bound:
                continue
            target = goal - 1
            if tree.even and target % 2:
                target -= 1
            if not even and target in (17, 18):
                tree.price[0] = 5
                tree.price[8:] = [8, 14, 64, 1024, 160, 1]
            if target >= 19:
                tree.price[0] = 4
                tree.price[4] = target // 2 - 1
                tree.price[8:] = [(target + 1) // 2, 14, 64, 1024, 160, 1]
            size = tree.run(sector, int(target), ctx)
            if not size:
                return
            volume += size
