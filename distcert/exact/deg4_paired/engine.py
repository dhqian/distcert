"""The compiled depth-first proof search of deg4_paired.

walk proves one level below a SPLIT_SYM root over the qubit orbits. It branches on odd checks (SPLIT_CHECK), closes
nodes by CLOSE_STAB with one stabilizer, and closes near-packings by splitting on the qubits that the chosen odd checks
share (SPLIT_QUBIT) and writing CLOSE_PACK for the remaining child. Tree holds the tables and options, and learn turns
the votes of a training run into extra checks and a new header.
"""

import numpy as np
from numba import njit
from .branch import trivial, first, branch, write, write_pack, prepare as prepare_preview
from . import structure
from .structure import encode, header, layout, penalties, relations


@njit(inline="always")
def toggle(col, free, cols, edges):
    for idx in range(4):
        free[cols[col, idx]] ^= edges[col, idx]


@njit(inline="always")
def difference(odd, total, child, col, cols, flags):
    add = 15
    size = 0
    for idx in range(total):
        row = odd[idx]
        flag = flags[col, row]
        add ^= flag
        child[size] = row
        size += flag == 0
    while add:
        child[size] = cols[col, first(add)]
        size += 1
        add &= add - 1
    return size


@njit(cache=True, _nrt=False, no_cfunc_wrapper=True)
def walk(target, tables, stab, pivots, order, offsets, stack, price, output, stats, data, slots, aux):
    rows, cols, counts, flags, edges, joint, paths, initial = tables
    neighbors, costs, degrees, widths = stab
    state, active, totals, head, tail, chains, children, packs, selected, free, scores, graph, residual = stack
    depth = np.int64(state[0])
    cursor = 0
    visits = 0
    visit_limit = 120000 * (len(output) >> 18)
    while cursor < len(output) - 1024 and visits < visit_limit:
        if head[depth] == tail[depth]:
            if depth == 0:
                output[cursor] = 2
                return cursor + 1, 1
            if chains[depth]:
                cursor = write_pack(output, cursor, packs, depth, target - depth + 1)
            for idx in range(tail[depth]):
                toggle(children[depth, idx], free, cols, edges)
            depth -= 1
            col = selected[depth]
            for idx in range(4):
                scores[neighbors[col, idx]] -= costs[col, idx]
            continue

        slot = head[depth]
        if depth == 0 and slot:
            for idx in range(offsets[slot - 1] + 1, offsets[slot]):
                toggle(order[idx], free, cols, edges)
        col = children[depth, slot]
        head[depth] += 1
        if chains[depth]:
            output[cursor] = 18
            cursor = write(output, cursor + 1, col)
        toggle(col, free, cols, edges)
        selected[depth] = col
        child = depth + 1
        visits += 1
        total = difference(active[depth], totals[depth], active[child], col, cols, flags)
        if price[3] == 1:
            stats[head[0] - 1, 0] += 1
        if not total:
            if not trivial(pivots, selected, child, residual):
                output[cursor] = 3
                return cursor + 1, -child
            continue
        if child == target:
            continue
        closing = -1
        for idx in range(4):
            row = neighbors[col, idx]
            if scores[row] + costs[col, idx] >= widths[row]:
                closing = np.int64(row)
                break
        if closing >= 0:
            output[cursor] = 36
            output[cursor + 1] = 1
            cursor = write(output, cursor + 2, closing)
            stats[head[0] - 1, 1] += 1
            continue
        need = target - depth
        for idx in range(4):
            scores[neighbors[col, idx]] += costs[col, idx]
        length, row = branch(
            active[child],
            total,
            need,
            free,
            tables,
            packs[child],
            children[child],
            graph,
            price,
            data,
            slots,
            aux,
            scores,
            stab,
            child,
        )
        if row < 0:
            if not length:
                cursor = write_pack(output, cursor, packs, child, need)
        else:
            output[cursor] = 16
            cursor = write(output, cursor + 1, row)
        if not length:
            for idx in range(4):
                scores[neighbors[col, idx]] -= costs[col, idx]
            continue
        totals[child] = total
        head[child] = 0
        tail[child] = length
        chains[child] = row < 0
        depth = child
    state[0] = depth
    return cursor, 0


class Tree:
    def __init__(self, check, stabilizer, generators, orbits, priority=None):
        if priority is None:
            priority = np.zeros(len(orbits))
        self.order, self.offsets = layout(check, orbits, priority)
        self.generators = generators
        self.split = encode(19, len(generators), *range(len(generators)))
        self.tables = relations(check.rows, check.widths, self.order, 4)
        self.stab = penalties(stabilizer.rows, stabilizer.widths, self.order, 4)
        self.pivots = stabilizer.pivots
        self.output = np.empty(262144, np.uint8)
        self.even = check.full
        self.bound = 0
        # empirical settings of branch.py: weights of the branch cost, depth limits and switches of the packings
        self.price = np.array([4, 4, 16, 0, 0, 64, 20, 32, 0, 14, 64, 256, 0, 0], np.int64)
        self.data = structure.prepare(self.tables)
        self.aux = prepare_preview(self.tables)
        self.slots = np.zeros(128 + 64 * 64, np.int32)

    def learn(self):
        extras = structure.select(self.data, self.tables)
        self.header = header(self.order, len(self.tables[0]), self.generators, extras)
        self.price[3] = 6
        self.output = np.empty(8 << 20, np.uint8)

    def begin(self, target):
        self.target = target
        roots = len(self.offsets) - 1
        levels = target + 1
        head = np.zeros(levels, np.int32)
        tail = np.zeros_like(head)
        tail[0] = roots
        children = np.empty((levels, max(32, roots)), np.uint16)
        children[0, :roots] = self.order[self.offsets[:-1]]
        self.stats = np.zeros((roots, 5), np.int64)
        self.stack = (
            np.zeros(1, np.int64),
            np.empty((levels, len(self.tables[-1]) + 1), np.uint16),
            np.zeros_like(head),
            head,
            tail,
            np.zeros(levels, np.bool_),
            children,
            np.empty((levels, levels), np.uint16),
            np.empty(levels, np.uint16),
            self.tables[-1].copy(),
            np.zeros(len(self.stab[-1]), np.int16),
            np.empty(64, np.int64),
            np.empty(self.pivots.shape[1], np.uint64),
        )
        self.prefix = encode(1, target) + self.split

    def step(self):
        output = self.output[:262144] if self.prefix else self.output
        length, status = walk(
            self.target,
            self.tables,
            self.stab,
            self.pivots,
            self.order,
            self.offsets,
            self.stack,
            self.price,
            output,
            self.stats,
            self.data,
            self.slots,
            self.aux,
        )
        if status > 0:
            self.bound = self.target + (2 if self.even and self.target % 2 == 0 else 1)
        if self.price[3] == 1:
            self.prefix = None
            return b"", status
        body = self.output[:length].tobytes()
        if self.prefix:
            body = bytes(self.prefix) + body
            self.prefix = None
        return body, status

    def run(self, sector, target, ctx):
        self.begin(target)
        size = 0
        while ctx.time_left() > 0:
            body, status = self.step()
            size += len(body)
            if status < 0:
                ctx.submit(sector, self.stack[8][:-status].tolist())
            ctx.proof(sector, body)
            if status:
                return size
        return 0
