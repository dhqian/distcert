"""The compiled proof search of dense.

walk proves one level below a SPLIT_SYM root over the qubit orbits. At each node visit closes by CLOSE_STAB with one
stabilizer, or by CLOSE_TAIL when the remaining budget is at most two, tries a packing (packing.pack), and otherwise
branches on the odd check chosen by price or by a look-ahead estimate of the overlaps after each choice (preview).
Search builds the tables of one sector and yields the records of a level in chunks.
"""

from collections import namedtuple
import numpy as np
from numba.extending import register_jitable
from numba import njit
from .algebra import first, bit, popcount, packed, varint, header, order_for
from .packing import put, pack, workspace
from .preview import preview as dense_preview


Data = namedtuple(
    "Data", "deg checks width members bits rank order starts cost labels bloom sdeg stab inc weight base pivot compact"
)
State = namedtuple("State", "odd loc free load price residue")
Stack = namedtuple("Stack", "path children done length cursor ends stats volume")


@njit(cache=True, no_cfunc_wrapper=True)
def adjacency(rows, cols, sizes):
    out = np.empty((len(sizes), max(1, sizes.max())), np.int32)
    loc = np.zeros(len(sizes), np.int32)
    for idx in range(len(rows)):
        row = rows[idx]
        out[row, loc[row]] = cols[idx]
        loc[row] += 1
    return out


def prepare(matrix, stabilizer, basis, order, starts, slope):
    size = len(order)
    rank = np.argsort(order).astype(np.int32)
    deg = matrix.sum(0, dtype=np.int32)
    width = matrix.sum(1, dtype=np.int32)
    rows, cols = matrix.nonzero()
    checks = adjacency(cols, rows, deg)
    perm = np.argsort(rank[cols], kind="stable")
    members = adjacency(rows[perm], cols[perm], width)
    sdeg = stabilizer.sum(0, dtype=np.int32)
    weight = stabilizer.sum(1, dtype=np.int32)
    srows, scols = stabilizer.nonzero()
    stab = adjacency(scols, srows, sdeg)
    lead = np.full(len(weight), size, np.int32)
    np.minimum.at(lead, srows, rank[scols])
    inc = (
        (2 - (rank[:, None] == lead[stab.clip(0, len(weight) - 1)])).astype(np.int32)
        if len(weight)
        else np.zeros_like(stab)
    )
    cost = np.maximum(1, np.rint(2048 * 2.0 ** (-slope * deg))).astype(np.int32)
    tokens = np.random.default_rng(4).integers(1, 1 << 19, len(width), dtype=np.int32)
    labels = np.zeros(size, np.int32)
    np.bitwise_xor.at(labels, cols, tokens[rows])
    bloom = np.zeros(1 << 19, np.uint8)
    bloom[labels] = 1
    compact = np.full((size, 16), len(matrix), np.uint32)
    for slot in range(min(16, checks.shape[1])):
        valid = deg > slot
        compact[valid, slot] = checks[valid, slot]
    bits = packed(matrix)
    if bits.shape[1] < 12:
        bits = np.pad(bits, ((0, 0), (0, 12 - bits.shape[1])))
    return Data(
        deg,
        checks,
        width,
        members,
        bits,
        rank,
        order,
        starts,
        cost,
        labels,
        bloom,
        sdeg,
        stab,
        inc,
        weight,
        basis.rows,
        basis.pivot,
        compact,
    )


def setup(data, bound):
    size = len(data.deg)
    height = len(data.width)
    price = np.zeros(height, np.int32)
    for slot in range(data.checks.shape[1]):
        valid = data.deg > slot
        np.add.at(price, data.checks[valid, slot], data.cost[valid])
    state = State(
        np.empty(height, np.int32),
        np.full(height, -1, np.int32),
        np.full((size + 63) // 64, ~np.uint64(0), np.uint64),
        np.zeros(len(data.weight), np.int32),
        price,
        np.empty((size + 63) // 64, np.uint64),
    )
    levels = bound + 2
    stack = Stack(
        np.zeros(levels, np.int32),
        np.empty((levels, max(64, data.members.shape[1])), np.int32),
        np.empty((levels, 512), np.uint8),
        np.zeros(levels, np.int32),
        np.zeros(levels, np.int32),
        np.zeros(levels, np.int32),
        np.zeros((levels, 12), np.int64),
        np.zeros(len(data.starts), np.int64),
    )
    stack.ends[0] = len(data.starts) - 1
    return state, stack


@njit(inline="always")
def block_col(data, state, col, direction):
    state.free[col // 64] ^= bit(col)
    for slot in range(data.deg[col]):
        state.price[data.checks[col, slot]] -= direction * data.cost[col]


@njit(inline="always")
def flip(data, state, col, count, direction):
    for slot in range(data.deg[col]):
        row = data.checks[col, slot]
        index = state.loc[row]
        if index < 0:
            state.odd[count] = row
            state.loc[row] = count
            count += 1
        else:
            count -= 1
            move = state.odd[count]
            state.odd[index] = move
            state.loc[move] = index
            state.loc[row] = -1
    close = -1
    for slot in range(data.sdeg[col]):
        row = data.stab[col, slot]
        state.load[row] += direction * data.inc[col, slot]
        if state.load[row] >= data.weight[row]:
            close = row
    return count, close


@register_jitable(cache=True, no_cfunc_wrapper=True)
def nontrivial(data, state, path, depth):
    state.residue.fill(0)
    for idx in range(depth):
        col = path[idx]
        state.residue[col // 64] |= bit(col)
    for block in range(len(state.residue)):
        while state.residue[block]:
            row = data.pivot[64 * block + first(state.residue[block])]
            if row < 0:
                return True
            for offset in range(block, len(state.residue)):
                state.residue[offset] ^= data.base[row, offset]
    return False


@register_jitable(cache=True, no_cfunc_wrapper=True)
def tail(data, state, row, left, syndrome):
    if data.bloom[syndrome]:
        return False
    if left == 1:
        return True
    for slot in range(data.width[row]):
        col = data.members[row, slot]
        if data.bloom[syndrome ^ data.labels[col]]:
            return False
    return True


@register_jitable(cache=True, no_cfunc_wrapper=True)
def choose_row(data, state, temp, stack, depth, count, arity, mode):
    for idx in range(count):
        row = state.odd[idx]
        for slot in range(data.width[row]):
            temp.load[data.members[row, slot]] = 0
    for idx in range(count):
        row = state.odd[idx]
        for slot in range(data.width[row]):
            temp.load[data.members[row, slot]] += 1
    best = 1 << 50
    selected = -1
    if arity > 0:
        total = 0
        for idx in range(arity):
            col = stack.children[depth, idx]
            total += temp.costs[col, min(9, temp.load[col])]
        best = total * (mode % 10) // 4
    for idx in range(count):
        row = state.odd[idx]
        value = 0
        for slot in range(data.width[row]):
            col = data.members[row, slot]
            weight = temp.costs[col, min(9, temp.load[col])]
            if state.free[col // 64] & bit(col):
                value += weight
        if value < best:
            best, selected = value, row
    return selected


@njit(inline="always")
def estimate(data, state, temp, col, count):
    updated = 0
    for idx in range(count):
        row = state.odd[idx]
        if not (data.bits[row, col // 64] & bit(col)):
            temp.rows[updated] = row
            updated += 1
    for slot in range(data.deg[col]):
        row = data.checks[col, slot]
        if state.loc[row] < 0:
            temp.rows[updated] = row
            updated += 1
    contacts = 0
    triples = 0
    for block in range(len(state.free)):
        seen = np.uint64(0)
        pairs = np.uint64(0)
        multi = np.uint64(0)
        for idx in range(updated):
            places = data.bits[temp.rows[idx], block]
            multi |= pairs & places
            pairs |= seen & places
            seen |= places
        free = state.free[block]
        if block == col // 64:
            free ^= bit(col)
        contacts += popcount(pairs & free)
        triples += popcount(multi & free)
    return temp.discount[updated] * (2 + contacts + triples) ** 2


@register_jitable(cache=True, no_cfunc_wrapper=True)
def preview(data, state, temp, count):
    for idx in range(count):
        row = state.odd[idx]
        for slot in range(data.width[row]):
            temp.values[data.members[row, slot]] = -1.0
    minimum = 1.0e90
    chosen = state.odd[0]
    for idx in range(count):
        row = state.odd[idx]
        value = 0.0
        for slot in range(data.width[row]):
            col = data.members[row, slot]
            if state.free[col // 64] & bit(col):
                if temp.values[col] < 0:
                    temp.values[col] = estimate(data, state, temp, col, count)
                value += temp.values[col]
                if value >= minimum:
                    break
        if value < minimum:
            minimum = value
            chosen = row
    return chosen


@njit(cache=True, inline="always")
def visit(data, state, stack, temp, out, pos, depth, count, left, syndrome, close, options):
    stats = stack.stats[depth]
    if not count:
        stats[0] += 1
        if nontrivial(data, state, stack.path, depth):
            return -1, pos
        return 0, pos
    if left == 0:
        stats[0] += 1
        return 0, pos
    if close >= 0:
        out[pos] = 0x24
        out[pos + 1] = 1
        stats[1] += 1
        return 0, put(out, pos + 2, close)
    cheapest = state.odd[0]
    for idx in range(1, count):
        row = state.odd[idx]
        if state.price[row] < state.price[cheapest]:
            cheapest = row
    if left <= 2 and tail(data, state, cheapest, left, syndrome):
        out[pos] = 0x26
        stats[2] += 1
        return 0, put(out, pos + 1, cheapest)
    stack.length[depth] = 0
    arity = -1
    if state.price[cheapest] and left < min(count, 63):
        limit = min(data.width[cheapest], options[1])
        arity = pack(data, state, temp, stack, depth, min(count, 63), left, limit, options)
    if arity < 0 and options[2] < 0 and depth <= 3 and left >= 4 and state.price[cheapest] > 0:
        cheapest = dense_preview(data, state, temp, count)
    elif arity < 0 and depth <= options[2] and left >= 4 and state.price[cheapest] > 0:
        cheapest = preview(data, state, temp, count)
    elif options[2] < 0 and (arity < 0 or arity >= -options[2]):
        selected = choose_row(data, state, temp, stack, depth, count, arity, 1)
        if selected >= 0:
            cheapest = selected
            stack.length[depth] = 0
            arity = -1
    if arity >= 0:
        stats[3 + int(arity > 0)] += 1
        stats[5] += arity
        stats[6 if stack.done[depth, 0] == 32 else min(11, 6 + stack.done[depth, 1])] += 1
        return arity, pos
    arity = 0
    for idx in range(data.width[cheapest]):
        col = data.members[cheapest, idx]
        if state.free[col // 64] & bit(col):
            stack.children[depth, arity] = col
            arity += 1
    out[pos] = 0x10
    stats[7] += 1
    return arity, put(out, pos + 1, cheapest)


@njit(cache=True, no_cfunc_wrapper=True)
def walk(data, state, stack, temp, out, depth, count, syndrome, bound, options):
    pos = 0
    previous = 0
    while pos < len(out) - 1024:
        slot = stack.cursor[depth]
        if slot == stack.ends[depth]:
            if depth == 0:
                out[pos] = 2
                return pos + 1, -1, count, syndrome
            length = stack.length[depth]
            for idx in range(length):
                out[pos + idx] = stack.done[depth, idx]
            pos += length
            for idx in range(slot):
                block_col(data, state, stack.children[depth, idx], -1)
            depth -= 1
            col = stack.path[depth]
            count, close = flip(data, state, col, count, -1)
            syndrome ^= data.labels[col]
            if depth == 0:
                stack.volume[stack.cursor[0] - 1] += pos - previous
                previous = pos
                for idx in range(data.starts[stack.cursor[0] - 1] + 1, data.starts[stack.cursor[0]]):
                    block_col(data, state, data.order[idx], 1)
        else:
            if depth == 0:
                col = data.order[data.starts[slot]]
            else:
                col = stack.children[depth, slot]
                if stack.length[depth]:
                    out[pos] = 0x12
                    pos = put(out, pos + 1, col)
            stack.cursor[depth] += 1
            stack.path[depth] = col
            block_col(data, state, col, 1)
            count, close = flip(data, state, col, count, 1)
            syndrome ^= data.labels[col]
            depth += 1
            stack.length[depth] = 0
            arity, pos = visit(
                data, state, stack, temp, out, pos, depth, count, bound - depth, syndrome, close, options
            )
            if arity < 0:
                out[pos] = 3
                return pos + 1, -1 - depth, count, syndrome
            stack.cursor[depth] = 0
            stack.ends[depth] = arity
    stack.volume[stack.cursor[0] - 1] += pos - previous
    return pos, depth, count, syndrome


class Search:
    def __init__(
        self,
        matrix,
        stabilizer,
        basis,
        syms,
        groups,
        order_mode=-1,
        slope=0.5,
        denom=5,
        limit=16,
        dynamic=0,
        grow=0,
        stop=0,
        capacity=131072,
    ):
        order, starts = order_for(matrix, groups, order_mode)
        self.header = header(matrix, order, syms)
        self.root = b"\x13" + varint(len(syms)) + b"".join(map(varint, range(len(syms))))
        self.data = prepare(matrix, stabilizer, basis, order, starts, slope)
        self.temp = workspace(len(order), len(matrix))
        if dynamic < 0:
            self.temp.discount[:] = (2.0 ** (-slope)) ** np.arange(len(matrix) + 1)
        exponent = (2 * np.arange(10) - self.data.deg[:, None]) * slope
        self.temp.costs[:] = 100 + np.rint(1024 * 2.0**exponent)
        self.options = np.array([denom, limit, dynamic, grow, stop] + [0] * 15, np.int32)
        self.out = np.empty(capacity, np.uint8)

    def level(self, bound, fragment=False):
        data = self.data
        if len(data.weight) and data.weight.min() > 2 * bound:
            data = data._replace(sdeg=np.zeros_like(data.sdeg))
        state, stack = setup(data, bound)
        self.stack = stack
        self.witness = None
        prefix = b"" if fragment else b"\1" + varint(bound) + self.root
        depth = count = syndrome = 0
        while depth >= 0:
            output = self.out[:131072] if prefix else self.out
            end, depth, count, syndrome = walk(
                data, state, stack, self.temp, output, depth, count, syndrome, bound, self.options
            )
            if depth < -1:
                self.witness = stack.path[: -1 - depth].copy()
            if fragment and depth < 0:
                end -= 1
            yield prefix + self.out[:end].tobytes()
            prefix = b""
