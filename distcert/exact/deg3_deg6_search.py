"""Proof search for codes whose qubits have degree three or six, with extra checks learned from a trial run.

walk branches on odd checks and qubits and closes nodes by packing (pack, cover). Where two packed checks meet at a
qubit of degree three, mend can replace one of them by its sum with the third check at that qubit. Stream runs walk on
a trial level without writing it, counting how often each such sum would have helped, turns the most frequent ones
into extra checks (select), and then writes the levels one at a time. paired first advances the proofs of both sectors
for a few levels and then continues with one Stream per sector, always extending the sector with the lower bound.
"""

import numpy as np
from numba.extending import register_jitable
from numba import njit
from numba.core import types
from numba.extending import intrinsic
from .trees import varint
from .kit import handoff


@intrinsic
def pop(typingctx, value):
    def generate(context, builder, sig, args):
        return builder.ctpop(args[0])

    return types.uint64(types.uint64), generate


@intrinsic
def low(typingctx, value):
    def generate(context, builder, sig, args):
        return builder.cttz(args[0], context.get_constant(types.boolean, False))

    return types.int64(types.uint64), generate


@njit(cache=True, no_cfunc_wrapper=True)
def setup(check, stabilizer, order):
    nrows, ncols = check.shape
    members = np.zeros((nrows, 32), np.uint16)
    incident = np.zeros((ncols, 32), np.uint16)
    positions = np.zeros((ncols, 32), np.uint32)
    touch = np.zeros((ncols, nrows), np.uint32)
    pair = np.zeros((nrows, nrows), np.uint32)
    degree = np.zeros(ncols, np.int32)
    widths = np.zeros(nrows, np.int32)
    weights = np.zeros(len(stabilizer), np.int32)
    sdeg = np.zeros(ncols, np.int32)
    srows = np.zeros((ncols, 32), np.uint16)
    contrib = np.zeros((ncols, 32), np.int32)
    for col in order:
        for row in range(nrows):
            if check[row, col]:
                index = degree[col]
                pos = widths[row]
                incident[col, index] = row
                members[row, pos] = col
                positions[col, index] = 1 << pos
                touch[col, row] = 1 << index
                degree[col] += 1
                widths[row] += 1
        for ptr in range(degree[col]):
            row = incident[col, ptr]
            for index in range(degree[col]):
                if ptr != index:
                    pair[row, incident[col, index]] |= positions[col, ptr]
        for row in range(len(stabilizer)):
            if stabilizer[row, col]:
                index = sdeg[col]
                srows[col, index] = row
                contrib[col, index] = 1 if weights[row] == 0 else 2
                sdeg[col] += 1
                weights[row] += 1
    initial = np.zeros(nrows, np.uint32)
    light = np.zeros(nrows, np.uint32)
    bridge = np.zeros((ncols, nrows), np.uint32)
    reach = np.zeros((nrows, nrows), np.uint32)
    minimum = degree.min()
    for row in range(nrows):
        initial[row] = (1 << widths[row]) - 1
        for index in range(widths[row]):
            col = members[row, index]
            if degree[col] == minimum:
                light[row] |= 1 << index
            for ptr in range(degree[col]):
                via = incident[col, ptr]
                if row == via:
                    continue
                for other in range(widths[via]):
                    mid = members[via, other]
                    if col != mid and degree[mid] == minimum:
                        for end in range(degree[mid]):
                            target = incident[mid, end]
                            reach[row, target] |= 1 << index
                            if target != via:
                                bridge[col, target] |= positions[mid, end]
    return (
        members,
        incident,
        positions,
        touch,
        pair,
        degree,
        weights,
        sdeg,
        srows,
        contrib,
        initial,
        light,
        reach,
        bridge,
    )


@njit(cache=True, inline="always")
def emit(buffer, cursor, value):
    buffer[cursor] = value | 128 if value >= 128 else value
    buffer[cursor + 1] = value >> 7
    return cursor + 1 + (value >= 128)


@register_jitable(cache=True, _nrt=False, no_cfunc_wrapper=True)
def trivial(included, depth, base, reverse, work):
    for block in range(len(work)):
        work[block] = 0
    for ptr in range(1, depth + 1):
        col = reverse[included[ptr]]
        work[col >> 6] ^= np.uint64(1) << np.uint64(col & 63)
    for block in range(len(work)):
        while work[block]:
            pivot = (block << 6) + low(work[block])
            if not base[pivot, block]:
                return False
            for other in range(block, len(work)):
                work[other] ^= base[pivot, other]
    return True


@njit(cache=True, inline="always")
def flip(col, degree, incident, positions, free):
    for ptr in range(degree[col]):
        free[incident[col, ptr]] ^= positions[col, ptr]


@njit(cache=True, inline="always")
def advance(depth, col, counts, active, degree, incident, touch):
    count = 0
    added = (1 << degree[col]) - 1
    for index in range(counts[depth - 1]):
        row = active[depth - 1, index]
        flag = touch[col, row]
        added ^= flag
        active[depth, count] = row
        count += flag == 0
    while added:
        active[depth, count] = incident[col, low(added)]
        count += 1
        added &= added - 1
    counts[depth] = count
    return count


def stack(table, limit, offsets, base):
    nrows = len(table[0])
    height = limit + 2
    width = max(32, min(nrows, 32 * height))
    state = np.zeros((height, 4), np.int32)
    state[0, 1] = len(offsets) - 1
    moves = np.zeros((height, 64), np.uint16)
    packs = np.zeros((height, height), np.uint16)
    counts = np.zeros(height, np.int32)
    active = np.zeros((height, width), np.uint16)
    score = np.zeros(len(table[6]), np.int32)
    included = np.zeros(height, np.int32)
    work = np.zeros(base.shape[1], np.uint64)
    tmp = np.empty((8, width), np.int64)
    stats = np.zeros((len(offsets), 32), np.int64)
    return (state, moves, packs, counts, active, score, included, table[10].copy(), work, tmp, stats)


def library(table):
    nrows = len(table[0])
    ncols = len(table[5])
    return (np.zeros((ncols, 3), np.int64), np.zeros((nrows, nrows), np.uint16))


@njit(cache=True, no_cfunc_wrapper=True)
def select(incident, freq, book, capacity):
    nrows = book.shape[0]
    value = np.zeros((nrows, nrows), np.int64)
    for col in range(len(freq)):
        for slot in range(3):
            supply = incident[col, slot]
            for other in range(3):
                if slot != other:
                    target = incident[col, other]
                    value[supply, target] += freq[col, slot]
                    value[target, supply] += freq[col, slot]
    extra = np.empty((capacity, 2), np.int32)
    for pos in range(capacity):
        index = value.argmax()
        left = index // nrows
        right = index % nrows
        if value[left, right] == 0:
            return extra[:pos]
        extra[pos, 0] = left
        extra[pos, 1] = right
        book[left, right] = book[right, left] = nrows + pos
        for col in range(len(freq)):
            mask = 0
            for slot in range(3):
                source = incident[col, slot]
                if source == left or source == right:
                    mask |= 1 << slot
            if pop(mask) == 2:
                for slot in range(3):
                    if mask >> slot & 1:
                        supply = incident[col, slot]
                        for other in range(3):
                            if other != slot:
                                target = incident[col, other]
                                value[supply, target] -= freq[col, slot]
                                value[target, supply] -= freq[col, slot]
                        freq[col, slot] = 0
    return extra


@njit(cache=True, no_cfunc_wrapper=True)
def discounts(table, bank):
    book = bank[1]
    incident, positions, pair, degree = table[1], table[2], table[4], table[5]
    for col in range(len(degree)):
        if degree[col] == 3:
            for slot in range(3):
                donor = incident[col, slot]
                left = incident[col, (slot + 1) % 3]
                right = incident[col, (slot + 2) % 3]
                if book[donor, left] or book[donor, right]:
                    pair[left, right] |= positions[col, (slot + 1) % 3] << 16
                    pair[right, left] |= positions[col, (slot + 2) % 3] << 16


@njit(cache=True, inline="always")
def penalty(joint, light, interaction):
    return pop(joint) + 2 * pop(joint & light) - pop(joint & (interaction >> 16))


@register_jitable(cache=True, _nrt=False, no_cfunc_wrapper=True)
def mend(bank, train, degree, incident, positions, touch, pair, free, odd, count, rows, need, moves, chain, tmp):
    freq, book = bank
    kept = 0
    borrowed = 0
    for ptr in range(need):
        tmp[2, ptr] = rows[ptr]
    for ptr in range(chain):
        col = moves[ptr]
        if degree[col] == 3:
            covered = 0
            first = -1
            second = -1
            for index in range(need):
                flag = touch[col, tmp[2, index]]
                if flag:
                    covered |= flag
                    if first < 0:
                        first = index
                    else:
                        second = index
            if pop(covered) == 2:
                slot = low(covered ^ 7)
                donor = incident[col, slot]
                dest = first
                code = 0
                if rows[first] == tmp[2, first]:
                    code = book[donor, rows[first]]
                if not code and rows[second] == tmp[2, second]:
                    dest = second
                    code = book[donor, rows[second]]
                if train or code:
                    bad = 0
                    if count > need:
                        for index in range(count):
                            if odd[index] == donor:
                                bad = 1
                    mask = 0
                    for index in range(need):
                        mask |= pair[donor, tmp[2, index]]
                    for index in range(borrowed):
                        mask |= pair[donor, tmp[3, index]]
                    if not bad and (mask & free[donor]) == positions[col, slot]:
                        if train:
                            freq[col, slot] += 1
                        else:
                            rows[dest] = code
                            tmp[3, borrowed] = donor
                            borrowed += 1
                            continue
        moves[kept] = col
        kept += 1
    return kept


@njit(cache=True, _nrt=False, no_cfunc_wrapper=True)
def cover(rows, start, size, free, members, pair, moves, limit):
    count = start
    for index in range(size):
        row = rows[index]
        conflicts = 0
        for other in range(index):
            conflicts |= pair[row, rows[other]]
        mask = conflicts & free[row]
        while mask:
            col = members[row, low(mask)]
            for pos in range(count):
                if moves[pos] == col:
                    break
            else:
                if count >= limit:
                    return limit + 1
                moves[count] = col
                count += 1
            mask &= mask - 1
    return count


@register_jitable(cache=True, _nrt=False, no_cfunc_wrapper=True)
def pack(odd, count, need, rows, free, members, pair, light, moves, tmp, limit):
    for index in range(count):
        tmp[0, index] = odd[index]
        tmp[1, index] = 0
    if count > need:
        for index in range(count):
            row = odd[index]
            for ptr in range(index):
                other = odd[ptr]
                joint = pair[row, other] & free[row]
                if joint:
                    price = penalty(joint, light[row], pair[row, other])
                    tmp[1, index] += price
                    tmp[1, ptr] += price
        while count > need:
            high = 0
            selected = 0
            for index in range(count):
                if tmp[1, index] > high:
                    high = tmp[1, index]
                    selected = index
            if high == 0:
                break
            count -= 1
            row = tmp[0, selected]
            tmp[0, selected] = tmp[0, count]
            tmp[1, selected] = tmp[1, count]
            for index in range(count):
                joint = pair[row, tmp[0, index]] & free[row]
                if joint:
                    tmp[1, index] -= penalty(joint, light[row], pair[row, tmp[0, index]])
    for index in range(need):
        rows[index] = tmp[0, index]
    return cover(rows, 0, need, free, members, pair, moves, limit)


@register_jitable(cache=True, _nrt=False, no_cfunc_wrapper=True)
def choose(odd, count, free, pair, light, reach, params):
    best = 1 << 30
    chosen = odd[0]
    for index in range(count):
        row = odd[index]
        mask = free[row]
        if mask == 0:
            return row
        direct = 0
        near = 0
        for ptr in range(count):
            if ptr != index:
                other = odd[ptr]
                direct |= pair[row, other]
                near |= reach[row, other]
        small = light[row] & mask
        large = mask ^ small
        value = (
            16 * np.int64(pop(small))
            + params[0] * np.int64(pop(large))
            + params[1] * np.int64(pop(small & near))
            + params[2] * np.int64(pop(large & near))
            - params[3] * np.int64(pop(small & direct))
            - params[4] * np.int64(pop(large & direct))
        )
        if value < best:
            best = value
            chosen = row
    return chosen


def price_table():
    delta = np.arange(-24, 25)[None, None, :]
    overlap = np.arange(7)[None, :, None]
    heavy = np.arange(2)[:, None, None]
    hit = np.array([1.0, 0.25])[:, None, None, None]
    power = delta * 0.61 + hit * (overlap - 1) - heavy * 5.0
    return np.rint(1024 * np.exp2(np.clip(power, -9, 12))).astype(np.int64)


@register_jitable(cache=True, _nrt=False, no_cfunc_wrapper=True)
def preview(odd, count, free, pair, light, members, touch, bridge, price, degree):
    choice = odd[0]
    best = 1 << 50
    for index in range(count):
        row = odd[index]
        mask = np.int64(free[row])
        cost = 0
        while mask:
            col = members[row, low(mask)]
            delta = 0
            hit = 1
            for ptr in range(count):
                if ptr == index:
                    continue
                other = odd[ptr]
                if touch[col, other]:
                    hit += 1
                else:
                    fresh = bridge[col, other] & free[other]
                    prior = pair[other, row] & light[other] & free[other]
                    delta += np.int64(pop(fresh)) - 2 * np.int64(pop(prior))
            cost += price[int(degree[col] > 3), min(6, hit), 24 + min(24, max(-24, delta))]
            if cost >= best:
                break
            mask &= mask - 1
        if cost < best:
            choice = row
            best = cost
    return choice


@register_jitable(cache=True, _nrt=False, no_cfunc_wrapper=True)
def early(odd, count, free, pair, degree, incident, positions, members, moves, rule):
    size = cover(odd, 0, count, free, members, pair, moves, 24)
    if size > 24:
        return 0
    kept = 0
    for pos in range(size):
        col = moves[pos]
        if rule & (1 if degree[col] == 3 else 2):
            moves[kept] = col
            flip(col, degree, incident, positions, free)
            kept += 1
    return kept


@njit(cache=True, _nrt=False, no_cfunc_wrapper=True)
def walk(table, store, base, reverse, order, offsets, limit, buffer, params, bank, price):
    (
        members,
        incident,
        positions,
        touch,
        pair,
        degree,
        weights,
        sdeg,
        srows,
        contrib,
        initial,
        light,
        reach,
        bridge,
    ) = table
    state, moves, packs, counts, active, score, included, free, work, tmp, stats = store
    depth = np.int64(state[0, 3])
    cursor = 0
    while cursor < len(buffer) - 1024:
        index = state[depth, 0]
        if index == state[depth, 1]:
            if depth == 0:
                buffer[cursor] = 2
                return cursor + 1, 1
            if state[depth, 2] > 0:
                need = limit - depth + 1
                buffer[cursor] = 32
                buffer[cursor + 1] = need
                cursor += 2
                for ptr in range(need):
                    cursor = emit(buffer, cursor, packs[depth, ptr])
            elif state[depth, 2] < 0 and index == -state[depth, 2]:
                buffer[cursor] = 16
                cursor = emit(buffer, cursor + 1, state[depth, 3])
            for ptr in range(index):
                flip(moves[depth, ptr], degree, incident, positions, free)
            col = included[depth]
            for ptr in range(sdeg[col]):
                score[srows[col, ptr]] -= contrib[col, ptr]
            depth -= 1
            continue
        if depth == 0:
            if index:
                for ptr in range(offsets[index - 1] + 1, offsets[index]):
                    flip(order[ptr], degree, incident, positions, free)
            col = order[offsets[index]]
        else:
            col = moves[depth, index]
            if state[depth, 2] > 0 or index < -state[depth, 2]:
                buffer[cursor] = 18
                cursor = emit(buffer, cursor + 1, col)
            elif state[depth, 2] < 0 and index == -state[depth, 2]:
                buffer[cursor] = 16
                cursor = emit(buffer, cursor + 1, state[depth, 3])
        state[depth, 0] += 1
        depth += 1
        included[depth] = col
        flip(col, degree, incident, positions, free)
        count = advance(depth, col, counts, active, degree, incident, touch)
        root = state[0, 0]
        stats[root, 0] += 1
        budget = limit - depth
        if count == 0 or budget == 0:
            if count == 0 and not trivial(included, depth, base, reverse, work):
                buffer[cursor] = 3
                return cursor + 1, -depth
            depth -= 1
            stats[root, 1] += 1
            continue
        closing = -1
        for ptr in range(sdeg[col]):
            gen = srows[col, ptr]
            score[gen] += contrib[col, ptr]
            if score[gen] >= weights[gen]:
                closing = np.int64(gen)
        state[depth, 0] = 0
        state[depth, 2] = 0
        if closing >= 0:
            buffer[cursor] = 36
            buffer[cursor + 1] = 1
            cursor = emit(buffer, cursor + 2, closing)
            state[depth, 1] = 0
            stats[root, 2] += 1
            continue
        if count > budget:
            chain = pack(
                active[depth], count, budget + 1, packs[depth], free, members, pair, light, moves[depth], tmp, params[5]
            )
            if chain <= params[5]:
                if chain and params[6]:
                    chain = mend(
                        bank,
                        params[6] == 1,
                        degree,
                        incident,
                        positions,
                        touch,
                        pair,
                        free,
                        active[depth],
                        count,
                        packs[depth],
                        budget + 1,
                        moves[depth],
                        chain,
                        tmp,
                    )
                state[depth, 2] = 1
                state[depth, 1] = chain
                stats[root, 3 + min(6, chain)] += 1
                stats[root, 10] += chain
                continue
        prefix = 0
        if params[8] and count <= budget:
            prefix = early(
                active[depth], count, free, pair, degree, incident, positions, members, moves[depth], params[8]
            )
        if params[7] and count <= budget:
            chosen = preview(
                active[depth], count, free, pair, light, members, touch, bridge, price[(budget - count) & 1], degree
            )
        else:
            chosen = choose(active[depth], count, free, pair, light, reach, params)
        mask = free[chosen]
        if prefix:
            for ptr in range(prefix):
                flip(moves[depth, ptr], degree, incident, positions, free)
            state[depth, 2] = -prefix
            state[depth, 3] = chosen
            stats[root, 10] += prefix
        else:
            buffer[cursor] = 16
            cursor = emit(buffer, cursor + 1, chosen)
        state[depth, 1] = prefix + pop(mask)
        ptr = prefix
        while mask:
            moves[depth, ptr] = members[chosen, low(mask)]
            mask &= mask - 1
            ptr += 1
        stats[root, 12 + min(10, max(-1, budget - count))] += 1
    state[0, 3] = depth
    return cursor, 0


def eligible(run, rapid):
    return (
        run.dual is None
        and not run.expanded
        and run.upper <= 96
        and all(proof.kernel is rapid and proof.step == 1 and proof.first == 8 for proof in run.proofs)
        and all(
            rows.shape[1] <= 11 and len(rows) <= 1024 and np.all((cols[:, 0] == 3) | (cols[:, 0] == 6))
            for rows, cols in run.adj
        )
    )


def warmup():
    matrix = np.ones((3, 6), np.uint8)
    order = np.arange(6, dtype=np.int32)
    offsets = np.arange(7, dtype=np.int64)
    base = np.zeros((6, 1), np.uint64)
    table = setup(matrix, matrix, order)
    state = stack(table, 3, offsets, base)
    bank = library(table)
    select(table[1], *bank, len(matrix))
    discounts(table, bank)
    walk(
        table,
        state,
        base,
        order,
        order,
        offsets,
        3,
        np.empty(8192, np.uint8),
        np.zeros(9, np.int64),
        bank,
        price_table(),
    )


class Stream:
    def __init__(self, proof):
        run = proof.run
        side = proof.side
        self.base, _, _, _, self.reverse = run.fac[1 - side]
        _, orbit = proof.problem[0][2:4]
        self.order = proof.order
        self.offsets = np.cumsum(np.r_[0, np.bincount(orbit)])
        self.table = setup(run.source[side].copy(), run.source[1 - side].copy(), self.order)
        self.bank = library(self.table)
        self.proof = proof
        self.price = price_table()
        self.level(run, min(proof.bound - 1, 11), True)
        pairs = select(self.table[1], *self.bank, len(self.table[0]))
        discounts(self.table, self.bank)
        extra = np.full((len(pairs), 3), 2, np.int32)
        extra[:, 1:] = pairs
        self.prefix = proof.header(self.order, len(self.table[0]), proof.syms, extra)

    def level(self, run, target, train=False):
        proof = self.proof
        store = stack(self.table, target, self.offsets, self.base)
        # empirical settings: weights of the branch cost (entries 0-4), then limits and switches of the closures
        params = np.array([4, 14, 2, 18 if target % 2 else 7, 1, 8, 1 if train else 2, 1, 2], np.int64)
        if not train:
            self.prefix += b"\x01" + varint(target) + proof.split
        while run.ctx.time_left() > 0:
            size, status = walk(
                self.table,
                store,
                self.base,
                self.reverse,
                self.order,
                self.offsets,
                target,
                run.buf,
                params,
                self.bank,
                self.price,
            )
            if status < 0:
                run.submit(proof.side, store[6][1 : 1 - status])
            if not train:
                run.ctx.proof(proof.name, self.prefix + run.buf[:size].tobytes())
                self.prefix = b""
                if status > 0:
                    proof.bound = target + 1
            if status:
                return


def paired(run):
    goal = 9
    for stage in range(3):
        for proof in run.proofs:
            if proof.bound >= min(run.upper, goal):
                continue
            proof.jump = max(0, goal - 1 - proof.bound)
            while run.ctx.time_left() > 0:
                proof.advance(90000)
                if proof.state is None:
                    break
            if run.ctx.time_left() <= 0:
                return
        bound = min(proof.bound for proof in run.proofs)
        if bound >= run.upper:
            return
        if bound < goal:
            break
        if stage == 1 and handoff.crossed(run):
            return
        volume = sum(proof.volume for proof in run.proofs)
        if stage == 0:
            goal = 13 if volume < 55650 else 12
        else:
            goal = bound + (2 if volume < 3100000 else 1)
    if bound < 2:
        while run.ctx.time_left() > 0 and bound < run.upper:
            proof = min(run.proofs, key=lambda item: item.bound)
            proof.advance(90000)
            bound = min(item.bound for item in run.proofs)
        return
    streams = [Stream(proof) for proof in run.proofs]
    while run.ctx.time_left() > 0:
        stream = min(streams, key=lambda item: item.proof.bound)
        if stream.proof.bound >= run.upper:
            return
        stream.level(run, stream.proof.bound)
