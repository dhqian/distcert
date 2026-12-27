"""Proof search with checks and stabilizers packed into 64-bit words, for codes without a duality.

Engine works on the tables of run.full, whose stabilizers may be sums of rows of the other check matrix (CLOSE_STAB
then lists their summands), with four words per row (at most 256 qubits) or twelve (at most 768 qubits). walk writes
one level: it closes nodes by a lightening stabilizer or by a packing or fractional packing of odd checks (CLOSE_PACK,
CLOSE_LP) after a chain of qubit branches (SPLIT_QUBIT), and otherwise branches on an odd check chosen by its free
qubits and conflicts, ordering the children near the root (SPLIT_CHECK_ORD, else SPLIT_CHECK). paired advances the two
sectors in turn and moves each to an Engine once its levels grow large; long_pair runs both sectors with twelve words
for codes without symmetries. crowded orders the qubits orbit by orbit.
"""

import numpy as np
from . import two_logical as mixed
from numba import njit, types
from numba.core import cgutils
from numba.extending import intrinsic
from llvmlite import ir
from .binary import low, pop, one
from .trees import peel, varint, orbit_order
from .two_logical.engine import store, conflicts, measure


@njit(cache=True, no_cfunc_wrapper=True)
def crowded(rows, cols, syms):
    size = len(cols)
    identity = np.arange(size, dtype=np.int32)
    roots, orbit = orbit_order(identity, syms)
    counts = np.zeros(size, np.int32)
    merit = np.zeros(len(roots), np.float64)
    mass = np.zeros(len(roots), np.int32)
    for col in range(size):
        slot = orbit[col]
        mass[slot] += 1
        counts[:] = 0
        for pos in range(1, cols[col, 0] + 1):
            row = cols[col, pos]
            for idx in range(1, rows[row, 0] + 1):
                other = rows[row, idx]
                if other != col:
                    merit[slot] += 2 * counts[other] + 1
                    counts[other] += 1
    merit *= 0.2 * size / max(1.0, merit.sum())
    live = rows[:, 0].copy()
    order = np.empty_like(identity)
    cost = np.empty_like(merit)
    cursor = 0
    for step in range(len(roots)):
        cost[:] = merit
        for col in range(size):
            slot = orbit[col]
            if merit[slot] < 0:
                continue
            for pos in range(1, cols[col, 0] + 1):
                cost[slot] += 1.0 / live[cols[col, pos]]
        pick = np.argmax(cost / mass)
        merit[pick] = -1e20
        for col in range(size):
            if orbit[col] == pick:
                order[cursor] = col
                cursor += 1
                for pos in range(1, cols[col, 0] + 1):
                    live[cols[col, pos]] -= 1
    return order


@njit(inline="always")
def build_pack(mask, free, cand, count, scratch, ids, need, cap, chain, width, half):
    used, over, first = scratch[0], scratch[1], scratch[4]
    for part in range(width):
        used[part] = over[part] = first[part] = 0
    taken = 0
    pool = 0
    repeats = 0
    for pos in range(count - 1, -1, -1):
        rid = cand[pos]
        hit = np.uint64(0)
        for part in range(width):
            hit |= mask[rid, part] & used[part]
        if not hit:
            ids[taken] = rid
            taken += 1
            if taken == need:
                if half:
                    for part in range(width):
                        used[part] |= mask[rid, part] & first[part]
                return 0
            for part in range(width):
                row = mask[rid, part] & free[part]
                if half:
                    used[part] |= first[part] & row
                    first[part] |= row
                else:
                    used[part] |= row
        else:
            cand[pool + len(cand) // 2] = rid
            pool += 1
    while taken < need and repeats < cap:
        least = 100000
        best = 0
        for idx in range(pool):
            rid = cand[idx + len(cand) // 2]
            cost = conflicts(mask, rid, used, width)
            if cost < least:
                least = cost
                best = idx
                if least == 0 or width == 12 and least == 1 and repeats == 0:
                    break
        repeats += least
        if repeats >= cap:
            break
        rid = cand[best + len(cand) // 2]
        pool -= 1
        cand[best + len(cand) // 2] = cand[pool + len(cand) // 2]
        ids[taken] = rid
        taken += 1
        for part in range(width):
            row = mask[rid, part] & free[part]
            over[part] |= row & used[part]
            if half:
                used[part] |= first[part] & row
                first[part] |= row
            else:
                used[part] |= row
            used[part] &= ~over[part]
    if repeats < cap:
        offset = 0
        for part in range(width):
            bits = over[part]
            while bits:
                chain[offset] = part * 64 + low(bits)
                offset += 1
                bits &= bits - one
    return repeats


@intrinsic
def measure_long(typingctx, mask, free, odd, count, scratch):
    def gen(context, builder, signature, arguments):
        def data(pos):
            return context.make_array(signature.args[pos])(context, builder, value=arguments[pos]).data

        vec = ir.VectorType(ir.IntType(64), 12)
        masks, live, rows, temp = (data(pos) for pos in (0, 1, 2, 4))
        width = context.get_constant(types.intp, 12)
        registers = [cgutils.alloca_once_value(builder, ir.Constant(vec, None)) for idx in range(3)]
        with cgutils.for_range(builder, arguments[3]) as loop:
            row = builder.load(builder.gep(rows, [loop.index]))
            offset = builder.mul(builder.zext(row, width.type), width)
            pointer = builder.bitcast(builder.gep(masks, [offset]), vec.as_pointer())
            bits = builder.load(pointer, align=8)
            for slot in range(2, -1, -1):
                delta = builder.and_(bits, builder.load(registers[slot - 1])) if slot else bits
                builder.store(builder.or_(builder.load(registers[slot]), delta), registers[slot])
        avail = builder.load(builder.bitcast(live, vec.as_pointer()), align=8)
        for slot, idx in enumerate((2, 3), 1):
            dest = builder.gep(temp, [context.get_constant(types.intp, idx * 12)])
            builder.store(
                builder.and_(avail, builder.load(registers[slot])), builder.bitcast(dest, vec.as_pointer()), align=8
            )
        return context.get_dummy_value()

    return types.void(mask, free, odd, count, scratch), gen


@njit(inline="always")
def rough(mask, rid, used, width):
    if width != 12:
        return conflicts(mask, rid, used, width)
    merged = np.uint64(0)
    for part in range(width):
        merged |= mask[rid, part] & used[part]
    return pop(merged)


@njit(inline="always")
def prioritize(mask, odd, count, scratch, width, temp, bucket, factor, extra):
    for idx in range(33):
        bucket[idx] = 0
    for idx in range(count):
        rid = odd[idx]
        cost = rough(mask, rid, scratch[2], width) + factor * rough(mask, rid, scratch[3], width)
        if extra:
            cost += extra * rough(mask, rid, scratch[5], width)
        cost = max(0, min(cost, 32))
        temp[idx] = cost
        bucket[cost] += 1
    last = count
    for idx in range(33):
        last -= bucket[idx]
        bucket[idx] = last
    for idx in range(count):
        cost = temp[idx]
        temp[bucket[cost] + len(temp) // 2] = odd[idx]
        bucket[cost] += 1


@njit(cache=True, _nrt=False, no_cfunc_wrapper=True)
def walk(data, memory, buf, level, state, pad):
    mask, columns, stabcols, stabmask, sources, order, starts, kernel = data
    chosen, synd, avail, branch, path, endings, lengths, scratch, temp, bucket, cand, pack, cheap = memory
    width = len(pad)
    output = 0
    depth, root = state[0], state[1]
    while output < len(buf) - 65536:
        if depth == 0:
            if root + 1 == len(starts):
                buf[output] = 2
                return output + 1, -1
            for bit in range(starts[root], starts[root + 1]):
                avail[0, bit >> 6] ^= one << (bit & 63)
            bit = starts[root]
            root += 1
            depth = 1
            for part in range(width):
                avail[depth, part] = avail[0, part]
            for peer in range(bit + 1, starts[root]):
                avail[depth, peer >> 6] |= one << (peer & 63)
        else:
            idx = path[depth]
            if idx >= lengths[depth]:
                size = endings[depth]
                if size != 0:
                    half = size < 0
                    if half:
                        buf[output] = 0x21
                        buf[output + 1] = 2
                        output += 2
                        size = -size
                    else:
                        buf[output] = 0x20
                        output += 1
                    output = store(buf, output, size)
                    for slot in range(size):
                        item = pack[depth, slot]
                        output = store(buf, output, item)
                        if half:
                            buf[output] = 1
                            output += 1
                depth -= 1
                continue
            bit = branch[depth, idx]
            path[depth] += 1
            if endings[depth]:
                buf[output] = 0x12
                output = store(buf, output + 1, order[bit])
            avail[depth, bit >> 6] ^= one << (bit & 63)
            depth += 1
            for part in range(width):
                avail[depth, part] = avail[depth - 1, part]
        state[2] += 1
        for part in range(width):
            chosen[depth, part] = chosen[depth - 1, part]
        chosen[depth, bit >> 6] |= one << (bit & 63)
        count = 0
        for part in range(columns.shape[1]):
            bits = synd[depth - 1, part] ^ columns[bit, part]
            synd[depth, part] = bits
            while bits:
                cand[count] = part * 64 + low(bits)
                count += 1
                bits &= bits - one
        if count == 0:
            for idx in range(len(kernel)):
                parity = np.uint64(0)
                for part in range(width):
                    parity ^= kernel[idx, part] & chosen[depth, part]
                if pop(parity) & 1:
                    buf[output] = 3
                    return output + 1, depth
        if depth == level or count == 0:
            depth -= 1
            continue
        budget = level - depth
        for part in range(width):
            cheap[depth, part] = cheap[depth - 1, part]
        if depth >= 2:
            witness = -1
            for idx in range(stabcols.shape[1]):
                sid = stabcols[bit, idx]
                if sid < 0:
                    break
                score = 2 * conflicts(stabmask, sid, chosen[depth], width)
                lead = sources[sid, 0]
                if score > sources[sid, 1] or (
                    score == sources[sid, 1] and not chosen[depth, lead >> 6] & (one << (lead & 63))
                ):
                    witness = sid
                    break
                if score + 2 > sources[sid, 1]:
                    for part in range(width):
                        cheap[depth, part] |= stabmask[sid, part]
            if witness >= 0:
                buf[output] = 0x24
                output = store(buf, output + 1, sources[witness, 2])
                for idx in range(sources[witness, 2]):
                    output = store(buf, output, sources[witness, idx + 3])
                depth -= 1
                continue
        free = avail[depth]
        need = budget + 1
        cap = 5
        chain = branch[depth]
        ids = pack[depth]
        size = cap
        if width == 12:
            if count * 10 >= 23 * need:
                taken = 0
                for part in range(width):
                    scratch[0, part] = 0
                for idx in range(count):
                    rid = cand[idx]
                    hit = np.uint64(0)
                    for part in range(width):
                        hit |= mask[rid, part] & scratch[0, part]
                    if not hit:
                        ids[taken] = rid
                        taken += 1
                        if taken == need:
                            break
                        for part in range(width):
                            scratch[0, part] |= mask[rid, part] & free[part]
                if taken == need:
                    endings[depth] = need
                    path[depth] = lengths[depth] = 0
                    continue
            measure_long(mask, free, cand, count, scratch)
        else:
            measure(mask, free, cand, count, scratch, width)
        if count >= need:
            prioritize(
                mask, cand, count, scratch, width, temp, bucket, 3 if width == 12 else 2, 0 if width == 12 else 3
            )
            size = build_pack(mask, free, temp[len(temp) // 2 :], count, scratch, ids, need, cap, chain, width, False)
            if size > 0 and count > 2 * budget:
                taken = 2 * budget + 1
                take = build_pack(
                    mask, free, temp[len(temp) // 2 :], count, scratch, temp, taken, min(size, cap), chain, width, True
                )
                if take < size and take < cap:
                    need = -taken
                    for idx in range(taken):
                        ids[idx] = temp[idx]
                    size = take
        path[depth] = 0
        if size < cap:
            endings[depth] = need
            lengths[depth] = size
            continue
        discounted = False
        for part in range(width):
            scratch[6, part] = free[part] & cheap[depth, part]
            if scratch[6, part]:
                discounted = True
        best = -1
        bestval = 1 << 30
        for idx in range(count):
            rid = cand[idx]
            price = conflicts(mask, rid, free, width) * 16
            if discounted:
                price -= 15 * conflicts(mask, rid, scratch[6], width)
            if width > 4:
                price += conflicts(mask, rid, scratch[2], width)
                price += conflicts(mask, rid, scratch[3], width) * 4
            else:
                price -= conflicts(mask, rid, scratch[2], width)
                price -= conflicts(mask, rid, scratch[3], width) * 3
            if price < bestval:
                bestval = price
                best = rid
        custom = depth <= 9
        buf[output] = 0x11 if custom else 0x10
        output = store(buf, output + 1, best)
        size = 0
        for part in range(width):
            bits = mask[best, part] & free[part]
            while bits:
                chain[size] = part * 64 + low(bits)
                size += 1
                bits &= bits - one
        if custom:
            output = store(buf, output, size)
            for idx in range(size):
                peer = chain[idx]
                hits = 0
                for part in range(columns.shape[1]):
                    hits += pop(synd[depth, part] & columns[peer, part])
                cost = -hits
                pos = idx
                while pos and temp[pos - 1] > cost:
                    chain[pos] = chain[pos - 1]
                    temp[pos] = temp[pos - 1]
                    pos -= 1
                temp[pos] = cost
                chain[pos] = peer
            for idx in range(size):
                output = store(buf, output, order[chain[idx]])
        endings[depth] = 0
        lengths[depth] = size
    state[0] = depth
    state[1] = root
    return output, 0


def packed(matrix, width):
    buf = np.zeros((len(matrix), width * 8), np.uint8)
    data = np.packbits(matrix, axis=1, bitorder="little")
    buf[:, : data.shape[1]] = data
    return buf.view(np.uint64)


def dense(rows, order):
    matrix = np.zeros((len(rows), len(order)), np.uint8)
    matrix[np.arange(len(rows))[:, None], rows[:, 1:]] = 1
    return matrix[:, order]


def nullspace(basis, order):
    words, _, free, pivots = basis
    kernel = np.zeros((len(free), len(order)), np.uint8)
    kernel[np.arange(len(free)), free] = 1
    kernel[:, pivots] = np.unpackbits(words.view(np.uint8), axis=1, bitorder="little")[:, : len(pivots)]
    return kernel[:, order]


class Engine:
    def __init__(self, proof, order=None, width=4):
        run = proof.run
        side = proof.side
        self.pad = (0,) * width
        if order is None:
            order = proof.order
        self.proof = proof
        self.order = order
        self.width = width
        self.size = len(order)
        orbit = proof.problem[0][3][order]
        starts = np.r_[0, np.flatnonzero(np.diff(orbit)) + 1, len(order)].astype(np.int32)
        mat = dense(run.full[side][0], order)
        rows, cols = run.full[1 - side]
        stab = dense(rows, order)
        sources = np.zeros((len(stab), 14), np.int32)
        sources[:, 0] = stab.argmax(1)
        sources[:, 1] = stab.sum(1)
        sources[:, 2:] = run.refs[1 - side]
        kernel = nullspace(run.bases[1 - side], order)
        self.data = (
            packed(mat, width),
            packed(mat.T, (len(mat) + 63) // 64),
            cols[order, 1:],
            packed(stab, width),
            sources,
            order,
            starts,
            packed(kernel, width),
        )
        self.buf = run.buf

    def prepare(self, level):
        mask, cols = self.data[:2]
        depth = level + 1
        chosen = np.zeros((depth, self.width), np.uint64)
        syndrome = np.zeros((depth, cols.shape[1]), np.uint64)
        free = np.zeros_like(chosen)
        free[0] = np.uint64(0xFFFFFFFFFFFFFFFF)
        branch = np.empty((depth, max(self.size, 16)), np.int32)
        stack = np.zeros((3, depth), np.int32)
        pack = np.empty((depth, len(mask)), np.int32)
        scratch = np.empty((8, self.width), np.uint64)
        temp = np.empty(max(self.size, 4 * len(mask)), np.int32)
        cand = np.empty(2 * len(mask), np.int32)
        bucket = np.empty(40, np.int32)
        self.memory = (chosen, syndrome, free, branch, *stack, scratch, temp, bucket, cand, pack, np.zeros_like(chosen))
        self.state = np.zeros(3, np.int32)
        self.level = int(level)

    def emit(self):
        size, status = walk(self.data, self.memory, self.buf, self.level, self.state, self.pad)
        if status > 0:
            support = self.order[
                np.flatnonzero(np.unpackbits(self.memory[0][status].view(np.uint8), bitorder="little"))
            ]
            return self.buf[:size].tobytes(), support
        return self.buf[:size].tobytes(), None if status == 0 else []

    def prove(self, level):
        proof = self.proof
        run = proof.run
        self.prepare(level)
        prefix = b"\x01" + varint(level) + proof.split
        while run.ctx.time_left() > 0:
            chunk, support = self.emit()
            if support is not None and len(support):
                run.submit(proof.side, support)
            run.ctx.proof(proof.name, prefix + chunk)
            prefix = b""
            if support is not None:
                if not len(support):
                    proof.bound = level + 1
                break


def eligible(run, compact):
    return (
        run.expanded
        and run.dual is None
        and run.gens
        and run.size <= 256
        and all(basis is not None for basis in run.bases)
        and run.upper > 1
        and all(
            proof.kernel is compact and proof.step == 1 and np.all(np.diff(proof.problem[0][3][proof.order]) >= 0)
            for proof in run.proofs
        )
    )


def long_pair(run):
    proofs = run.proofs
    if (
        run.dual is not None
        or run.gens
        or run.size > 12 * 64
        or any(basis is None for basis in run.bases)
        or any(
            item.state is not None
            or item.bound != proofs[0].bound
            or item.prefix
            or item.step != 1
            or item.late is not None
            for item in proofs
        )
    ):
        return False
    engines = [Engine(item, width=12) for item in proofs]
    target = proofs[0].bound + 1
    while run.ctx.time_left() > 0 and min(item.bound for item in proofs) < run.upper:
        start = run.ctx.elapsed()
        previous = min(item.bound for item in proofs)
        for engine in engines:
            level = min(target, run.upper - 1)
            if engine.proof.bound <= level:
                engine.prove(level)
        target = min(item.bound for item in proofs)
        elapsed = run.ctx.elapsed() - start
        if (
            target == previous + 1
            and run.upper >= target + 2
            and run.ctx.elapsed() < 30.0
            and elapsed > 5.0
            and elapsed * 5.15 < run.ctx.time_left()
        ):
            target += 1
    return True


def select(proof):
    run = proof.run
    engine = Engine(proof)
    roots = proof.problem[0][2]
    if not 6 <= len(roots) <= 24 or run.upper <= 11:
        return engine
    deadline = run.ctx.elapsed() + 0.037
    best = float("inf")
    for root in roots[:8]:
        if run.ctx.elapsed() >= deadline:
            break
        if root == roots[0]:
            trial = engine
        else:
            order = peel(*run.full[proof.side], proof.syms, int(root))
            trial = Engine(proof, order)
        trial.prepare(10)
        block, support = trial.emit()
        if support is not None and not len(support):
            score = trial.state[2] + 0.03 * len(block)
            if score < best:
                best = score
                engine = trial
    if engine.order is not proof.order:
        original = len(run.source[proof.side])
        extra = run.refs[proof.side][original:]
        run.ctx.proof(proof.name, proof.header(engine.order, original, proof.syms, extra))
    return engine


def paired(run):
    ctx = run.ctx
    proofs = run.proofs
    engines = [None, None]
    target = proofs[0].first
    pending = True
    while ctx.time_left() > 0 and min(item.bound for item in proofs) < run.upper:
        for proof in sorted(proofs, key=lambda item: (item.bound, item.volume)):
            level = min(target, run.upper - 1)
            if proof.bound > level:
                continue
            if engines[proof.side] is not None:
                if engines[proof.side] is True:
                    engines[proof.side] = select(proof)
                engines[proof.side].prove(level)
            else:
                proof.jump = level - proof.bound
                while ctx.time_left() > 0:
                    proof.advance(90000 if level >= 15 else 10000)
                    if proof.state is None:
                        break
        current = min(item.bound for item in proofs)
        if current >= run.upper or ctx.time_left() <= 0:
            return
        if pending and current >= 17:
            pending = False
            if mixed.take_over(ctx, run.source, [item.bound for item in proofs]):
                return
            run.upper = min(run.upper, ctx.best_weight or run.upper)
        target = current
        if not any(engines):
            now = ctx.elapsed()
            volume = sum(item.volume for item in proofs)
            if current <= 10 and now < 0.09:
                growth = proofs[0].floor
                while target - current < 3 and now + volume * growth ** (target - current + 2) / 22e6 < 0.099:
                    target += 1
            elif current < 16 and now < 0.30:
                if run.size <= 3 * 64 and current == 13 and now < 0.105 and volume < 1120000 and run.upper > 15:
                    target = 15
                    continue
                while target < 15 and volume * 2.78 ** (target - current + 2) < 18e6:
                    target += 1
                if volume * 2.78 ** (target - current + 1) > 10e6 and target > current:
                    engines[max(proofs, key=lambda item: item.volume).side] = True
            else:
                engines = [True, True]
        else:
            for proof in proofs:
                if engines[proof.side] is None:
                    engines[proof.side] = True
