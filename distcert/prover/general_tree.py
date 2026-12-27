"""General tree search of the runner (Tree), for checks of at most 32 qubits. The header declares a priority order,
the symmetries and optional extra checks (light row sums from shortcuts, shells from rings, or the pair sums of
triple_pairs); each level is a SPLIT_SYM over all symmetries followed by a depth-first tree that batch() writes in
chunks, keeping the free qubits of every check as a bit set. Nodes are closed by CLOSE_STAB, CLOSE_TAIL (found with
syndrome hashes), CLOSE_PACK or CLOSE_LP and are otherwise split by SPLIT_CHECK; the mode constants select variants
of the packing and branching rules."""

import numpy as np
from . import rings
from .front.header_fast import put
from numba import njit

from .front.sparse.algebra import header, varint
from .front.sparse.kernels import make_table, make_hashes, is_stab, leading_zeros
from .bfs_orders.ordering import apply_order

NORMAL = 9
DEGREE = 12
BLOCK = 21
MIXED = 22
HALF = 32
TRIPLES = 33


@njit(cache=True)
def triple_pairs(checks):
    refs = np.empty((len(checks), 2), np.int32)
    for start in range(0, len(checks), 3):
        for slot in range(3):
            refs[start + slot, 0] = checks[start + 1 + int(slot > 0)]
            refs[start + slot, 1] = checks[start + int(slot == 2)]
    return refs


@njit(cache=True)
def triple_lift(odd, size, free, conn, sigma, rows, qubits, checks, marks, out, cursor):
    for center in range(size):
        row = odd[center]
        length = 0
        success = True
        for pos in range(rows[row], rows[row + 1]):
            flag = 1 << (pos - rows[row])
            if not (free[row] & flag):
                continue
            start = qubits[pos] * 3
            for index in range(3):
                other = checks[start + index]
                if sigma[other] or conn[row, other & 1023] & free[row] != flag:
                    continue
                for prev in range(size):
                    if prev != center and conn[other, odd[prev] & 1023] & free[other]:
                        break
                else:
                    source = int(checks[start] != row) + int(checks[start + 2] == row)
                    marks[length] = len(sigma) + start + source + index - 1
                    length += 1
                    break
            else:
                success = False
                break
        if success:
            if length == 0:
                out[cursor] = 16
                return put(out, cursor + 1, row)
            out[cursor] = 33
            cursor = put(out, cursor + 1, length)
            cursor = put(out, cursor, size + length)
            for prev in range(size):
                cursor = put(out, cursor, odd[prev])
                cursor = put(out, cursor, 1 if prev == center else length)
            for index in range(length):
                cursor = put(out, cursor, marks[index])
                cursor = put(out, cursor, 1)
            return cursor
    return cursor


@njit(cache=True)
def prepare(rows, qubits, columns, checks, width):
    conn = np.zeros((len(rows) - 1, width), dtype=np.uint32)
    switches = np.zeros(len(checks), np.uint32)
    free = np.zeros(len(rows) - 1, np.uint32)
    for row in range(len(free)):
        for pos in range(rows[row], rows[row + 1]):
            flag = np.uint32(1 << (pos - rows[row]))
            free[row] |= flag
            bit = qubits[pos]
            for item in range(columns[bit], columns[bit + 1]):
                neighbor = checks[item]
                if neighbor == row:
                    switches[item] = flag
                else:
                    conn[row, neighbor & 1023] |= flag
    return free, switches, conn


@njit(cache=True, inline="always")
def count(value):
    value = np.int64(value)
    value -= (value >> 1) & 0x55555555
    value = (value & 0x33333333) + ((value >> 2) & 0x33333333)
    value = (value + (value >> 4)) & 0x0F0F0F0F
    return (value * 0x01010101 >> 24) & 63


@njit(cache=True, inline="always")
def store(out, cursor, item):
    out[cursor] = item if item < 128 else (item | 128)
    out[cursor + 1] = item >> 7
    return cursor + 1 + int(item >= 128)


@njit(cache=True, inline="always")
def lookup(key, hashes, table, state):
    pos = key & (len(table) - 1)
    while table[pos]:
        bit = table[pos] - 1
        if hashes[bit] == key and not state[bit]:
            return True
        pos = (pos + 1) & (len(table) - 1)
    return False


@njit(cache=True)
def possible(branch, budget, rows, qubits, hashval, hashes, table, state):
    if lookup(hashval, hashes, table, state):
        return True
    if budget > 1:
        for pos in range(rows[branch], rows[branch + 1]):
            bit = qubits[pos]
            if state[bit] == 0 and lookup(hashval ^ hashes[bit], hashes, table, state):
                return True
    return False


@njit(cache=True, inline="always")
def select(odd, num, free, conn, inherited, budget):
    size = inherited
    for idx in range(inherited, num):
        row = odd[idx]
        clashes = np.uint32(0)
        for prev in range(size):
            clashes |= conn[row, odd[prev] & 1023]
        if not (clashes & free[row]):
            odd[idx] = odd[size]
            odd[size] = row
            size += 1
            if size > budget:
                return size, -1
    best = odd[0]
    score = 10000
    for idx in range(num):
        row = odd[idx]
        cost = count(free[row])
        if cost <= score:
            best = row
            score = cost
    return size, best


@njit(cache=True)
def augment(odd, num, free, conn, size, branch, marks):
    for idx in range(size, num):
        row = odd[idx]
        mask = free[row]
        unique = -1
        for prev in range(size):
            if conn[row, odd[prev] & 1023] & mask:
                if unique >= 0:
                    unique = -1
                    break
                unique = prev
        marks[idx] = unique
        if unique < 0:
            continue
        for prev in range(size, idx):
            if marks[prev] == unique and not (mask & conn[row, odd[prev] & 1023]):
                odd[unique] = row
                odd[size] = odd[prev]
                return size + 1, -1
    return size, branch


@njit(cache=True)
def residual(odd, num, free, conn, size, budget, links, out, cursor):
    links[:num] = 0
    for idx in range(size, num):
        row = odd[idx]
        for prev in range(idx):
            if free[row] & conn[row, odd[prev] & 1023]:
                links[idx] |= 1 << prev
                links[prev] |= 1 << idx
    live = (1 << num) - 1
    taken = 0
    need = budget + 1
    while count(live) >= need:
        probe = live
        degree = num + 1
        choice = -1
        while probe:
            idx = 63 - leading_zeros(np.uint64(probe))
            probe ^= 1 << idx
            current = count(live & links[idx])
            if current < degree:
                degree, choice = current, idx
                if degree <= 1:
                    break
        if degree > 1 and count(live) >= 2 * need - 1:
            members, used = 0, 0
            probe = live
            while probe:
                idx = 63 - leading_zeros(np.uint64(probe))
                probe ^= 1 << idx
                row = odd[idx]
                touched = np.uint32(0)
                others = members & links[idx]
                while others:
                    prev = 63 - leading_zeros(np.uint64(others))
                    mask = conn[row, odd[prev] & 1023] & free[row]
                    if mask & touched:
                        break
                    touched |= mask
                    others ^= 1 << prev
                if not others:
                    members |= 1 << idx
                    used += 1
                    if used >= 2 * need - 1:
                        out[cursor] = 0x21
                        out[cursor + 1] = 2
                        out[cursor + 2] = used + count(taken)
                        cursor += 3
                        result = taken | members
                        while result:
                            slot = 63 - leading_zeros(np.uint64(result))
                            result ^= 1 << slot
                            cursor = store(out, cursor, odd[slot])
                            out[cursor] = 1 + int((taken >> slot) & 1)
                            cursor += 1
                        return cursor
        taken |= 1 << choice
        live &= ~(links[choice] | (1 << choice))
        need -= 1
        if not need:
            out[cursor] = 0x20
            out[cursor + 1] = budget + 1
            cursor += 2
            while taken:
                slot = 63 - leading_zeros(np.uint64(taken))
                taken ^= 1 << slot
                cursor = store(out, cursor, odd[slot])
            return cursor
    return cursor


@njit(cache=True)
def half_pack(odd, num, free, conn, size, budget, out, cursor):
    full = (1 << size) - 1
    used = full
    weight = 2 * size
    for idx in range(size, num):
        if weight + num - idx <= 2 * budget:
            break
        row = odd[idx]
        available = free[row]
        overlap = np.uint32(0)
        hits = 0
        active = used
        while active:
            other = 63 - leading_zeros(np.uint64(active))
            shared = conn[row, odd[other] & 1023] & available
            if shared & overlap:
                break
            overlap |= shared
            hits |= int(shared != 0) << other
            active ^= 1 << other
        if not active:
            used |= 1 << idx
            weight += 1 - count(hits & full)
            full &= ~hits
            if weight > 2 * budget:
                out[cursor] = 0x21
                out[cursor + 1] = 2
                out[cursor + 2] = count(used)
                cursor += 3
                while used:
                    slot = 63 - leading_zeros(np.uint64(used))
                    used ^= 1 << slot
                    cursor = store(out, cursor, odd[slot])
                    out[cursor] = 1 + int((full >> slot) & 1)
                    cursor += 1
                break
    return cursor


@njit(cache=True)
def degree_choice(odd, num, branch, free, rows, qubits, columns):
    threshold = count(free[branch]) + 1
    best = 1 << 52
    for idx in range(num):
        row = odd[idx]
        mask = np.uint64(free[row])
        if count(mask) > threshold:
            continue
        cost = 0
        while mask:
            pos = 63 - leading_zeros(mask)
            mask ^= np.uint64(1) << np.uint64(pos)
            bit = qubits[rows[row] + pos]
            cost += 1 << max(0, 14 - (columns[bit + 1] - columns[bit]))
        if cost <= best:
            branch, best = row, cost
    return branch


@njit(cache=True, inline="always")
def resize(bit, free, columns, checks, switches):
    for pos in range(columns[bit], columns[bit + 1]):
        free[checks[pos]] ^= switches[pos]


@njit(cache=True)
def blocked_branch(
    bit,
    odd,
    num,
    free,
    branch,
    stptr,
    stidx,
    weights,
    lead,
    hits,
    state,
    columns,
    checks,
    switches,
    tracking,
    depth,
    mixed,
    rows,
    qubits,
):
    genptr, genidx, banned, trail, starts, masks = tracking
    end = starts[depth]
    for pos in range(stptr[bit], stptr[bit + 1]):
        gen = stidx[pos]
        twice = 2 * (hits[gen] + 1)
        if twice < weights[gen] or (twice == weights[gen] and state[lead[gen]] == 1):
            continue
        for item in range(genptr[gen], genptr[gen + 1]):
            other = genidx[item]
            if banned[other] or state[other] or (twice == weights[gen] and lead[gen] == other):
                continue
            banned[other] = 1
            trail[end] = other
            end += 1
            resize(other, masks, columns, checks, switches)
    starts[depth + 1] = end
    if not end and not mixed:
        return branch
    score = 4096
    for idx in range(num):
        row = odd[idx]
        active = free[row] & ~masks[row]
        cost = count(active)
        if mixed:
            scan = np.uint64(active)
            cost = 0
            while scan:
                slot = 63 - leading_zeros(scan)
                scan ^= np.uint64(1) << np.uint64(slot)
                other = qubits[rows[row] + slot]
                cost += 1 << max(1, 6 - (columns[other + 1] - columns[other]))
        if cost <= score:
            branch, score = row, cost
    return branch


@njit(cache=True)
def batch(target, limit, mode, static, scratch, out):
    (
        rows,
        qubits,
        columns,
        checks,
        stptr,
        stidx,
        weights,
        lead,
        hashes,
        table,
        switches,
        conn,
        roots,
        rootq,
        basis,
        original_g,
        grefs,
        shells,
    ) = static
    (free, sigma, hits, state, odd, sizes, packs, candidates, indices, total, meta, temp, marks, tracking, used) = (
        scratch
    )
    genptr, genidx, banned, trail, starts, masks = tracking
    depth, hashval = meta[0], meta[1]
    mixed = mode == MIXED
    if mixed:
        mode = BLOCK
    cursor, visits = 0, 0
    while visits < limit and cursor < len(out) - 1024:
        visits += 1
        prev = depth - 1
        bit = candidates[prev, indices[prev]]
        state[bit] = 1
        hashval ^= hashes[bit]
        for pos in range(columns[bit], columns[bit + 1]):
            row = checks[pos]
            sigma[row] ^= 1
            free[row] ^= switches[pos]
        stab = -1
        for pos in range(stptr[bit], stptr[bit + 1]):
            gen = stidx[pos]
            hits[gen] += 1
            twice = 2 * hits[gen]
            if twice > weights[gen] or (twice == weights[gen] and state[lead[gen]] != 1):
                stab = gen
        budget = target - depth
        if not hashval and not sigma.any():
            if not len(basis):
                out[cursor] = 3
                return cursor + 1, visits, 3
            if not is_stab(state, basis, temp):
                out[cursor] = 3
                return cursor + 1, visits, 2
        elif budget == 0:
            pass
        elif stab >= 0:
            out[cursor] = 0x24
            if stab < original_g:
                out[cursor + 1] = 1
                cursor = store(out, cursor + 2, stab)
            else:
                extra = stab - original_g
                out[cursor + 1] = grefs[extra, 0]
                cursor += 2
                for item in range(grefs[extra, 0]):
                    cursor = store(out, cursor, grefs[extra, 1 + item])
        else:
            num = 0
            inherited = 0
            for idx in range(sizes[prev]):
                row = odd[prev, idx]
                if sigma[row]:
                    odd[depth, num] = row
                    num += 1
                    inherited += int(idx < packs[prev])
            for pos in range(columns[bit], columns[bit + 1]):
                row = checks[pos]
                if sigma[row]:
                    odd[depth, num] = row
                    num += 1
            sizes[depth] = num
            if budget <= 2:
                branch = odd[depth, 0]
                packsize = 0
            else:
                packsize, branch = select(odd[depth], num, free, conn, inherited, budget)
                if packsize == budget and num > budget:
                    packsize, branch = augment(odd[depth], num, free, conn, packsize, branch, marks)
            start = cursor
            if mode == TRIPLES and budget >= 3 and packsize == budget:
                cursor = triple_lift(odd[depth], packsize, free, conn, sigma, rows, qubits, checks, marks, out, cursor)
            if budget >= 3 and packsize <= budget and budget < num <= 30:
                if mode == HALF and num + packsize > 2 * budget:
                    cursor = half_pack(odd[depth], num, free, conn, packsize, budget, out, cursor)
                if cursor == start and (budget - 1 <= packsize or mode == HALF):
                    cursor = residual(odd[depth], num, free, conn, packsize, budget, marks, out, cursor)
            if (
                shells[-1]
                and start == cursor
                and budget >= 3
                and packsize <= budget
                and budget - packsize < 5
                and 2 * packsize > budget
                and rings.extend(odd[depth], packsize, budget, free, sigma, shells, marks, used, state)
            ):
                out[cursor] = 0x20
                out[cursor + 1] = budget + 1
                cursor += 2
                for idx in range(packsize):
                    cursor = store(out, cursor, odd[depth, idx])
                for idx in range(budget + 1 - packsize):
                    cursor = put(out, cursor, len(sigma) + marks[idx])
            elif start != cursor:
                pass
            elif packsize > budget:
                out[cursor] = 0x20
                out[cursor + 1] = packsize
                cursor += 2
                for idx in range(packsize):
                    cursor = store(out, cursor, odd[depth, idx])
            elif budget <= 2 and not possible(branch, budget, rows, qubits, hashval, hashes, table, state):
                out[cursor] = 0x26
                cursor = store(out, cursor + 1, branch)
            else:
                if mode == DEGREE and budget >= 3:
                    branch = degree_choice(odd[depth], num, branch, free, rows, qubits, columns)
                if mode == BLOCK:
                    if budget >= 3:
                        branch = blocked_branch(
                            bit,
                            odd[depth],
                            num,
                            free,
                            branch,
                            stptr,
                            stidx,
                            weights,
                            lead,
                            hits,
                            state,
                            columns,
                            checks,
                            switches,
                            tracking,
                            depth,
                            mixed,
                            rows,
                            qubits,
                        )
                    else:
                        starts[depth + 1] = starts[depth]
                packs[depth] = packsize
                out[cursor] = 0x10
                cursor = store(out, cursor + 1, branch)
                many = 0
                for pos in range(rows[branch], rows[branch + 1]):
                    child = qubits[pos]
                    if not state[child]:
                        candidates[depth, many] = child
                        many += 1
                if many:
                    total[depth] = many
                    indices[depth] = 0
                    depth += 1
                    continue
                if mode == BLOCK:
                    for offset in range(starts[depth], starts[depth + 1]):
                        banned[trail[offset]] = 0
                        resize(trail[offset], masks, columns, checks, switches)
        while True:
            depth -= 1
            which = indices[depth]
            bit = candidates[depth, which]
            hashval ^= hashes[bit]
            for pos in range(columns[bit], columns[bit + 1]):
                sigma[checks[pos]] ^= 1
            for pos in range(stptr[bit], stptr[bit + 1]):
                hits[stidx[pos]] -= 1
            if which + 1 < total[depth]:
                state[bit] = 2
                if depth == 0:
                    for pos in range(roots[which] + 1, roots[which + 1]):
                        other = rootq[pos]
                        state[other] = 2
                        resize(other, free, columns, checks, switches)
                indices[depth] += 1
                depth += 1
                break
            if not depth:
                out[cursor] = 2
                return cursor + 1, visits, 1
            if mode == BLOCK:
                for offset in range(starts[depth], starts[depth + 1]):
                    banned[trail[offset]] = 0
                    resize(trail[offset], masks, columns, checks, switches)
            for idx in range(which + 1):
                other = candidates[depth, idx]
                state[other] = 0
                resize(other, free, columns, checks, switches)
    meta[0], meta[1] = depth, hashval
    return cursor, visits, 0


@njit(cache=True)
def sort_roots(order, labels):
    mapping = np.full(len(order), -1, np.int32)
    roots = np.zeros(len(order) + 1, np.int64)
    members = np.empty_like(order)
    count = 0
    for bit in order:
        label = labels[bit]
        if mapping[label] < 0:
            mapping[label] = count
            count += 1
        roots[mapping[label] + 1] += 1
    roots = np.cumsum(roots[: count + 1])
    cursor = roots.copy()
    for bit in order:
        index = mapping[labels[bit]]
        members[cursor[index]] = bit
        cursor[index] += 1
    return roots, members


class Tree:
    def __init__(self, data, gdata, order, groups, syms, basis, extras=(), gen_extra=()):
        rows, qubits, columns, checks = data[:4]
        genptr, genidx, stptr, stidx, weights = gdata[:5]
        self.bits, self.rows = len(order), len(rows) - 1
        self.stabs = len(weights)
        self.gdata = genptr, genidx
        grefs = np.zeros((len(gen_extra), 4), np.int32)
        for idx, ref in enumerate(gen_extra):
            grefs[idx, 0] = len(ref)
            grefs[idx, 1 : len(ref) + 1] = ref
        qubits = qubits.copy()
        priority, lead = apply_order(order, rows, qubits, genptr, genidx)
        random = np.random.default_rng(137)
        hashes = make_hashes(columns, checks, random.integers(1, 2**63, self.rows, dtype=np.int64))
        table = make_table(hashes)
        self.free, switches, conn = prepare(rows, qubits, columns, checks, min(self.rows, 1024))
        if isinstance(groups, np.ndarray):
            labels = groups
        else:
            labels = np.empty_like(order)
            for index, group in enumerate(groups):
                labels[group] = index
        self.roots, self.rootq = sort_roots(order, labels)
        self.static = (
            rows,
            qubits,
            columns,
            checks,
            stptr,
            stidx,
            weights,
            lead,
            hashes,
            table,
            switches,
            conn,
            self.roots,
            self.rootq,
            basis,
            self.stabs - len(gen_extra),
            grefs,
            rings.empty(),
        )
        self.syms = syms
        self.order = order
        self.header = header(self.bits, self.rows - len(extras), order, extras=extras, syms=syms)
        self.root = b"\x13" + varint(len(syms)) + b"".join(varint(idx) for idx in range(len(syms)))
        self.out = np.empty(524288, np.uint8)

    def add_shells(self, width):
        rows, qubits, columns, checks = self.static[:4]
        if (
            rows[1] not in (6, 7, 8)
            or not np.all(np.diff(rows) == rows[1])
            or not np.all(np.diff(columns) >= 3)
            or not 1 <= width <= 128 // (rows[1] * rows[1])
            or len(qubits) * self.rows > 24000000
        ):
            return False
        perms = np.array(self.syms, np.int64).reshape(len(self.syms), self.bits)
        data = rings.build(rows, qubits, columns, checks, width, perms)
        if not data[-1]:
            return False
        self.static = self.static[:-1] + (data,)
        self.header = rings.encode(self.order, self.syms, self.rows, data[0])
        return True

    def add_triples(self):
        columns, checks = self.static[2:4]
        if len(checks) > self.rows * 64 or self.rows < 32 or not np.all(np.diff(columns) == 3):
            return False
        refs = triple_pairs(checks)
        payload = rings.encode(self.order, self.syms, self.rows, refs)[9:] + bytes(5)
        self.header = b"FDLB\x05" + len(payload).to_bytes(4, "little") + payload
        return True

    def reset(self, target):
        candidates = np.empty((target + 1, max(32, len(self.roots))), np.int32)
        candidates[0, : len(self.roots) - 1] = self.rootq[self.roots[:-1]]
        total = np.zeros(target + 1, np.int64)
        total[0] = len(self.roots) - 1
        self.scratch = (
            self.free.copy(),
            np.zeros(self.rows, np.uint8),
            np.zeros(self.stabs, np.int32),
            np.zeros(self.bits, np.uint8),
            np.empty((target + 1, self.rows), np.int32),
            total.copy() * 0,
            total.copy() * 0,
            candidates,
            total.copy() * 0,
            total,
            np.array([1, 0], np.int64),
            np.empty((self.bits + 63) // 64, np.uint64),
            np.empty(self.rows, np.int32),
            (
                *self.gdata,
                np.zeros(self.bits, np.uint8),
                np.empty(self.bits, np.int32),
                np.zeros(target + 2, np.int64),
                np.zeros(self.rows, np.uint32),
            ),
            np.zeros(self.bits, np.uint8),
        )

    def level(self, target, mode, ctx, limit=1 << 50):
        self.reset(target)
        if ctx is not None:
            ctx.proof(b"\x01" + varint(target) + self.root)
        nodes = 0
        size = 0
        while True:
            length, visits, outcome = batch(
                target, min(24576, limit - nodes), mode, self.static, self.scratch, self.out
            )
            nodes += visits
            size += length
            if ctx is not None:
                ctx.proof(self.out[:length].tobytes())
            if outcome:
                return outcome, nodes, size
            if nodes >= limit or (ctx is not None and ctx.time_left() < 0.012):
                if ctx is not None:
                    ctx.proof(b"\x03")
                return 0, nodes, size
