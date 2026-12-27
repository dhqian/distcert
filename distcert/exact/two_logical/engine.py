"""The compiled proof search of current.

walk proves one level. Below the root of each qubit orbit it splits on the logical classes (SPLIT_CLASS) when class
rows are declared, branches on odd checks (SPLIT_CHECK, or SPLIT_CHECK_ORD with its own qubit order) and on single
qubits, and closes nodes by CLOSE_STAB with a stabilizer or an extra stabilizer, by packings of odd checks (CLOSE_PACK,
or CLOSE_LP with weights 1/2 and 1), and by the fractional packings with class terms that repair computes. Engine
holds the tables, install adds the class pools to the header, and emit returns the records of the next chunk.
"""

import numpy as np
from numba import njit
from ..binary import low, pop, one
from .geometry import adjacent, words, layout, header, vint
from .repair import repair, buffers


def build(matrix, pools):
    count = len(matrix)
    terms = np.vstack([matrix, *pools])
    rows, cols = np.where(terms)
    offsets = np.r_[0, np.cumsum(np.bincount(rows, minlength=len(terms)))]
    index = count + np.r_[0, np.cumsum(list(map(len, pools)))]
    bits = words(terms[count:].T)
    return offsets.astype(np.int32), cols.astype(np.int32), index.astype(np.int32), bits


@njit(inline="always")
def store(buf, ptr, value):
    while value >= 128:
        buf[ptr] = value | 128
        ptr += 1
        value >>= 7
    buf[ptr] = value
    return ptr + 1


@njit(inline="always")
def conflicts(mask, rid, used, width):
    total = 0
    for part in range(width):
        total += pop(mask[rid, part] & used[part])
    return total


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
                if least == 0:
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


@njit(inline="always")
def measure(mask, free, odd, count, scratch, width):
    for part in range(width):
        first = second = third = fourth = np.uint64(0)
        for idx in range(count):
            row = mask[odd[idx], part]
            fourth |= third & row
            third |= second & row
            second |= first & row
            first |= row
        scratch[2, part] = second & free[part]
        scratch[3, part] = third & free[part]
        scratch[5, part] = fourth & free[part]


@njit(inline="always")
def prioritize(mask, odd, count, scratch, width, temp, bucket, factor, extra):
    for idx in range(33):
        bucket[idx] = 0
    for idx in range(count):
        rid = odd[idx]
        cost = conflicts(mask, rid, scratch[2], width) + factor * conflicts(mask, rid, scratch[3], width)
        if extra:
            cost += extra * conflicts(mask, rid, scratch[5], width)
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


@njit(inline="always")
def compress(mask, ids, count, shared, width, out):
    removed = np.uint64(0)
    promoted = np.uint64(0)
    for step in range(count):
        idx = count - 1 - step
        if removed & (one << idx):
            continue
        rid = ids[idx]
        degree = conflicts(mask, rid, shared, width)
        if degree > 1:
            continue
        if degree:
            part = 0
            while not (mask[rid, part] & shared[part]):
                part += 1
            bit = mask[rid, part] & shared[part]
            for peer in range(count):
                if peer != idx and mask[ids[peer], part] & bit:
                    removed |= one << peer
                    for slot in range(width):
                        shared[slot] &= ~mask[ids[peer], slot]
                    break
        promoted |= one << idx
    full = pop(promoted)
    target = count - 2 * full
    size = 0
    for idx in range(count):
        if promoted & (one << idx):
            out[size] = -1 - ids[idx] if target > 0 else ids[idx]
            size += 1
    if target <= 0:
        return (count + 1) // 2
    rest = ((one << count) - one) & ~(removed | promoted)
    for idx in range(target):
        out[size] = ids[low(rest)]
        size += 1
        rest &= rest - one
    return -size


@njit(cache=True, no_cfunc_wrapper=True)
def walk(data, memory, buf, level, state, params, stats, pad, extras):
    book, work, configs, minimal, warm = extras
    mask, columns, stabcols, stabmask, sources, order, starts, kernel = data
    chosen, synd, avail, branch, path, endings, lengths, scratch, temp, bucket, cand, pack, sample, cheap = memory
    width = len(pad) or mask.shape[1]
    output = 0
    depth, root = state[0], state[1]
    label = state[2]
    classes = len(book[2]) - 1 if level > 1 else 0
    while output < len(buf) - 65536:
        if depth == 0:
            if label + 1 < classes:
                root -= 1
                label += 1
            else:
                label = 0
            if root + 1 == len(starts):
                buf[output] = 2
                return output + 1, -1
            if not label:
                for bit in range(starts[root], starts[root + 1]):
                    avail[0, bit >> 6] ^= one << (bit & 63)
                if classes:
                    buf[output] = 0x14
                    output += 1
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
                        output = store(buf, output, item if item >= 0 else -1 - item)
                        if half:
                            buf[output] = 1 if item >= 0 else 2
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
        stats[0, depth] += 1
        if root <= 32:
            stats[31 + root, 0] += 1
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
                stats[1, depth] += 1
                depth -= 1
                continue
        free = avail[depth]
        discounted = False
        if params[9]:
            for part in range(width):
                if cheap[depth, part] & free[part]:
                    discounted = True
                scratch[6, part] = free[part] & cheap[depth, part]
        need = budget + 1
        cap = params[1] + 1
        chain = branch[depth]
        ids = pack[depth]
        valid = False
        size = cap
        if count >= need:
            if params[0] < 3:
                size = build_pack(mask, free, cand, count, scratch, ids, need, cap, chain, width, False)
            if size and params[0]:
                measure(mask, free, cand, count, scratch, width)
                valid = True
                prioritize(mask, cand, count, scratch, width, temp, bucket, params[5], params[6])
                take = build_pack(
                    mask, free, temp[len(temp) // 2 :], count, scratch, temp, need, min(size, cap), chain, width, False
                )
                if take < size:
                    for idx in range(need):
                        ids[idx] = temp[idx]
                    size = take
                if params[0] in (2, 3) and size > 0 and count > 2 * budget:
                    taken = 2 * budget + 1
                    take = build_pack(
                        mask,
                        free,
                        temp[len(temp) // 2 :],
                        count,
                        scratch,
                        temp,
                        taken,
                        min(size, cap),
                        chain,
                        width,
                        True,
                    )
                    if take < size and take < cap:
                        if params[7] and taken <= 63:
                            need = compress(mask, temp, taken, scratch[0], width, ids)
                        else:
                            need = -taken
                            for idx in range(taken):
                                ids[idx] = temp[idx]
                        size = take
                        stats[14 + take, depth] += 1
        path[depth] = 0
        if classes and depth >= minimal and size >= cap and depth <= 10:
            config = configs[depth]
            used, den, steps = repair(
                book, work, chosen[depth], free, bit, cand, count, budget, config, depth, label, stats
            )
            stats[20, depth] += 1
            stats[21, depth] += steps
            if used:
                stats[22, depth] += 1
                stats[23, depth] += used
                buf[output] = 0x21
                output = store(buf, output + 1, den)
                output = store(buf, output, used)
                for pos in range(used):
                    output = store(buf, output, work[5][pos])
                    output = store(buf, output, work[6][pos])
                depth -= 1
                continue
            if not warm:
                work[-1][0][depth] = 0
        elif classes and warm and depth >= minimal:
            work[-1][0][depth] = 0
        if len(sample) and stats[30, 0] < len(sample) and stats[0, depth] % 43 == 0:
            pos = stats[30, 0]
            sample[pos, 0] = depth
            sample[pos, 1] = min(size, cap)
            sample[pos, 2] = count
            for part in range(width):
                sample[pos, 3 + part] = chosen[depth, part]
                sample[pos, 3 + width + part] = free[part]
            stats[30, 0] += 1
        if size < cap:
            stats[2 + size, depth] += 1
            endings[depth] = need
            lengths[depth] = size
            continue
        if not valid:
            measure(mask, free, cand, count, scratch, width)
        best = -1
        bestval = 1 << 30
        for idx in range(count):
            rid = cand[idx]
            price = conflicts(mask, rid, free, width) * 16
            if discounted:
                price -= 15 * conflicts(mask, rid, scratch[6], width)
            price -= conflicts(mask, rid, scratch[2], width) * params[2]
            price -= conflicts(mask, rid, scratch[3], width) * params[3]
            if price < bestval:
                bestval = price
                best = rid
        custom = params[8] != 0 and depth <= params[10]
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
                cost = hits * params[8]
                pos = idx
                while pos and temp[pos - 1] > cost:
                    chain[pos] = chain[pos - 1]
                    temp[pos] = temp[pos - 1]
                    pos -= 1
                temp[pos] = cost
                chain[pos] = peer
            for idx in range(size):
                output = store(buf, output, order[chain[idx]])
        stats[12, depth] += 1
        stats[13, depth] += size
        endings[depth] = 0
        lengths[depth] = size
    state[0] = depth
    state[1] = root
    state[2] = label
    return output, 0


def padded(mat, width):
    buf = np.zeros((mat.shape[0], width), np.uint64)
    packed = words(mat)
    buf[:, : packed.shape[1]] = packed
    return buf


class Engine:
    def __init__(self, check, stabilizer, orig, gens, logical, first=-1):
        mat, checksrc = check
        stab, stabsrc = stabilizer
        size = mat.shape[1]
        order, starts = layout(mat, gens, first)
        self.order = order
        self.head = header(size, orig, checksrc, order, gens)
        self.split = vint(0x13, len(gens), *range(len(gens)))
        self.width = max(4, (size + 63) // 64)
        if self.width <= 12:
            self.width = (self.width + 3) // 4 * 4
            self.pad = (0,) * self.width
        else:
            self.pad = ()
        self.size = size
        mat = mat[:, order]
        stab = stab[:, order]
        sources = np.zeros((len(stab), 3 + max(map(len, stabsrc), default=0)), np.int32)
        sources[:, 0] = stab.argmax(1)
        sources[:, 1] = stab.sum(1)
        for rid, src in enumerate(stabsrc):
            sources[rid, 2] = len(src)
            sources[rid, 3 : 3 + len(src)] = src
        self.data = (
            padded(mat, self.width),
            words(mat.T),
            adjacent(stab.T),
            padded(stab, self.width),
            sources,
            order,
            starts,
            padded(logical[:, order], self.width),
        )
        # empirical settings of the search (params) and of the class-term packings (config)
        self.params = np.array([1, 4, 4, 0, 0, 1, 0, 0, 0, 0, 0], np.int64)
        self.buf = np.empty(512 * 1024, np.uint8)
        self.book = build(mat, [])
        self.minimal = 4
        self.warm = 1
        self.config = np.array([55, 1800, 9, 23, 78, 130, 6, 300, 900, 12, 20], np.int32)

    def install(self, check, pools):
        pools = [pool[: len(pool) // 64 * 64] for pool in pools]
        assert all(len(pool) for pool in pools)
        body = bytearray(self.head[9:-4])
        body.extend(vint(len(pools)))
        for pool in pools:
            supp = np.flatnonzero(pool[0])
            body.extend(vint(len(supp), *supp))
        body.extend(vint(sum(map(len, pools))))
        for label, pool in enumerate(pools):
            for row in pool:
                supp = np.flatnonzero(row)
                body.extend(vint(label + 1, len(supp), *supp))
        body.extend(bytes(2))
        self.head = self.head[:5] + len(body).to_bytes(4, "little") + body
        self.book = build(check[:, self.order], [pool[:, self.order] for pool in pools])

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
        self.memory = (
            chosen,
            syndrome,
            free,
            branch,
            *stack,
            scratch,
            temp,
            bucket,
            cand,
            pack,
            np.empty((0, 3 + 2 * self.width), np.uint64),
            np.zeros_like(chosen),
        )
        self.state = np.array([0, 0, len(self.book[2])], np.int32)
        config = self.config.copy()
        if level <= 17:
            config[:] = 55, 1300, 9, 23, 92, 130, 6, 430, 550, 12, 20
        self.extras = (
            self.book,
            buffers(self.book, self.size, depth),
            np.tile(config, (depth, 1)),
            self.minimal,
            self.warm,
        )
        self.stats = np.zeros((64, depth), np.int64)
        self.level = int(level)

    def emit(self):
        size, status = walk(
            self.data, self.memory, self.buf, self.level, self.state, self.params, self.stats, self.pad, self.extras
        )
        if status > 0:
            support = self.order[
                np.flatnonzero(np.unpackbits(self.memory[0][status].view(np.uint8), bitorder="little"))
            ]
            return self.buf[:size].tobytes(), support
        return self.buf[:size].tobytes(), None if status == 0 else []
