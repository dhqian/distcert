"""Bit-mask kernels of heavy_columns.residual. make_kernel() builds the depth-first search of one stage for row masks of
3 or 6 words (up to 192 or 384 qubits); it writes SPLIT_CHECK, SPLIT_QUBIT and CLOSE_LP packings of odd checks and pair
sums, and returns at the end of the stage, when the output buffer is nearly full or at a node of zero syndrome."""

import numpy as np
from llvmlite import ir
from numba import njit, types
from numba.extending import intrinsic


@intrinsic
def bits(typingctx, value):
    def codegen(context, builder, signature, args):
        return builder.ctpop(args[0])

    return types.int64(types.uint64), codegen


@intrinsic
def first(typingctx, value):
    def codegen(context, builder, signature, args):
        return builder.cttz(args[0], ir.Constant(ir.IntType(1), 0))

    return types.int64(types.uint64), codegen


def workspace(arrays, count):
    size = len(arrays[0])
    height = len(arrays[2])
    width = arrays[3].shape[1]
    masks = np.zeros((size + 2, width), np.uint64)
    masks[0, :] = np.iinfo(np.uint64).max
    stack = np.zeros((size + 2, 3), np.int32)
    dfs = (stack, masks, np.zeros(6, np.int64), np.zeros(height, np.int32), np.full(height, -1, np.int32))
    loads = np.zeros((12, width), np.uint64)
    buf = np.zeros((11, 14 * height + size + 16), np.int32)
    stats = np.zeros((256, 32), np.int64)
    tmp = (loads, buf, np.zeros(count, np.int32), stats)
    return arrays, dfs, tmp


@njit(inline="always")
def put(out, pos, value):
    if value >= 128:
        out[pos] = value | 128
        pos += 1
        value >>= 7
        while value >= 128:
            out[pos] = value | 128
            value >>= 7
            pos += 1
    out[pos] = value
    return pos + 1


@njit(_nrt=False)
def emit(out, pos, denom, labels, count, agg, extra, scale, center, more):
    if count + more < 128 and denom * scale < 128 and len(agg) <= 16384:
        for idx in range(count):
            agg[np.uint32(labels[idx])] += scale
        if more:
            agg[center] -= more - 1
            for idx in range(more):
                labels[count + idx] = extra[idx]
                agg[np.uint32(extra[idx])] += 1
        cursor = pos + 3
        nterms = 0
        for idx in range(count + more):
            label = np.uint32(labels[idx])
            mass = agg[label]
            agg[label] = 0
            wide = int(label >= 128)
            out[cursor] = (label & 127) | (wide << 7)
            out[cursor + 1] = label >> 7
            if mass < 128:
                out[cursor + 1 + wide] = mass
                cursor += (2 + wide) * int(mass != 0)
            else:
                cursor = put(out, cursor + 1 + wide, mass)
            nterms += int(mass != 0)
        out[pos] = 0x21
        out[pos + 1] = denom * scale
        out[pos + 2] = nterms
        return cursor
    unique = 0
    for idx in range(count):
        tag = labels[idx]
        if not agg[tag]:
            labels[unique] = tag
            unique += 1
        agg[tag] += scale
    if more:
        agg[center] -= more - 1
        for idx in range(more):
            tag = extra[idx]
            if not agg[tag]:
                labels[unique] = tag
                unique += 1
            agg[tag] += 1
    out[pos] = 0x21
    pos = put(out, pos + 1, denom * scale)
    pos = put(out, pos, unique)
    for idx in range(unique):
        tag = labels[idx]
        pos = put(out, pos, tag)
        pos = put(out, pos, agg[tag])
        agg[tag] = 0
    return pos


@njit(inline="always")
def toggle(col, columns, odd, active, index):
    for slot in range(1, columns[col, 0] + 1):
        row = np.uint32(columns[col, slot])
        loc = index[row]
        if loc >= 0:
            odd -= 1
            last = np.uint32(active[odd])
            active[loc] = last
            index[last] = loc
            index[row] = -1
        else:
            index[row] = odd
            active[odd] = row
            odd += 1
    return odd


@njit(inline="always")
def bit(col):
    return np.uint64(1) << np.uint64(col & 63)


def make_kernel(fixed):
    lanes = 4 if fixed == 3 else 8

    @njit(inline="always")
    def span(mask):
        return fixed

    @intrinsic
    def add_load(typingctx, table, load, free, row, mate, denom):
        def generate(context, builder, signature, args):
            word = ir.IntType(64)
            vector = ir.VectorType(word, lanes)
            ptr = vector.as_pointer()

            def array(offset):
                kind = signature.args[offset]
                data = context.make_array(kind)(context, builder, args[offset]).data
                return builder.bitcast(data, ptr)

            def number(offset):
                return context.cast(builder, args[offset], signature.args[offset], types.int64)

            rows = array(0)
            state = array(1)
            capacity = number(5)
            first_row = builder.load(builder.gep(rows, [number(3)]), align=8)
            second_row = builder.load(builder.gep(rows, [number(4)]), align=8)
            value = builder.and_(builder.xor(first_row, second_row), builder.load(array(2), align=8))
            carry = value
            for offset in range(6, 0, -1):
                before = builder.block
                with builder.if_then(builder.icmp_signed(">", capacity, word(offset))):
                    dest = builder.gep(state, [word(5 + offset)])
                    previous = builder.load(dest, align=8)
                    builder.store(builder.or_(previous, carry), dest, align=8)
                    result = builder.and_(previous, carry)
                    end = builder.block
                join = builder.phi(vector)
                join.add_incoming(result, end)
                join.add_incoming(value, before)
                carry = join
            dest = builder.gep(state, [word(5)])
            builder.store(builder.or_(builder.load(dest, align=8), carry), dest, align=8)
            return context.get_dummy_value()

        return types.void(table, load, free, row, mate, denom), generate

    @njit(_nrt=False)
    def rank(mask, free, odd, active, load, buf):
        width = span(mask)
        for word in range(width):
            once = twice = triple = four = five = np.uint64(0)
            for idx in range(odd):
                value = mask[np.uint32(active[idx]), word] & free[word]
                five |= four & value
                four |= triple & value
                triple |= twice & value
                twice |= once & value
                once |= value
            load[0, word] = once
            load[1, word] = twice
            load[2, word] = triple
            load[3, word] = four
            load[4, word] = five
            load[5, word] = np.uint64(0)
            load[6, word] = np.uint64(0)
        for idx in range(8):
            buf[0, idx] = 0
        narrow = -1
        for idx in range(odd):
            row = np.uint32(active[idx])
            double_hits = triple_hits = length = 0
            for word in range(width):
                value = mask[row, word]
                length += bits(value & free[word])
                double_hits += bits(value & load[1, word])
                triple_hits += bits(value & load[2, word])
            cost = double_hits + 2 * triple_hits
            if fixed == 3:
                buf[7, row] = length + 2 * double_hits + 3 * triple_hits
            if not length:
                narrow = row
            bucket = min(7, cost >> 1)
            buf[1, idx] = bucket
            buf[0, bucket] += 1
        for idx in range(1, 8):
            buf[0, idx] += buf[0, idx - 1]
        for idx in range(odd):
            bucket = buf[1, idx]
            buf[0, bucket] -= 1
            buf[2, buf[0, bucket]] = active[idx]
        return narrow

    @njit(inline="always")
    def route(row, mask, columns, pairs, index, load):
        width = span(mask)
        for word in range(width):
            todo = load[6, word] & mask[row, word]
            if not todo:
                continue
            col = word * 64 + first(todo)
            for slot in range(1, columns[col, 0] + 1):
                even = np.int64(np.uint32(columns[col, slot]))
                if index[even] >= 0:
                    continue
                clash = np.uint64(0)
                for part in range(width):
                    clash |= mask[even, part] & load[5, part]
                if clash or pairs[row, even] < 0:
                    continue
                delta = 0
                for part in range(width):
                    change = mask[even, part] & load[6, part]
                    delta += bits(change) - 2 * bits(change & mask[row, part])
                if delta < 0:
                    return even
            break
        return -1

    @njit(inline="always")
    def improve(row, mask, columns, pairs, index, load, proactive, near):
        width = span(mask)
        col = -1
        for word in range(width - 1, -1, -1):
            conflict = load[5, word] & mask[row, word]
            if conflict:
                col = word * 64 + first(conflict)
        best = 1 << 30
        chosen = -2
        if col < 0:
            if not proactive:
                return -1
            return route(row, mask, columns, pairs, index, load)
        outside = np.uint64(0)
        for word in range(width):
            outside |= load[5, word] & mask[row, word] & ~near[col, 1, word]
        if outside:
            return -2
        for slot in range(1, columns[col, 0] + 1):
            even = np.int64(np.uint32(columns[col, slot]))
            if index[even] >= 0:
                continue
            overlap = np.uint64(0)
            for word in range(width):
                value = mask[row, word] ^ mask[even, word]
                overlap |= value & load[5, word]
            if overlap or pairs[row, even] < 0:
                continue
            cost = 0
            for word in range(width):
                value = mask[row, word] ^ mask[even, word]
                cost += bits(value & load[6, word])
            if cost < best:
                chosen = even
                best = cost
        return chosen

    @njit(_nrt=False)
    def sort_again(mask, load, buf, odd):
        width = span(mask)
        for idx in range(16):
            buf[0, idx] = 0
        for idx in range(odd):
            row = np.uint32(buf[2, idx])
            score = 0
            for word in range(width):
                marked = mask[row, word] & load[6, word]
                score += bits(marked) + 2 * bits(marked & load[2, word])
            bucket = min(15, score)
            buf[1, idx] = bucket
            buf[0, bucket] += 1
        for idx in range(1, 16):
            buf[0, idx] += buf[0, idx - 1]
        for idx in range(odd):
            bucket = buf[1, idx]
            buf[0, bucket] -= 1
            buf[8, buf[0, bucket]] = buf[2, idx]
        for idx in range(odd):
            buf[2, idx] = buf[8, idx]

    @njit(_nrt=False)
    def lift(tags, mask, columns, pairs, index, load, buf, plain):
        width = span(mask)
        for idx in range(plain):
            row = np.uint32(buf[5, idx])
            more = 0
            valid = True
            for word in range(width):
                left = load[5, word] & mask[row, word]
                while left:
                    col = word * 64 + first(left)
                    found = -1
                    for slot in range(1, columns[col, 0] + 1):
                        even = np.int64(np.uint32(columns[col, slot]))
                        if index[even] >= 0:
                            continue
                        overlap = np.uint64(0)
                        for part in range(width):
                            overlap |= mask[even, part] & load[5, part] & ~mask[row, part]
                        if not overlap and pairs[row, even] >= 0:
                            found = even
                            break
                    if found < 0:
                        valid = False
                        break
                    left &= ~mask[found, word]
                    buf[6, more] = pairs[row, found]
                    more += 1
                if not valid:
                    break
            if valid and more:
                return tags[row], more
        return -1, 0

    @njit(_nrt=False)
    def pack(arrays, free, odd, index, budget, tmp, out, pos, dense):
        cols, starts, tags, mask, columns, rows, pairs, near = arrays
        load, buf, agg, stats = tmp
        width = span(mask)
        count = plain = saved = gap = 0
        last = 2
        for denom in range(2, 8 if dense else 4):
            if denom > 2:
                if gap > 2:
                    break
                for word in range(width):
                    for part in range(denom - 1, 0, -1):
                        load[5 + part, word] = load[4 + part, word]
                    load[5, word] = np.uint64(0)
                sort_again(mask, load, buf, odd)
            for step in range(2):
                limit = odd if step == 0 else saved
                saved = 0
                for idx in range(limit):
                    row = np.uint32(buf[2 + step, idx])
                    even = improve(row, mask, columns, pairs, index, load, denom >= (4 if fixed == 3 else 3), near)
                    if even == -2:
                        continue
                    if even < 0:
                        buf[5, plain] = row
                        plain += 1
                        tag = tags[row]
                    else:
                        tag = pairs[row, even]
                    buf[4, count] = tag
                    count += 1
                    if count > denom * budget:
                        stats[budget, min(3, denom)] += 1
                        return emit(out, pos, denom, buf[4], count, agg, buf[6], 1, 0, 0), 0, denom
                    if step == 0:
                        buf[3, saved] = row
                        saved += 1
                    add_load(mask, load, free, row, even if even >= 0 else len(tags), denom)
            if count == denom * budget:
                center, more = lift(tags, mask, columns, pairs, index, load, buf, plain)
                if more:
                    stats[budget, 2 + min(3, denom)] += 1
                    return emit(out, pos, denom, buf[4], count, agg, buf[6], more + 1, center, more), 0, denom
            gap = denom * budget - count
            last = denom
        return pos, gap, last

    @njit(_nrt=False)
    def choose(arrays, free, active, odd, gap, denom, load, buf, dense, wide, budget, index):
        cols, starts, tags, mask, columns, rows, pairs, near = arrays
        width = span(mask)
        for hits in range(4, 1, -1):
            if gap <= (2 * hits if wide else denom):
                lowest = 1 << 50
                picked = -1
                for word in range(width):
                    todo = load[hits, word]
                    while todo:
                        col = word * 64 + first(todo)
                        if fixed != 3:
                            return -1 - col
                        todo &= todo - np.uint64(1)
                        penalty = 0
                        for slot in range(1, columns[col, 0] + 1):
                            row = np.uint32(columns[col, slot])
                            if index[row] >= 0:
                                penalty += buf[7, row]
                        if penalty < lowest:
                            picked = col
                            lowest = penalty
                if picked >= 0:
                    return -1 - picked
        if dense and (wide or budget >= 7):
            for idx in range(odd):
                row = active[idx]
                extra = 8
                for word in range(width):
                    extra -= bits(mask[row, word] & free[word]) + bits(mask[row, word] & load[1, word])
                buf[9, row] = extra
            for word in range(width):
                todo = load[0, word]
                while todo:
                    col = 64 * word + first(todo)
                    todo &= todo - np.uint64(1)
                    degree = columns[col, 0]
                    price = (4 if wide else -4) - (degree - 5) * 10
                    for part in range(width):
                        value = near[col, 0, part]
                        price += bits(value & load[0, part]) + bits(value & load[1, part])
                    for slot in range(1, degree + 1):
                        price += buf[9, columns[col, slot]]
                    price = max(1, price)
                    buf[10, col] = price + ((price * price * 24) >> 8)
            chosen = -1
            best = 1 << 40
            for idx in range(odd):
                row = active[idx]
                buf[9, row] = 0
                cost = 0
                for word in range(width):
                    todo = mask[row, word] & free[word]
                    while todo:
                        cost += buf[10, 64 * word + first(todo)]
                        todo &= todo - np.uint64(1)
                if cost < best:
                    best = cost
                    chosen = row
            return chosen
        best = 1 << 40
        chosen = -1
        for idx in range(odd):
            row = active[idx]
            cost = 0
            for word in range(width):
                value = mask[row, word]
                cost += 4 * bits(value & free[word]) + bits(value & load[1, word]) + 2 * bits(value & load[2, word])
            if cost < best:
                best = cost
                chosen = row
        return chosen

    @njit(_nrt=False)
    def search(arrays, dfs, tmp, level, out, options):
        cols, starts, tags, mask, columns, rows, pairs, near = arrays
        stack, masks, state, active, index = dfs
        load, buf, agg, stats = tmp
        width = span(mask)
        pos = 0
        depth, weight, odd = state[0], state[1], state[2]
        dense, wide = options
        stop = len(out) - 2048 - 40 * (level + rows.shape[1])
        while pos < stop:
            branch = stack[depth, 0]
            nextpos = stack[depth, 1]
            col = -1
            include = True
            if not depth:
                if nextpos >= len(starts) - 1:
                    return pos, 0
                col = starts[nextpos]
                if nextpos:
                    for old in range(starts[nextpos - 1], col):
                        masks[0, old >> 6] &= ~bit(old)
                stack[0, 1] = nextpos + 1
            elif branch < 0:
                if nextpos < 2:
                    col = -1 - branch
                    include = not nextpos
                    stack[depth, 1] = nextpos + 1
            else:
                while nextpos < rows[branch, 0]:
                    nextpos += 1
                    cand = rows[branch, nextpos]
                    if masks[depth, cand >> 6] & bit(cand):
                        col = cand
                        stack[depth, 1] = nextpos
                        break
            if col < 0:
                old = stack[depth, 2]
                if old >= 0:
                    odd = toggle(old, columns, odd, active, index)
                    weight -= 1
                depth -= 1
                continue
            masks[depth, col >> 6] &= ~bit(col)
            if include:
                odd = toggle(col, columns, odd, active, index)
                weight += 1
            depth += 1
            stack[depth, 2] = col if include else -1
            stack[depth, 0] = -1
            stack[depth, 1] = 2
            budget = level - weight
            stats[budget, 0] += 1
            if not odd:
                state[0], state[1], state[2] = depth, weight, odd
                return pos, 2
            if not budget:
                continue
            for word in range(width):
                masks[depth, word] = masks[depth - 1, word]
            free = masks[depth]
            empty = rank(mask, free, odd, active, load, buf)
            if empty >= 0:
                out[pos] = 0x10
                pos = put(out, pos + 1, tags[empty])
                stats[budget, 1] += 1
                continue
            gap = 2 * (budget - odd)
            denom = 2
            if gap <= 0:
                end, gap, denom = pack(arrays, free, odd, index, budget, tmp, out, pos, dense)
                if end > pos:
                    pos = end
                    continue
            branch = choose(arrays, free, active, odd, gap, denom, load, buf, dense, wide, budget, index)
            if branch < 0:
                out[pos] = 0x12
                pos = put(out, pos + 1, cols[-1 - branch])
                stats[budget, 6] += 1
            else:
                out[pos] = 0x10
                pos = put(out, pos + 1, tags[branch])
                stats[budget, 7] += 1
            stats[budget, 8 + min(23, gap)] += 1
            stack[depth, 0] = branch
            stack[depth, 1] = 0
        state[0], state[1], state[2] = depth, weight, odd
        return pos, 1

    return search


small = make_kernel(3)
large = make_kernel(6)


@njit(cache=True, _nrt=False)
def search_three(arrays, dfs, tmp, level, out, options):
    return small(arrays, dfs, tmp, level, out, options)


@njit(cache=True, _nrt=False)
def search_six(arrays, dfs, tmp, level, out, options):
    return large(arrays, dfs, tmp, level, out, options)


kernels = {3: search_three, 6: search_six}
