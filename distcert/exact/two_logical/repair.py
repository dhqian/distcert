"""Fractional packings with class terms for the two_logical search.

repair runs a bounded number of steps of a dual-ascent iteration on the weights of the odd checks and of the class
terms that are odd at the node, starting from the weights of the parent node. The loads are kept as 16-bit integers
and updated with vector code written as LLVM intrinsics. When the total weight exceeds the budget times the largest
load, integer rounds the weights and the caller writes a CLOSE_LP record.
"""

from llvmlite import ir
from numba.extending import register_jitable
from numba import types, njit
from numba.extending import intrinsic
from numba.core import cgutils
import numpy as np
from ..binary import low, one, pop


def access(context, builder, signature, arguments):
    src = context.make_array(signature.args[0])(context, builder, arguments[0]).data
    key = context.make_array(signature.args[1])(context, builder, arguments[1]).data
    vec = ir.VectorType(ir.IntType(16), 32)
    for part in range(8):
        num = ir.Constant(ir.IntType(32), part)
        offset = ir.Constant(ir.IntType(32), 32 * part)
        mask = builder.load(builder.gep(key, [num]))
        active = builder.bitcast(mask, ir.VectorType(ir.IntType(1), 32))
        ptr = builder.bitcast(builder.gep(src, [offset]), vec.as_pointer())
        yield ptr, active, builder.load(ptr, align=2)


@intrinsic
def evaluate(typingctx, src, key):
    def gen(context, builder, signature, arguments):
        acc = []
        for ptr, active, item in access(context, builder, signature, arguments):
            acc.append(builder.select(active, item, ir.Constant(item.type, None)))
        while len(acc) > 1:
            acc = [builder.add(left, right) for left, right in zip(acc[::2], acc[1::2])]
        total = builder.sext(acc[0], ir.VectorType(ir.IntType(32), 32))
        while total.type.count > 1:
            half = total.type.count // 2
            index = ir.VectorType(ir.IntType(32), half)
            left = builder.shuffle_vector(total, total, ir.Constant(index, list(range(half))))
            right = builder.shuffle_vector(total, total, ir.Constant(index, list(range(half, 2 * half))))
            total = builder.add(left, right)
        return builder.extract_element(total, ir.Constant(ir.IntType(32), 0))

    return types.int32(src, key), gen


@intrinsic
def add(typingctx, src, key, change):
    def gen(context, builder, signature, arguments):
        vec = ir.VectorType(ir.IntType(16), 32)
        broadcast = builder.insert_element(ir.Constant(vec, None), arguments[2], ir.Constant(ir.IntType(32), 0))
        value = builder.shuffle_vector(broadcast, broadcast, ir.Constant(ir.VectorType(ir.IntType(32), 32), [0] * 32))
        for ptr, active, item in access(context, builder, signature, arguments):
            builder.store(builder.select(active, builder.add(item, value), item), ptr, align=2)
        return context.get_dummy_value()

    return types.void(src, key, change), gen


@intrinsic
def iterate(typingctx, src, keys, amounts, rates, indices, slots, full, mass, goal, alpha):
    def gen(context, builder, sig, args):
        fast, local, weights, factors, live = [
            context.make_array(sig.args[idx])(context, builder, args[idx]).data for idx in range(5)
        ]
        count, all_rows, initial, target, price = args[5:]
        int16 = ir.IntType(16)
        int32 = ir.IntType(32)
        int64 = ir.IntType(64)
        vec = ir.VectorType(int16, 32)
        dtype = ir.DoubleType()

        def small(num):
            return ir.Constant(int32, num)

        def ptr(base, offset):
            return builder.gep(base, [offset])

        def storage(value):
            ref = cgutils.alloca_once(builder, value.type)
            builder.store(value, ref)
            return ref

        def round_int(value):
            fn = builder.module.declare_intrinsic("llvm.rint", [dtype])
            return builder.fptosi(builder.call(fn, [value]), int32)

        def broadcast(value):
            elem = builder.trunc(value, int16)
            first = builder.insert_element(ir.Constant(vec, None), elem, small(0))
            return builder.shuffle_vector(first, first, ir.Constant(ir.VectorType(int32, 32), [0] * 32))

        def compact(acc):
            while len(acc) > 1:
                acc = [builder.add(left, right) for left, right in zip(acc[::2], acc[1::2])]
            pair = builder.bitcast(acc[0], ir.VectorType(int32, 16))
            shift = ir.Constant(pair.type, [16] * 16)
            total = builder.add(builder.ashr(builder.shl(pair, shift), shift), builder.ashr(pair, shift))
            while total.type.count > 1:
                half = total.type.count // 2
                index = ir.VectorType(int32, half)
                left = builder.shuffle_vector(total, total, ir.Constant(index, list(range(half))))
                right = builder.shuffle_vector(total, total, ir.Constant(index, list(range(half, 2 * half))))
                total = builder.add(left, right)
            return builder.extract_element(total, small(0))

        addr = [builder.bitcast(ptr(fast, small(32 * idx)), vec.as_pointer()) for idx in range(8)]
        cells = [storage(builder.load(ref, align=2)) for ref in addr]
        total = storage(builder.trunc(initial, int32))
        active = storage(small(0))
        with cgutils.for_range(builder, builder.lshr(count, ir.Constant(int64, 2))) as loop:
            base = builder.shl(builder.trunc(loop.index, int32), small(2))
            old_mass = builder.load(total)
            pressure = builder.sub(
                builder.trunc(target, int32), round_int(builder.fmul(builder.sitofp(old_mass, dtype), price))
            )
            state = [builder.load(cell) for cell in cells]
            edits = []
            for lane in range(4):
                slot = builder.add(base, small(lane))
                pos = builder.select(all_rows, slot, builder.load(ptr(live, slot)))
                dest = ptr(weights, pos)
                start = ptr(local, builder.shl(pos, small(3)))
                masks = [
                    builder.bitcast(builder.load(ptr(start, small(idx))), ir.VectorType(ir.IntType(1), 32))
                    for idx in range(8)
                ]
                terms = [builder.select(mask, value, ir.Constant(vec, None)) for value, mask in zip(state, masks)]
                residual = builder.sitofp(builder.sub(pressure, compact(terms)), dtype)
                delta = round_int(builder.fmul(residual, builder.load(ptr(factors, pos))))
                orig = builder.load(dest)
                new = builder.add(orig, delta)
                positive = builder.icmp_signed(">", new, small(0))
                new = builder.select(positive, new, small(0))
                edits.append((masks, dest, pos, new, positive, builder.sub(new, orig)))
            mass_end = old_mass
            for masks, dest, pos, new, positive, delta in edits:
                builder.store(new, dest)
                used = builder.load(active)
                builder.store(pos, ptr(live, used))
                builder.store(builder.add(used, builder.zext(positive, int32)), active)
                mass_end = builder.add(mass_end, delta)
                value = broadcast(delta)
                state = [builder.select(mask, builder.add(item, value), item) for mask, item in zip(masks, state)]
            for cell, value in zip(cells, state):
                builder.store(value, cell)
            builder.store(mass_end, total)
        for ref, cell in zip(addr, cells):
            builder.store(builder.load(cell), ref, align=2)
        result = (builder.sext(builder.load(total), int64), builder.sext(builder.load(active), int64))
        return context.make_tuple(builder, sig.return_type, result)

    return types.UniTuple(types.int64, 2)(src, keys, amounts, rates, indices, slots, full, mass, goal, alpha), gen


def buffers(book, size, levels):
    ptr, cols, starts, masks = book
    terms = len(ptr)
    assert size <= 256
    group = 4
    rows = np.zeros((terms, group), np.uint64)
    indices = np.repeat(np.arange(terms - 1), np.diff(ptr))
    np.bitwise_or.at(rows, (indices, cols >> 6), one << (cols.astype(np.uint64) & 63))
    stack = (
        np.zeros(levels, np.int32),
        np.empty((levels, terms), np.int32),
        np.empty((levels, terms)),
        np.zeros((levels, size + 1)),
        np.zeros((levels, size + 1)),
    )
    return (
        rows,
        np.empty(256, np.int16),
        np.empty_like(rows),
        np.empty_like(ptr),
        np.empty(terms, np.int32),
        np.empty_like(ptr),
        np.empty_like(ptr),
        np.empty(size, np.int64),
        np.empty_like(ptr),
        np.empty(terms),
        np.zeros(size + 1),
        np.zeros(size + 1),
        np.zeros(size + 1),
        np.empty_like(ptr),
        np.zeros(terms, np.int32),
        np.empty(masks.shape[1], np.uint64),
        stack,
    )


@register_jitable(cache=True, no_cfunc_wrapper=True)
def integer(book, work, current):
    ptr, cols = book[:2]
    ids, weights, terms, numer, tally = work[3:8]
    active = work[10]
    tally[:] = 0
    mass = 0
    used = 0
    for pos in range(current):
        amount = min(1 << 20, weights[pos])
        if amount > 0:
            rid = ids[pos]
            terms[used] = rid
            numer[used] = amount
            mass += amount
            used += 1
            for idx in range(ptr[rid], ptr[rid + 1]):
                tally[cols[idx]] += amount
    den = 1
    for col in range(len(tally)):
        if active[col]:
            den = max(den, tally[col])
    return used, den, mass


@njit(cache=True, fastmath=True, inline="never")
def sweep(fast, local, weights, factor, live, slots, full, total, goal, alpha, unit):
    keep = 0
    mass = int(np.rint(total * unit))
    target = int(np.rint(goal * alpha * unit))
    mass, keep = iterate(fast, local, weights, factor, live, np.int64(slots), full, mass, target, alpha)
    for slot in range(slots - slots % 4, slots):
        pos = slot if full else live[slot]
        cost = evaluate(fast, local[pos])
        old = weights[pos]
        val = max(0, old + int(np.rint(factor[pos] * (target - alpha * mass - cost))))
        delta = val - old
        if delta:
            add(fast, local[pos], np.int16(delta))
            mass += delta
            weights[pos] = val
        if val > 0:
            live[keep] = pos
            keep += 1
    return keep, mass / unit


@register_jitable(cache=True, fastmath=True, no_cfunc_wrapper=True)
def repair(book, work, chosen, free, bit, odd, count, budget, config, depth, label, stats):
    (
        rows,
        fast,
        filtered,
        ids,
        weights,
        terms,
        numer,
        tally,
        live,
        factor,
        active,
        slack,
        load,
        pool,
        seen,
        eligible,
        stack,
    ) = work
    local = filtered.view(np.uint32)
    lengths, saved, values, loads, prices = stack
    ptr, cols, starts, masks = book
    maxiter, limit, scale, push, over, bias, period, late, early, decay, stop = config
    if budget < 14:
        limit = late
    elif budget > 14:
        limit = early
    alpha = scale * 0.01
    omega = over * 0.01
    target = budget + push * 0.01
    rate = bias * 0.01
    unit = float(1 << decay) if decay else 4096.0
    size = len(tally)
    prior = depth - 1
    have = lengths[prior]
    dual = prices[depth]
    total = 0.0
    multiplier = 0.0
    parent = loads[prior]
    for col in range(size):
        active[col] = float((free[col >> 6] >> (col & 63)) & one)
        load[col] = parent[col] if have else 0.0
        dual[col] = 0.0
    current = count
    for pos in range(count):
        ids[pos] = odd[pos]
        weights[pos] = 0.0
        seen[odd[pos]] = pos + 1
    for pos in range(have):
        rid = saved[prior, pos]
        amount = values[prior, pos]
        if rows[rid, bit >> 6] & (one << (bit & 63)):
            for idx in range(ptr[rid], ptr[rid + 1]):
                load[cols[idx]] -= amount
        else:
            total += amount
            if rid < starts[0]:
                weights[seen[rid] - 1] = amount * unit
            else:
                ids[current] = rid
                weights[current] = amount * unit
                current += 1
                seen[rid] = 1
    for col in range(size):
        value = load[col] * active[col]
        dual[col] *= active[col]
        slack[col] = min(1.0, value)
        load[col] = value - slack[col] + dual[col]
    load[size] = 0.0
    added = 0
    nlive = 0
    computed = 0
    for step in range(maxiter):
        if step == 0:
            end = (starts[label + 1] - starts[0]) // 64
            split = (starts[label] - starts[0]) // 64
            for chunk in range(end):
                eligible[chunk] = np.uint64(0xFFFFFFFFFFFFFFFF) if chunk >= split else np.uint64(0)
            for part in range(len(chosen)):
                word = chosen[part]
                while word:
                    col = part * 64 + low(word)
                    for chunk in range(end):
                        eligible[chunk] ^= masks[col, chunk]
                    word &= word - one
            for chunk in range(end):
                block = (chunk + split) % end
                if label:
                    pair = min(split, end - split)
                    if chunk < 2 * pair:
                        block = chunk // 2 + (split if chunk % 2 == 0 else 0)
                    elif split >= end - split:
                        block = chunk - pair
                    else:
                        block = chunk
                choices = eligible[block]
                while choices:
                    rid = starts[0] + 64 * block + low(choices)
                    if not seen[rid]:
                        ids[current] = rid
                        weights[current] = 0.0
                        current += 1
                    choices &= choices - one
                    added += 1
                    if added >= limit:
                        break
                if added >= limit:
                    break
        if computed < current:
            for pos in range(computed, current):
                rid = ids[pos]
                norm = 0
                for word in range(4):
                    filtered[pos, word] = rows[rid, word] & free[word]
                    norm += pop(filtered[pos, word])
                factor[pos] = omega / (norm + alpha)
            computed = current
        full = step % period == 0
        slots = current if full else nlive
        stats[24, depth] += slots
        for col in range(size):
            fast[col] = np.int16(np.rint(load[col] * unit))
        nlive, total = sweep(fast, local, weights, factor, live, slots, full, total, target + multiplier, alpha, unit)
        multiplier += rate * (target - total)
        peak = 0.0
        extreme = 0.0
        for col in range(size):
            value = fast[col] / unit + slack[col] - dual[col]
            slack[col] = min(value + dual[col], 1.0)
            dual[col] += rate * (value - slack[col])
            peak = max(peak, value)
            load[col] = value - slack[col] + dual[col]
            extreme = max(extreme, abs(load[col]))
        if extreme * unit > 24000.0:
            nlive = 0
            break
        if step >= stop and total < budget - 0.15:
            break
        if total > peak * budget:
            used, den, mass = integer(book, work, current)
            if den <= 1 << 20 and mass > budget * den:
                for pos in range(current):
                    seen[ids[pos]] = 0
                return used, den, step + 1
    for pos in range(current):
        seen[ids[pos]] = 0
    lengths[depth] = nlive
    for slot in range(nlive):
        pos = live[slot]
        saved[depth, slot] = ids[pos]
        values[depth, slot] = weights[pos] / unit
    for col in range(size):
        loads[depth, col] = load[col] + slack[col] - dual[col]
    return 0, 0, step + 1
