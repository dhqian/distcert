"""Greedy fractional packings for the paired-blocks proof, written as CLOSE_LP records.

`assemble` and `single_assemble` pack the odd terms of the blocks, replacing a term that collides on a qubit by an
extra check that joins it with a term of the neighbouring block, and `augment` tries to close a small remaining gap.
They return the new buffer position, or minus the remaining gap (a value <= 0) when the packing does not close the
node. The `compress` intrinsic uses the x86 BMI2 instruction pext.
"""

import numpy as np
from numba.extending import register_jitable
from numba import njit, types
from numba.extending import intrinsic
from llvmlite import ir
from .basis import pop, low, put


@intrinsic
def allowed(typingctx, routes, start, blocked):
    def codegen(context, builder, signature, args):
        array = context.make_array(signature.args[0])(context, builder, args[0])
        word = ir.IntType(64)
        vector = ir.VectorType(word, 4)
        ptr = builder.gep(array.data, [args[1]])
        rows = builder.load(builder.bitcast(ptr, vector.as_pointer()), align=8)
        zero = ir.Constant(vector, None)
        first = builder.insert_element(zero, args[2], ir.Constant(ir.IntType(32), 0))
        broadcast = builder.shuffle_vector(first, first, ir.Constant(ir.VectorType(ir.IntType(32), 4), None))
        match = builder.icmp_unsigned("==", builder.and_(rows, broadcast), zero)
        return builder.zext(builder.bitcast(match, ir.IntType(4)), word)

    return types.int64(routes, types.int64, types.int64), codegen


@intrinsic
def compress(typingctx, bits, mask):
    def codegen(context, builder, signature, args):
        word = ir.IntType(64)
        operation = builder.module.declare_intrinsic("llvm.x86.bmi.pext.64", (), ir.FunctionType(word, [word, word]))
        return builder.call(operation, args)

    return types.int64(types.int64, types.int64), codegen


@njit(cache=True, inline="always")
def load(vertex, mask, links, used, middle, full, denom):
    if denom == 3:
        used[np.uint32(vertex)] += mask
    else:
        full[vertex] |= used[vertex] & mask
        used[vertex] |= mask
        if pop(mask) & 1:
            entry = middle[(vertex << 6) + low(mask)]
            mask &= mask - 1
            dest = entry >> 6
            bit = 1 << (entry & 63)
            full[dest] |= used[dest] & bit
            used[dest] |= bit
        while mask:
            first = middle[(vertex << 6) + low(mask)]
            mask &= mask - 1
            second = middle[(vertex << 6) + low(mask)]
            mask &= mask - 1
            left = first >> 6
            right = second >> 6
            lbit = 1 << (first & 63)
            rbit = 1 << (second & 63)
            full[left] |= used[left] & lbit
            full[right] |= used[right] & rbit
            used[left] |= lbit
            used[right] |= rbit
        return
    while mask:
        edge = (vertex << 6) + low(mask)
        mask &= mask - 1
        entry = middle[np.uint32(edge)]
        dest = entry >> 6
        bit = 1 << (entry & 63)
        if denom == 3:
            used[dest] += bit
        else:
            full[dest] |= used[dest] & bit
            used[dest] |= bit


@njit(cache=True, inline="always")
def filled(used, full, vertex, denom):
    if denom == 3:
        occupancy = used[vertex]
        return occupancy & (occupancy >> 1) & 0x5555555555555555
    return full[vertex]


@njit(cache=True, inline="always")
def loaded(used, vertex, denom):
    if denom == 3:
        return used[vertex] | (used[vertex] >> 1)
    return used[vertex]


@njit(cache=True, inline="always")
def pick(picked, freq, vertex, slot, amount):
    row = (vertex << 6) + slot
    bit = 1 << slot
    if picked[vertex] & bit:
        freq[row] += amount
    else:
        picked[vertex] |= bit
        freq[row] = amount


@njit(cache=True, inline="always")
def put_pair(buf, pos, code, weight):
    if (code >> 14) | (weight >> 7):
        pos = put(buf, pos, code)
        return put(buf, pos, weight)
    high = code >> 7
    buf[pos] = (code & 127) | (int(high != 0) << 7)
    buf[pos + 1] = high if high else weight
    buf[pos + 2] = weight
    return pos + 2 + int(high != 0)


@register_jitable(cache=True, _nrt=False, no_cfunc_wrapper=True)
def write_pack(buf, pos, active, terms, book, denom, count, scale, scaled):
    picked, freq, extras, accum, codes = book
    total = 0
    buf[pos] = 33
    pos = put(buf, pos + 1, scale * denom)
    mark = pos
    pos += 1
    while active:
        vertex = low(active)
        active &= active - 1
        scan = picked[vertex]
        factor = 1 if scaled == vertex else scale
        while scan:
            row = (vertex << 6) + low(scan)
            scan &= scan - 1
            code = terms[row, 1]
            pos = put_pair(buf, pos, code, freq[row] * factor)
            total += 1
    num = 0
    for idx in range(count):
        code = np.uint32(extras[idx])
        if not accum[code]:
            codes[num] = code
            num += 1
        accum[code] += scale if idx < count - (scale - 1) else 1
    total += num
    if total >= 128:
        for index in range(pos, mark + 1, -1):
            buf[index] = buf[index - 1]
        pos += 1
    put(buf, mark, total)
    for idx in range(num):
        code = np.uint32(codes[idx])
        pos = put_pair(buf, pos, code, accum[code])
        accum[code] = 0
    return pos


@register_jitable(cache=True, _nrt=False, no_cfunc_wrapper=True)
def augment(buf, pos, topo, active, free, odd, loads, book, work, denom, count, gap, params):
    ends, links, bases, single, lookup, small, terms, hits, choices, index, pairs, offset = topo
    used, middle, full = loads
    picked, freq, extras, accum, codes = book
    planned, delta, donated, spare, schedule, memo, view = work
    rounds = 2 if denom == 3 else 4
    earlier = 0
    for phase in range(rounds):
        if phase == rounds // 2 and gap:
            break
        scan = earlier if phase == rounds // 2 else active
        while scan:
            vertex = low(scan)
            scan &= scan - 1
            if gap:
                earlier |= 1 << vertex
            short = denom == 3 or phase % 2 == 0
            cand = odd[vertex] & (small[vertex] if short else ~small[vertex])
            known = 0
            while cand:
                slot = low(cand)
                cand &= cand - 1
                src = (vertex << 6) + slot
                support = terms[src, 0] & free[vertex]
                blocked = support & filled(used, full, vertex, denom)
                left = blocked
                taken = 0
                num = 0
                donors = picked[vertex] & small[vertex]
                if short:
                    donors |= 1 << slot
                while left:
                    edge = (vertex << 6) + low(left)
                    other = int(middle[edge] >> 6)
                    sources = hits[edge] & donors & ~taken
                    chosen = -1
                    if denom == 3:
                        loc = edge & 63
                        otherfull = filled(used, full, other, denom)
                        if not (known & (1 << loc)) or view[loc] != otherfull:
                            otherbit = links[edge, 3]
                            okay = hits[other * 64 + low(otherbit)] & ~odd[other]
                            rest = otherfull ^ otherbit
                            while rest and okay:
                                okay &= ~hits[other * 64 + low(rest)]
                                rest &= rest - 1
                            memo[loc] = okay
                            view[loc] = otherfull
                            known |= 1 << loc
                        if not memo[loc]:
                            cand &= ~hits[edge]
                            break
                    while sources:
                        donor = low(sources)
                        sources &= sources - 1
                        if denom == 3:
                            options = choices[edge, donor] & memo[edge & 63]
                            if options:
                                dest = low(options)
                                chosen = donor
                                break
                            continue
                        key = np.uint64(choices[edge, donor])
                        options = compress(~odd[other], key & 65535) & (allowed(pairs, key >> 16, full[other]) | -16)
                        while options:
                            pair = np.uint32((key >> 16) + low(options))
                            options &= options - 1
                            extension = pairs[0, pair] & free[other]
                            if pair >= (key >> 16) + 4 and extension & full[other]:
                                continue
                            if denom != 3 and gap:
                                conflict = False
                                for prev in range(num):
                                    if planned[prev] == other and delta[prev] & extension:
                                        conflict = True
                                        break
                                if conflict:
                                    continue
                                if support & ~blocked & pairs[2, pair]:
                                    continue
                            chosen = donor
                            break
                        if chosen >= 0:
                            break
                    if chosen < 0:
                        if not short and not taken:
                            cand &= ~hits[edge]
                        elif not num and (picked[vertex] & (1 << slot)):
                            cand &= ~(hits[edge] & picked[vertex])
                        break
                    if denom == 3:
                        planned[num] = (other << 6) + dest
                        delta[num] = links[edge, 3]
                    else:
                        planned[num] = other
                        delta[num] = extension
                        extras[count + num] = pairs[3, pair] + offset
                    donated[num] = chosen
                    if gap or not (picked[vertex] & (1 << chosen)):
                        taken |= 1 << chosen
                    num += 1
                    if denom != 3:
                        left &= ~pairs[1, pair]
                    else:
                        left &= left - 1
                if left:
                    continue
                if not gap:
                    scale = num + 1
                    group = picked[vertex]
                    while group:
                        freq[(vertex << 6) + low(group)] *= scale
                        group &= group - 1
                pick(picked, freq, vertex, slot, 1)
                for prev in range(num):
                    donor = np.uint32(donated[prev])
                    if denom == 3:
                        otherrow = planned[prev]
                        other = otherrow >> 6
                        paircode = index[vertex * 16 + donor, other * 16 + (otherrow & 63)]
                        extras[count + prev] = abs(paircode) + offset
                        delta[prev] = terms[otherrow, 0] & free[other] & ~delta[prev]
                        planned[prev] = other
                    row = (vertex << 6) + donor
                    freq[row] -= 1
                    if not freq[row]:
                        picked[vertex] ^= 1 << donor
                count += num
                if not gap:
                    return write_pack(buf, pos, active, terms, book, denom, count, scale, vertex)
                load(vertex, support & ~blocked, links, used, middle, full, denom)
                for prev in range(num):
                    load(np.uint32(planned[prev]), delta[prev], links, used, middle, full, denom)
                gap -= 1
    return -gap


@register_jitable(cache=True, _nrt=False, no_cfunc_wrapper=True)
def assemble(buf, pos, topo, active, priority, free, odd, loads, book, work, denom, budget, params, adjacent):
    ends, links, bases, single, lookup, small, terms, hits, choices, index, pairs, offset = topo
    used, middle, full = loads
    picked, freq, extras, accum, codes = book
    planned, delta, donated, spare, schedule, memo, view = work
    for vertex in range(len(bases)):
        used[vertex] = 0
        full[vertex] = 0
        picked[vertex] = 0
    remain = active
    length = 0
    while remain:
        vertex = low(remain & priority) if remain & priority else low(remain)
        remain ^= 1 << vertex
        schedule[length] = vertex
        length += 1
        spare[vertex] = odd[vertex] & small[vertex]
    count = 0
    gap = budget * denom
    for sweep in range(denom):
        bound = params[14] if sweep == 0 else params[16] if sweep == 1 else 99
        for step in range(length):
            vertex = np.uint32(schedule[length - step - 1 if params[15] and sweep % 2 else step])
            cand = spare[vertex]
            keep = 0
            while cand:
                slot = low(cand)
                cand &= cand - 1
                src = (vertex << 6) + slot
                mask = terms[src, 0] & free[vertex]
                if (denom == 3 or sweep == 0) and pop(mask & adjacent[vertex]) >= bound:
                    keep |= 1 << slot
                    continue
                collision = mask & filled(used, full, vertex, denom)
                if collision:
                    edge = (vertex << 6) + low(collision)
                    other = int(middle[edge] >> 6)
                    key = np.uint64(choices[edge, slot])
                    options = key & ~odd[other] & 65535
                    if collision & (collision - 1):
                        if denom == 3:
                            continue
                        if collision & ~links[edge, 5]:
                            continue
                        left = collision & (collision - 1)
                        while left and options:
                            extraedge = (vertex << 6) + low(left)
                            if middle[extraedge] >> 6 != other:
                                options = 0
                                break
                            options &= choices[extraedge, slot]
                            left &= left - 1
                    best = 512
                    if denom != 3:
                        options = compress(options, key & 65535) & (allowed(pairs, key >> 16, full[other]) | -16)
                    while options:
                        if denom == 3:
                            dest = low(options)
                            extension = terms[other * 64 + dest, 0] & free[other] & ~links[edge, 3]
                        else:
                            pair = np.uint32((key >> 16) + low(options))
                            extension = pairs[0, pair] & free[other]
                        options &= options - 1
                        if (denom == 3 or pair >= (key >> 16) + 4) and extension & filled(used, full, other, denom):
                            continue
                        price = (
                            pop(extension)
                            + 3 * pop(extension & loaded(used, other, denom))
                            + params[17] * pop(extension & adjacent[other])
                        )
                        if price < best:
                            best = price
                            add = extension
                            route = dest if denom == 3 else pair
                    if best == 512:
                        continue
                    keep |= 1 << slot
                    if denom == 3:
                        mask &= ~collision
                        route = index[vertex * 16 + slot, other * 16 + route]
                    else:
                        mask &= ~pairs[1, route]
                        route = pairs[3, route]
                    if (
                        sweep == 0
                        and pop(mask & loaded(used, vertex, denom)) + pop(add & loaded(used, other, denom)) >= params[1]
                    ):
                        continue
                    load(other, add, links, used, middle, full, denom)
                    extras[count] = abs(route) + offset
                    count += 1
                else:
                    keep |= 1 << slot
                    if sweep == 0 and pop(mask & loaded(used, vertex, denom)) >= params[2]:
                        continue
                    pick(picked, freq, vertex, slot, 1)
                gap -= 1
                if gap < 0:
                    return write_pack(buf, pos, active, terms, book, denom, count, 1, -1)
                load(vertex, mask, links, used, middle, full, denom)
            spare[vertex] = keep
    if gap <= params[0]:
        return augment(buf, pos, topo, active, free, odd, loads, book, work, denom, count, gap, params)
    return -gap


@register_jitable(cache=True, _nrt=False, no_cfunc_wrapper=True)
def single_assemble(buf, pos, topo, active, priority, free, odd, loads, book, work, denom, budget, params, adjacent):
    ends, links, bases, single, lookup, small, terms, hits, choices, index, pairs, offset = topo
    used, middle, full = loads
    picked, freq, extras, accum, codes = book
    planned, delta, donated, spare, schedule, memo, view = work
    for vertex in range(len(bases)):
        used[vertex] = 0
        picked[vertex] = 0
    remain = active
    length = 0
    while remain:
        vertex = low(remain & priority) if remain & priority else low(remain)
        remain ^= 1 << vertex
        schedule[length] = vertex
        length += 1
        busy = free[vertex] & adjacent[vertex]
        once = 0
        twice = 0
        while busy:
            rows = hits[(vertex << 6) + low(busy)]
            busy &= busy - 1
            twice |= rows & once
            once |= rows
        spare[vertex] = odd[vertex] & small[vertex]
        full[vertex] = once | (twice << 16)
    count = 0
    gap = budget * denom
    for sweep in range(denom):
        for step in range(length):
            vertex = np.uint32(schedule[length - step - 1 if params[15] and sweep % 2 else step])
            keep = spare[vertex] & (full[vertex] >> (sweep << 4))
            cand = spare[vertex] ^ keep
            base = vertex << 6
            local = free[vertex]
            while cand:
                slot = low(cand)
                cand &= cand - 1
                src = base + slot
                mask = terms[src, 0] & local
                collision = mask & filled(used, full, vertex, 3)
                if collision:
                    if collision & (collision - 1):
                        continue
                    edge = base + low(collision)
                    loc = middle[edge]
                    other = np.uint32(loc >> 6)
                    options = choices[edge, slot] & ~odd[other]
                    if not options:
                        continue
                    available = free[other] & ~(1 << (loc & 63))
                    occupied = loaded(used, other, 3)
                    saturated = filled(used, full, other, 3)
                    active_mask = adjacent[other]
                    best = 512
                    while options:
                        dest = low(options)
                        extension = terms[other * 64 + dest, 0] & available
                        options &= options - 1
                        if extension & saturated:
                            continue
                        price = pop(extension) + 3 * pop(extension & occupied) + 20 * pop(extension & active_mask)
                        if price < best:
                            best = price
                            add = extension
                            route = dest
                    if best == 512:
                        continue
                    keep |= 1 << slot
                    mask ^= collision
                    route = index[vertex * 16 + slot, other * 16 + route]
                    load(other, add, links, used, middle, full, 3)
                    extras[count] = abs(route) + offset
                    count += 1
                else:
                    keep |= 1 << slot
                    pick(picked, freq, vertex, slot, 1)
                gap -= 1
                if gap < 0:
                    return write_pack(buf, pos, active, terms, book, denom, count, 1, -1)
                load(vertex, mask, links, used, middle, full, 3)
            spare[vertex] = keep
    if gap <= params[0]:
        return augment(buf, pos, topo, active, free, odd, loads, book, work, denom, count, gap, params)
    return -gap
