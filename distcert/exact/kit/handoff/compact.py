"""Depth-first proof search of one level for deg3_w6, with term supports held as packed bit masks.

traverse() writes the records (SPLIT_CHECK, SPLIT_CHECK_ORD, SPLIT_QUBIT, CLOSE_STAB, CLOSE_TAIL, CLOSE_PACK,
CLOSE_LP and END) into a buffer. It returns when the buffer is nearly full, the tree is complete, or a node with
zero syndrome is reached, and resumes from the saved state. The search assumes weight-6 checks and three checks on
every qubit; its node-update helpers are shared with deg3_w6_extra.
"""

import numpy as np
from numba import njit
from .vec512 import folded, insert, occupied_words, trailing_zeros


@njit(inline="always")
def write(buf, end, code):
    if code < 128:
        buf[end] = code
        return end + 1
    buf[end] = code | 128
    if code < 16384:
        buf[end + 1] = code >> 7
        return end + 2
    buf[end + 1] = (code >> 7) | 128
    buf[end + 2] = code >> 14
    return end + 3


@njit(inline="always")
def restrict(hits, rows, free, avail, bit):
    bit = np.uint32(bit)
    free[bit >> 6] ^= 1 << (bit & 63)
    for slot in range(3):
        row = np.uint32(hits[bit, 1 + slot])
        avail[row] ^= rows[bit, slot]


@njit(inline="always")
def flip(hits, odd, pos, length, bit):
    bit = np.uint32(bit)
    for index in range(1, 4):
        row = np.uint32(hits[bit, index])
        where = pos[row]
        if where < 0:
            pos[row] = length
            odd[length] = row
            length += 1
        else:
            length -= 1
            last = np.uint32(odd[length])
            odd[where] = last
            pos[last] = where
            pos[row] = -1
    return length


@njit(inline="always")
def stabilize(gcol, grow, remaining, ban, bit, delta):
    bit = np.uint32(bit)
    close = -1
    for index in range(1, 4):
        row = np.uint32(gcol[bit, index])
        before = remaining[row]
        after = before - delta * (2 - int(bit == grow[row, 1]))
        remaining[row] = after
        if after <= 0:
            close = row
        if (before <= 2) != (after <= 2):
            for other in range(2, 7):
                ban[np.uint32(grow[row, other])] += delta
        if (before <= 1) != (after <= 1):
            ban[np.uint32(grow[row, 1])] += delta
    return close


@njit(inline="always")
def pop(mask):
    count = 0
    while mask:
        mask &= mask - 1
        count += 1
    return count


@njit(inline="always")
def first(mask):
    return trailing_zeros(np.uint64(mask))


@njit(inline="always")
def tail(hrows, avail, row, budget, target, hashes, filt):
    choices = np.int64(avail[row])
    while choices:
        point = hrows[row, first(choices) + 1]
        rest = target ^ hashes[point]
        if rest == 0 or (budget == 2 and filt[rest & np.uint64(len(filt) - 1)] != 0):
            return False
        choices &= choices - 1
    return True


@njit(inline="always")
def output_pack(buf, end, chosen, count, terms):
    buf[end] = 32
    buf[end + 1] = count
    end += 2
    for index in range(count):
        end = write(buf, end, terms[np.uint32(chosen[index])])
    return end


@njit(_nrt=False)
def pack(odd, length, hrows, avail, scratch, budget, serial, policy):
    selected, mark, score, aux, load, span = scratch
    count = 0
    rejects = 0
    for index in range(length):
        row = odd[index]
        todo = np.int64(avail[row])
        while todo:
            if mark[hrows[row, first(todo) + 1]] == serial:
                break
            todo &= todo - 1
        if todo:
            aux[0, rejects] = row
            aux[1, rejects] = hrows[row, first(todo) + 1]
            rejects += 1
            continue
        selected[count] = row
        count += 1
        if count > budget:
            return count
        todo = np.int64(avail[row])
        while todo:
            mark[hrows[row, first(todo) + 1]] = serial
            todo &= todo - 1
    return count


@njit(_nrt=False)
def one_collision(odd, length, pos, hrows, hcols, avail, free, scratch, budget, extras, policy, count, raw, ban):
    centers, numbers, masks, parts, pairs, usage = extras
    selected, mark, score, aux, load, span = scratch
    height = len(hrows)
    pivot = -1
    candidate = -1
    best = -999
    witness = -1
    pool = 0
    for index in range(aux[5, 4]):
        start = np.uint32(aux[6, index])
        for code in range(start, start + 1):
            term = height + code
            hits = occupied_words(load, masks, term, span)
            if not hits or hits & (hits - 1):
                continue
            location = first(hits)
            merged = load[location] & masks[term, location]
            if merged & (merged - 1):
                continue
            point = np.uint32(location * 64 + first(merged))
            parity = 1
            for idx in range(1, 6):
                parity ^= int(pos[np.uint32(parts[code, idx])] >= 0)
            if not parity:
                continue
            cost = int(ban[point] > 0) * policy[10]
            if policy[11]:
                for idx in range(1, 4):
                    cost += int(pos[np.uint32(hcols[point, idx])] >= 0) * policy[11]
            if cost > best:
                best = cost
                pivot = point
                witness = term
            owner = -1
            for slot in range(count):
                base = np.uint32(selected[slot])
                if (masks[base, point >> 6] >> (point & 63)) & 1:
                    owner = slot
                    break
            if owner < 0:
                continue
            done = False
            for prev in range(pool):
                if aux[2, prev] != owner or aux[3, prev] == point:
                    continue
                before = aux[4, prev]
                test = 0
                for word in range(len(span)):
                    test |= masks[before, word] & masks[term, word] & free[word]
                if test:
                    if candidate < 0:
                        candidate = term
                        aux[5, 0] = owner
                        aux[5, 1] = before
                        if count == budget and policy[9] & 2 and not policy[3] & 4:
                            aux[5, 2] = candidate
                            return count
                    continue
                selected[owner] = before
                selected[count] = term
                count += 1
                if count > budget:
                    return count
                for word in range(len(span)):
                    load[word] &= ~masks[base, word]
                include(load, masks, free, term, span)
                include(load, masks, free, before, span)
                candidate = -1
                witness = -1
                best = -999
                pivot = -1
                pool = 0
                done = True
                break
            if done:
                continue
            aux[2, pool] = owner
            aux[3, pool] = point
            aux[4, pool] = term
            pool += 1
            if base >= height:
                continue
            for idx in range(1, 4):
                other = np.uint32(hcols[point, idx])
                repair = pairs[base, other]
                if pos[other] >= 0 or repair <= 0:
                    continue
                load[point >> 6] ^= 1 << (point & 63)
                ok = separated(load, masks, other, span)
                load[point >> 6] ^= 1 << (point & 63)
                if not ok:
                    continue
                test = 0
                for word in range(len(span)):
                    test |= masks[repair, word] & masks[term, word] & free[word]
                if test:
                    if candidate < 0:
                        candidate = term
                        aux[5, 0] = owner
                        aux[5, 1] = repair
                        if count == budget and policy[9] & 2 and not policy[3] & 4:
                            aux[5, 2] = candidate
                            return count
                    continue
                if policy[9] & 1:
                    selected[owner] = repair
                    selected[count] = term
                    count += 1
                    if count > budget:
                        return count
                    include(load, masks, free, term, span)
                    include(load, masks, free, repair, span)
                    done = True
                    candidate = -1
                    witness = -1
                    best = -999
                    pivot = -1
                    pool = 0
                    break
            if done:
                break
    aux[5, 2] = candidate
    aux[5, 3] = pivot
    aux[5, 5] = witness
    return count


@njit(_nrt=False)
def vector_pack(odd, length, pos, hrows, hcols, avail, free, scratch, budget, extras, policy):
    centers, numbers, masks, parts, pairs, usage = extras
    selected, mark, score, aux, load, span = scratch
    height = len(hrows)
    count = 0
    rejects = 0
    for word in range(len(span)):
        load[word] = 0
    for index in range(length):
        row = np.uint32(odd[index])
        if separated(load, masks, row, span):
            selected[count] = row
            count += 1
            if count > budget:
                return count, count
            include(load, masks, free, row, span)
        else:
            aux[0, rejects] = row
            todo = avail[row]
            while todo:
                point = np.uint32(hrows[row, first(todo) + 1])
                if (load[point >> 6] >> (point & 63)) & 1:
                    aux[1, rejects] = point
                    break
                todo &= todo - 1
            rejects += 1
    raw = count
    for index in range(rejects):
        row = np.uint32(aux[0, index])
        point = np.uint32(aux[1, index])
        for slot in range(1, 4):
            other = np.uint32(hcols[point, slot])
            if pos[other] < 0:
                code = pairs[row, other]
                if code > 0 and separated(load, masks, code, span):
                    selected[count] = code
                    count += 1
                    if count > budget:
                        return count, raw
                    include(load, masks, free, code, span)
                    break
    singles = 0
    for step in range(raw):
        if raw - step + count < budget and not policy[15]:
            break
        index = step
        if policy[14] < 0:
            index = raw - 1 - step
        row = np.uint32(selected[index])
        todo = 63 ^ avail[row]
        while todo:
            gap = first(todo)
            start = np.uint32(centers[row, gap])
            for code in range(start, start + numbers[row, gap]):
                code = np.uint32(code)
                overlap = occupied_words(load, masks, height + code, span)
                if not overlap:
                    parity = 1
                    for idx in range(1, 6):
                        parity ^= int(pos[np.uint32(parts[code, idx])] >= 0)
                    if parity:
                        selected[count] = height + code
                        count += 1
                        if count > budget:
                            return count, raw
                        include(load, masks, free, height + code, span)
                        if not policy[13]:
                            todo = 0
                            break
                elif singles < aux.shape[1]:
                    aux[6, singles] = code
                    singles += int(overlap & (overlap - 1) == 0)
            todo &= todo - 1
    aux[5, 4] = singles
    return count, raw


@njit(inline="always")
def separated(load, masks, row, span):
    return folded(load, masks, row, span) == 0


@njit(inline="always")
def include(load, masks, free, row, span):
    insert(load, masks, row, span, free)


@njit(_nrt=False)
def vector_lift(buf, end, hrows, hcols, extras, avail, pos, scratch, count, raw, terms):
    masks, pairs = extras[2], extras[4]
    selected, mark, score, aux, load, span = scratch
    for slot in range(raw):
        row = np.uint32(selected[slot])
        if row >= len(avail):
            continue
        mask = avail[row]
        total = 0
        while mask:
            point = np.uint32(hrows[row, first(mask) + 1])
            load[point >> 6] ^= 1 << (point & 63)
            for idx in range(1, 4):
                other = np.uint32(hcols[point, idx])
                if pos[other] < 0 and pairs[row, other] > 0 and separated(load, masks, other, span):
                    selected[count + total] = pairs[row, other]
                    total += 1
                    load[point >> 6] ^= 1 << (point & 63)
                    mask &= mask - 1
                    break
            else:
                load[point >> 6] ^= 1 << (point & 63)
                break
        if not mask and total:
            buf[end] = 33
            buf[end + 1] = total
            end = write(buf, end + 2, total + count)
            for index in range(total + count):
                end = write(buf, end, terms[selected[index]])
                buf[end] = 1 if index >= count or index == slot else total
                end += 1
            return end
    return end


@njit(_nrt=False)
def branch(odd, length, hrows, avail, ban, scratch, policy, paths):
    best = 1 << 30
    winner = -1
    for index in range(length):
        row = np.uint32(odd[index])
        todo = np.int64(avail[row])
        cost = pop(todo) * policy[2]
        while todo:
            point = np.uint32(hrows[row, first(todo) + 1])
            cost += 100 * int(ban[point] == 0)
            todo &= todo - 1
        if (policy[0] or policy[1]) and len(paths):
            total = 0
            for near in range(length):
                total += paths[row, np.uint32(odd[near])]
            cost += total + paths[row, -2]
        if cost < best:
            best = cost
            winner = row
    return winner


@njit(_nrt=False)
def arrange(hrows, hcols, pos, split, mask):
    early = 0
    todo = mask
    while todo:
        point = hrows[split, first(todo) + 1]
        hits = int(pos[hcols[point, 1]] >= 0) + int(pos[hcols[point, 2]] >= 0) + int(pos[hcols[point, 3]] >= 0)
        if hits > 1:
            early |= todo & -todo
        todo &= todo - 1
    late = mask ^ early
    if late and early > (late & -late):
        return early + (late << 8)
    return mask


@njit(_nrt=False)
def shortcut(buf, end, point, leader, witness, budget, hcols, pos, extras, scratch, terms):
    selected, mark, score, aux, load, span = scratch
    masks = extras[2]
    offset = point >> 6
    flag = 1 << (point & 63)
    load[offset] ^= flag
    for slot in range(1, 4):
        other = hcols[point, slot]
        if pos[other] >= 0 or not separated(load, masks, other, span):
            continue
        for index in range(budget):
            base = selected[index]
            if masks[base, offset] & flag:
                buf[end] = 18
                end = write(buf, end + 1, leader)
                selected[index] = other
                end = output_pack(buf, end, selected, budget, terms)
                selected[index] = base
                selected[budget] = witness
                return output_pack(buf, end, selected, budget + 1, terms)
    return end


@njit(cache=True, _nrt=False)
def traverse(limit, graph, state, scratch, buf, policy, extras):
    hrows, hcols, bits, grow, gcol, roots, orbit, hashes, filt, paths, mapping = graph
    points, terms, generators = mapping
    avail, free, odd, pos, remaining, ban, stack, support, info, target = state
    depth, length, serial = info[0], info[1], info[2]
    syndrome = target[0]
    end = 0
    reason = 0
    while end + 2048 < len(buf):
        excluded = False
        if depth == 0:
            packid = stack[0, 0]
            if packid == len(roots) - 1:
                buf[end] = 2
                end += 1
                reason = 1
                break
            for offset in range(stack[0, 1], roots[packid] + 1):
                restrict(hcols, bits, free, avail, orbit[offset])
            point = orbit[roots[packid]]
            stack[0, 0] += 1
            stack[0, 1] = roots[packid] + 1
        else:
            todo = stack[depth, 1]
            split = stack[depth, 0]
            if split < 0:
                point = -split - 1
                if todo:
                    stack[depth, 1] = 0
                    restrict(hcols, bits, free, avail, point)
                else:
                    excluded = True
                    stack[depth, 4 + stack[depth, 3]] = point
                    stack[depth, 3] += 1
                    if stack[depth, 2] > 0:
                        serial += 1
                        end = output_pack(buf, end, stack[depth, 36:], stack[depth, 2], terms)
                        stack[depth, 0] = 0
                        stack[depth, 2] = 0
                        continue
            elif not todo:
                rewind = stack[depth, 2]
                while rewind:
                    point = hrows[split, first(rewind) + 1]
                    restrict(hcols, bits, free, avail, point)
                    rewind &= rewind - 1
                for index in range(stack[depth, 3]):
                    restrict(hcols, bits, free, avail, stack[depth, 4 + index])
                point = support[depth - 1]
                stabilize(gcol, grow, remaining, ban, point, -1)
                length = flip(hcols, odd, pos, length, point)
                syndrome ^= hashes[point]
                depth -= 1
                continue
            else:
                point = hrows[split, first(todo) + 1]
                todo &= todo - 1
                if todo >= 256 and not (todo & 63):
                    todo >>= 8
                stack[depth, 1] = todo
                restrict(hcols, bits, free, avail, point)
        serial += 1
        close = -1
        if not excluded:
            support[depth] = point
            depth += 1
            syndrome ^= hashes[point]
            length = flip(hcols, odd, pos, length, point)
            close = stabilize(gcol, grow, remaining, ban, point, 1)
            stack[depth, 3] = 0
        stack[depth, 0] = 0
        stack[depth, 1] = 0
        stack[depth, 2] = 0
        if not length:
            reason = 2
            break
        budget = limit - depth
        if not budget:
            continue
        if close >= 0:
            buf[end] = 36
            buf[end + 1] = 1
            end = write(buf, end + 2, generators[close])
            continue
        if budget <= 2 and tail(hrows, avail, odd[0], budget, syndrome, hashes, filt):
            buf[end] = 38
            end = write(buf, end + 1, terms[odd[0]])
            continue
        if length >= budget or (len(extras[0]) and 2 * length > budget):
            paired = len(extras[0]) > 0
            if paired:
                count, raw = vector_pack(odd, length, pos, hrows, hcols, avail, free, scratch, budget, extras, policy)
                if count <= budget and budget - count < policy[8]:
                    count = one_collision(
                        odd, length, pos, hrows, hcols, avail, free, scratch, budget, extras, policy, count, raw, ban
                    )
                    if count == budget and scratch[3][5, 2] >= 0 and policy[9] & 2:
                        buf[end] = 33
                        buf[end + 1] = 2
                        end = write(buf, end + 2, count + 2)
                        for idx in range(count):
                            end = write(buf, end, terms[scratch[0][idx]])
                            buf[end] = 1 if idx == scratch[3][5, 0] else 2
                            end += 1
                        for idx in (1, 2):
                            end = write(buf, end, terms[scratch[3][5, idx]])
                            buf[end] = 1
                            end += 1
                        continue
                else:
                    scratch[3][5, 3] = -1
            else:
                count = pack(odd, length, hrows, avail, scratch, budget, serial, policy)
                raw = count
            if policy[4] and count <= budget:
                for index in range(raw):
                    row = scratch[0][index]
                    gap = first(~avail[row])
                    extras[5][row, gap] += 1
            if count > budget:
                end = output_pack(buf, end, scratch[0], count, terms)
                continue
            if count == budget and paired and (policy[3] & 4):
                stop = vector_lift(buf, end, hrows, hcols, extras, avail, pos, scratch, count, raw, terms)
                if stop != end:
                    end = stop
                    continue
            if (
                policy[6]
                and stack[depth, 3] < 32
                and (length > raw or (paired and policy[9] & 4 and scratch[3][5, 3] >= 0))
                and budget - count < policy[6]
            ):
                best = -1
                leader = -1
                if paired and policy[9] & 4 and scratch[3][5, 3] >= 0:
                    leader = scratch[3][5, 3]
                    best = policy[12] + 4 * int(ban[leader] > 0)
                for index in range(length - raw):
                    bit = scratch[3][1, index]
                    weight = 4 * int(ban[bit] > 0)
                    for slot in range(1, hcols[bit, 0] + 1):
                        weight += int(pos[hcols[bit, slot]] >= 0)
                    if weight > best:
                        best = weight
                        leader = bit
                if best >= policy[7]:
                    if (
                        count == budget
                        and paired
                        and scratch[3][5, 3] == leader
                        and scratch[3][5, 5] >= 0
                        and stack.shape[1] >= 37 + count
                    ):
                        if length > 3 and budget > 1 and not ban[leader]:
                            stop = shortcut(
                                buf,
                                end,
                                leader,
                                points[leader],
                                scratch[3][5, 5],
                                budget,
                                hcols,
                                pos,
                                extras,
                                scratch,
                                terms,
                            )
                            if stop != end:
                                end = stop
                                serial += 2
                                continue
                        for index in range(count):
                            stack[depth, 36 + index] = scratch[0][index]
                        stack[depth, 36 + count] = scratch[3][5, 5]
                        stack[depth, 2] = count + 1
                    stack[depth, 0] = -leader - 1
                    stack[depth, 1] = 1
                    buf[end] = 18
                    end = write(buf, end + 1, points[leader])
                    continue
        split = branch(odd, length, hrows, avail, ban, scratch, policy, paths)
        stack[depth, 0] = split
        stack[depth, 1] = avail[split]
        stack[depth, 2] = avail[split]
        word = avail[split]
        if budget >= 9:
            word = arrange(hrows, hcols, pos, split, word)
        if word < 256:
            buf[end] = 16
            end = write(buf, end + 1, terms[split])
        else:
            stack[depth, 1] = word
            buf[end] = 17
            end = write(buf, end + 1, terms[split])
            buf[end] = pop(word)
            end += 1
            while word:
                end = write(buf, end, points[hrows[split, (first(word) & 7) + 1]])
                word &= word - 1
    info[0], info[1], info[2] = depth, length, serial
    target[0] = syndrome
    return end, reason
