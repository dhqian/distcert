"""Variant of compact.traverse that deg3_w6.level uses for levels W ≥ 20 when the header declares extra checks. Term
indices come pre-encoded as varints (deg3_w6.specialize), the union of the free qubits in use is kept in vector
registers (common.registers), and CLOSE_LP records may give pair terms different weights. When policy[16] is 2 it
also counts which shells would fit into the packings, and rank_coverage() turns these counts into the shell choice of
expansion.paired_shells."""

import numpy as np
from numba import njit
from ..common.bitops import trailing_zeros
from .vec_lanes import insert
from .occupied import occupied_words
from ..common.registers import fetch, commit, hit, join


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
def put(buf, end, code):
    buf[end] = code
    buf[end + 1] = code >> 8
    buf[end + 2] = code >> 16
    return end + (code >> 24)


@njit(inline="always")
def output_pack(buf, end, chosen, count, terms):
    buf[end] = 32
    buf[end + 1] = count
    end += 2
    for index in range(count):
        end = put(buf, end, terms[np.uint32(chosen[index])])
    return end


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
    used = fetch(load, 0, span)
    for index in range(aux[5, 4]):
        start = np.uint32(aux[6, index])
        for code in range(start, start + 1):
            term = height + code
            hits = hit(used, fetch(masks, term, span))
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
            cost = int(ban[point] > 0) * 8
            if len(span) < 16:
                for idx in range(1, 4):
                    cost -= int(pos[np.uint32(hcols[point, idx])] >= 0)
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
                        if count == budget and (policy[17] or policy[18] == 2):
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
                used = fetch(load, 0, span)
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
                ok = not hit(used, fetch(usage[0], point * 4 + idx, span))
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
                        if count == budget and (policy[17] or policy[18] == 2):
                            aux[5, 2] = candidate
                            return count
                    continue
                if repair:
                    selected[owner] = repair
                    selected[count] = term
                    count += 1
                    if count > budget:
                        return count
                    include(load, masks, free, term, span)
                    include(load, masks, free, repair, span)
                    used = fetch(load, 0, span)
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
def sample(used, partial, span, policy, height, width, offset):
    counters = 19 + 6 * height + offset * 33
    policy[counters] += 1
    if policy[counters] & 3 != 1:
        return
    valid = 0
    for scan in range(32):
        test = hit(used, fetch(partial, 4 * width + 12 * height + offset * 32 + scan, span))
        valid |= int(test == 0) << scan
    if valid:
        mark = 19 + 204 * height
        if mark + policy[mark] + 1 < len(policy):
            policy[mark] += 1
            policy[mark + policy[mark]] = (offset << 32) | valid
        weight = 32 // pop(valid)
        while valid:
            policy[counters + 1 + first(valid)] += weight
            valid &= valid - 1


@njit(cache=True)
def rank_coverage(counts, masks, starts):
    pairs = np.empty((len(starts) - 1, 16), np.int32)
    gains = np.empty(16, np.int64)
    for gap in range(len(starts) - 1):
        gains.fill(0)
        for item in range(starts[gap], starts[gap + 1]):
            mask = masks[item]
            counts[item] *= 32 // pop(mask)
            while mask:
                gains[first(mask) // 2] += counts[item]
                mask &= mask - 1
        for place in range(16):
            choice = np.argmax(gains)
            pairs[gap, place] = 2 * choice
            gains[choice] = -1
            for item in range(starts[gap], starts[gap + 1]):
                mask = masks[item]
                if not (mask >> (2 * choice)) & 3:
                    continue
                masks[item] = 0
                while mask:
                    gains[first(mask) // 2] -= counts[item]
                    mask &= mask - 1
    return pairs


@njit(_nrt=False)
def vector_pack(odd, length, pos, hrows, hcols, avail, free, scratch, budget, extras, policy):
    centers, numbers, masks, parts, pairs, usage = extras
    selected, mark, score, aux, load, span = scratch
    height = len(hrows)
    count = 0
    rejects = 0
    for word in range(len(span)):
        load[word] = 0
    live = fetch(free, 0, span)
    used = fetch(load, 0, span)
    for index in range(length):
        row = np.uint32(odd[index])
        more = fetch(masks, row, span)
        if not hit(used, more):
            selected[count] = row
            count += 1
            if count > budget:
                return count, count
            used = join(used, more, live)
        else:
            aux[0, rejects] = row
            commit(used, load)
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
                if code > 0 and not hit(used, fetch(masks, code, span)):
                    selected[count] = code
                    count += 1
                    if count > budget:
                        return count, raw
                    used = join(used, fetch(masks, code, span), live)
                    break
    singles = 0
    for step in range(raw):
        index = step
        if len(span) < 16:
            index = raw - 1 - step
        row = np.uint32(selected[index])
        todo = 63 ^ avail[row]
        while todo:
            gap = first(todo)
            start = np.uint32(centers[row, gap])
            amount = numbers[row, gap]
            if len(span) < 16 and policy[16] == 2:
                sample(used, usage[0], span, policy, height, len(hcols), 6 * row + gap)
            for code in range(start, start + amount):
                code = np.uint32(code)
                more = fetch(masks, height + code, span)
                overlap = hit(used, more)
                if not overlap:
                    parity = 1
                    for idx in range(1, 6):
                        parity ^= int(pos[np.uint32(parts[code, idx])] >= 0)
                    if parity:
                        if policy[16] == 2:
                            policy[19 + 6 * row + gap] += 1
                        selected[count] = height + code
                        count += 1
                        if count > budget:
                            return count, raw
                        used = join(used, more, live)
                        if len(span) > 16:
                            todo = 0
                            break
                else:
                    aux[6, singles] = code
                    singles += int(overlap & (overlap - 1) == 0)
            todo &= todo - 1
    aux[5, 4] = singles
    commit(used, load)
    return count, raw


@njit(inline="always")
def separated(load, masks, row, span):
    return occupied_words(load, masks, row, span) == 0


@njit(inline="always")
def include(load, masks, free, row, span):
    insert(load, masks, row, span, free)


@njit(_nrt=False)
def release(buf, end, terms, near, aux, selected, mark, score, hrows, masks, chosen, extra, count, total):
    for slot in range(count):
        score[slot] = 0
    for idx in range(total):
        point = np.uint32(aux[7, idx] & 65535)
        mark[point] = (masks[chosen, point >> 6] >> (point & 63)) & 1
    divisor = 1
    added = 0
    for idx in range(total - 1, -1, -1):
        info = np.uint32(aux[7, idx])
        weight = mark[info & 65535]
        if not weight:
            continue
        divisor += weight
        if divisor >= 128:
            return end
        key = (info >> 17) & 4095
        side = (info >> 16) & 1
        score[aux[7, idx] >> 29] += weight
        selected[count + added] = near[key, side + 2]
        aux[3, added] = weight
        added += 1
        row = np.uint32(near[key, side])
        for slot in range(1, 7):
            mark[np.uint32(hrows[row, slot])] += weight
    buf[end] = 33
    buf[end + 1] = divisor
    stop = write(buf, end + 2, count + added + extra)
    for slot in range(count):
        stop = put(buf, stop, terms[selected[slot]])
        buf[stop] = divisor - score[slot] + int(selected[slot] == chosen)
        stop += 1
    for slot in range(added):
        stop = put(buf, stop, terms[selected[count + slot]])
        buf[stop] = aux[3, slot]
        stop += 1
    if extra:
        stop = put(buf, stop, terms[chosen])
        buf[stop] = 1
        stop += 1
    return stop


@njit(_nrt=False)
def cascade(buf, end, hrows, hcols, extras, avail, pos, scratch, count, raw, terms, policy, odd, length):
    masks = extras[2]
    partial, near = extras[5]
    selected, mark, score, aux, load, span = scratch
    for word in range(len(span)):
        aux[5, 10 + word] = load[word]
    used = fetch(load, 0, span)
    total = 0
    for attempt in range(2):
        previous = total
        for slot in range(raw):
            row = np.uint32(selected[slot])
            if row >= len(avail):
                continue
            todo = avail[row]
            possible = True
            while todo:
                idx = first(todo)
                todo &= todo - 1
                point = np.uint32(hrows[row, idx + 1])
                if attempt and not (load[point >> 6] >> (point & 63)) & 1:
                    continue
                key = np.uint32(row * 6 + idx)
                offset = 4 * len(hcols) + 2 * key
                left = (pos[np.uint32(near[key, 0])] < 0) & (hit(used, fetch(partial, offset, span)) == 0)
                right = (pos[np.uint32(near[key, 1])] < 0) & (hit(used, fetch(partial, offset + 1, span)) == 0)
                clear = (left | right) & (total < 104)
                possible &= clear
                if attempt and not clear:
                    break
                load[point >> 6] ^= int(clear) << (point & 63)
                aux[7, total] = point + (int(not left) << 16) + (key << 17) + (slot << 29)
                total += int(clear)
            if possible and avail[row]:
                stop = release(buf, end, terms, near, aux, selected, mark, score, hrows, masks, row, 0, count, total)
                if stop != end:
                    return stop
            used = fetch(load, 0, span)
        if total == previous:
            break
        used = fetch(load, 0, span)
    if length > raw:
        for reject in range(length - raw):
            row = aux[6, reject]
            if not hit(used, fetch(masks, row, span)):
                stop = release(buf, end, terms, near, aux, selected, mark, score, hrows, masks, row, 1, count, total)
                if stop != end:
                    return stop
    for word in range(len(span)):
        load[word] = aux[5, 10 + word]
    return end


@njit(_nrt=False)
def vector_lift(buf, end, hrows, hcols, extras, avail, pos, scratch, count, raw, terms):
    partial, near = extras[5]
    selected, mark, score, aux, load, span = scratch
    used = fetch(load, 0, span)
    for slot in range(raw):
        row = np.uint32(selected[slot])
        if row >= len(avail):
            continue
        mask = avail[row]
        total = 0
        while mask:
            key = np.uint32(row * 6 + first(mask))
            offset = 4 * len(hcols) + 2 * key
            left = (pos[np.uint32(near[key, 0])] < 0) & (hit(used, fetch(partial, offset, span)) == 0)
            right = (pos[np.uint32(near[key, 1])] < 0) & (hit(used, fetch(partial, offset + 1, span)) == 0)
            if not (left | right):
                break
            selected[count + total] = near[key, 3 - int(left)]
            total += 1
            mask &= mask - 1
        if not mask and total:
            buf[end] = 33
            buf[end + 1] = total
            end = write(buf, end + 2, total + count)
            for index in range(total + count):
                end = put(buf, end, terms[np.uint32(selected[index])])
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
        if len(paths):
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
            end = put(buf, end + 1, terms[odd[0]])
            continue
        if length + 4 >= budget:
            paired = True
            if paired:
                count, raw = vector_pack(odd, length, pos, hrows, hcols, avail, free, scratch, budget, extras, policy)
                if count <= budget and (
                    budget - count < 2 or (budget - count == 2 and policy[18] == 2 and scratch[3][5, 4] >= 12)
                ):
                    count = one_collision(
                        odd, length, pos, hrows, hcols, avail, free, scratch, budget, extras, policy, count, raw, ban
                    )
                    if count == budget and scratch[3][5, 2] >= 0:
                        buf[end] = 33
                        buf[end + 1] = 2
                        end = write(buf, end + 2, count + 2)
                        for idx in range(count):
                            end = put(buf, end, terms[scratch[0][idx]])
                            buf[end] = 1 if idx == scratch[3][5, 0] else 2
                            end += 1
                        for idx in (1, 2):
                            end = put(buf, end, terms[scratch[3][5, idx]])
                            buf[end] = 1
                            end += 1
                        continue
                else:
                    scratch[3][5, 3] = -1
            if count > budget:
                end = output_pack(buf, end, scratch[0], count, terms)
                continue
            if count == budget and not policy[17]:
                if policy[18]:
                    for reject in range(length - raw):
                        scratch[3][6, reject] = scratch[3][0, reject]
                    stop = cascade(
                        buf, end, hrows, hcols, extras, avail, pos, scratch, count, raw, terms, policy, odd, length
                    )
                else:
                    stop = vector_lift(buf, end, hrows, hcols, extras, avail, pos, scratch, count, raw, terms)
                if stop != end:
                    end = stop
                    continue
            if stack[depth, 3] < 32 and budget - count < 2:
                best = -1
                leader = -1
                if scratch[3][5, 3] >= 0:
                    leader = scratch[3][5, 3]
                    best = 2 + 4 * int(ban[leader] > 0)
                for index in range(length - raw):
                    bit = scratch[3][1, index]
                    weight = 4 * int(ban[bit] > 0)
                    for slot in range(1, 4):
                        weight += int(pos[hcols[bit, slot]] >= 0)
                    if weight > best:
                        best = weight
                        leader = bit
                if best >= 2:
                    if (
                        count == budget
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
        if budget > 1 and length > 3 and not excluded:
            for slot in range(1, 4):
                gen = gcol[point, slot]
                if remaining[gen] > 2:
                    continue
                for edge in range(2, 7):
                    bit = np.uint32(grow[gen, edge])
                    if not (free[bit >> 6] >> (bit & 63)) & 1:
                        continue
                    hits = 0
                    for side in range(1, 4):
                        hits += int(pos[hcols[bit, side]] >= 0)
                    if not hits:
                        continue
                    stack[depth, 4 + stack[depth, 3]] = bit
                    stack[depth, 3] += 1
                    restrict(hcols, bits, free, avail, bit)
                    buf[end] = 18
                    end = write(buf, end + 1, points[bit])
                    buf[end] = 36
                    buf[end + 1] = 1
                    end = write(buf, end + 2, generators[gen])
                    serial += 2
        split = branch(odd, length, hrows, avail, ban, scratch, policy, paths)
        stack[depth, 0] = split
        stack[depth, 1] = avail[split]
        stack[depth, 2] = avail[split]
        word = avail[split]
        if budget >= 9:
            word = arrange(hrows, hcols, pos, split, word)
        if word < 256:
            buf[end] = 16
            end = put(buf, end + 1, terms[split])
        else:
            stack[depth, 1] = word
            buf[end] = 17
            end = put(buf, end + 1, terms[split])
            buf[end] = pop(word)
            end += 1
            while word:
                end = write(buf, end, points[hrows[split, (first(word) & 7) + 1]])
                word &= word - 1
    info[0], info[1], info[2] = depth, length, serial
    target[0] = syndrome
    return end, reason
