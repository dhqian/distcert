"""Compiled depth-first search for one level of deg3_w6 on codes too large for the bit masks of compact. The free
qubits of every check are kept as a bit set over the positions of the check, and packings are found by marking qubits
with a serial number; traverse() has the calling convention of compact.traverse and writes the same kinds of records
except SPLIT_CHECK_ORD."""

import numpy as np
from numba import njit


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
    free[bit] ^= 1
    for slot in range(hits[bit, 0]):
        row = hits[bit, 1 + slot]
        avail[row] ^= rows[bit, slot]


@njit(inline="always")
def flip(hits, odd, pos, length, bit):
    for index in range(1, hits[bit, 0] + 1):
        row = hits[bit, index]
        where = pos[row]
        if where < 0:
            pos[row] = length
            odd[length] = row
            length += 1
        else:
            length -= 1
            last = odd[length]
            odd[where] = last
            pos[last] = where
            pos[row] = -1
    return length


@njit(inline="always")
def stabilize(gcol, grow, remaining, ban, bit, delta):
    close = -1
    for index in range(1, gcol[bit, 0] + 1):
        row = gcol[bit, index]
        before = remaining[row]
        after = before - delta * (2 - int(bit == grow[row, 1]))
        remaining[row] = after
        if after <= 0:
            close = row
        if (before <= 2) != (after <= 2):
            for other in range(2, grow[row, 0] + 1):
                ban[grow[row, other]] += delta
        if (before <= 1) != (after <= 1):
            ban[grow[row, 1]] += delta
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
    return pop((mask & -mask) - 1)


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
def output_pack(buf, end, chosen, count):
    buf[end] = 32
    buf[end + 1] = count
    end += 2
    for index in range(count):
        end = write(buf, end, chosen[index])
    return end


@njit
def pack(odd, length, hrows, avail, scratch, budget, serial, policy):
    selected, mark, score, aux, load = scratch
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


@njit
def add_shells(odd, length, avail, free, scratch, count, raw, budget, serial, extras, policy):
    centers, numbers, overlap, supports, pairs, usage = extras
    selected, mark, score, aux, load = scratch
    width = centers.shape[1]
    for slot in range(raw):
        other = selected[slot]
        aux[2, slot] = avail[other] * 0x01010101010101
    for index in range(raw):
        if raw - index + count < budget:
            break
        row = selected[index]
        todo = ((1 << width) - 1) ^ avail[row]
        while todo:
            gap = first(todo)
            offset = row * width + gap
            parity = 0
            used = 0
            for slot in range(raw):
                conflict = overlap[offset, selected[slot]]
                parity ^= conflict
                used |= conflict & aux[2, slot]
            for slot in range(length - raw):
                parity ^= overlap[offset, aux[0, slot]]
            candidates = parity >> 56
            used |= used >> 4
            used |= used >> 2
            used |= used >> 1
            blocked = ((used & 0x01010101010101) * 0x0102040810204080) >> 56
            candidates &= ~blocked
            while candidates:
                pick = first(candidates)
                candidates &= candidates - 1
                code = centers[row, gap] + pick
                if count > raw:
                    for idx in range(1, supports[code, 0] + 1):
                        point = supports[code, idx]
                        if mark[point] == serial:
                            break
                    else:
                        point = -1
                    if point != -1:
                        continue
                selected[count] = code + len(avail)
                count += 1
                if count > budget:
                    return count
                for idx in range(1, supports[code, 0] + 1):
                    point = supports[code, idx]
                    if free[point]:
                        mark[point] = serial
                todo = 0
                break
            todo &= todo - 1
    return count


@njit(inline="always")
def outside(near, hole, hrows, avail, mark, serial):
    mask = avail[near]
    while mask:
        point = hrows[near, first(mask) + 1]
        if point != hole and mark[point] == serial:
            return False
        mask &= mask - 1
    return True


@njit(inline="always")
def occupy(row, hrows, avail, mark, serial):
    mask = avail[row]
    while mask:
        mark[hrows[row, first(mask) + 1]] = serial
        mask &= mask - 1


@njit(inline="always")
def replacement(row, point, hrows, hcols, pairs, avail, pos, mark, serial):
    for index in range(1, hcols[point, 0] + 1):
        near = hcols[point, index]
        if pos[near] < 0 and pairs[row, near] > 0 and outside(near, point, hrows, avail, mark, serial):
            return near
    return -1


@njit
def repair(hrows, hcols, pairs, avail, pos, scratch, count, rejects, budget, serial):
    selected, mark, score, aux, load = scratch
    for slot in range(rejects):
        row = aux[0, slot]
        point = aux[1, slot]
        if outside(row, point, hrows, avail, mark, serial):
            near = replacement(row, point, hrows, hcols, pairs, avail, pos, mark, serial)
            if near >= 0:
                selected[count] = pairs[row, near]
                count += 1
                if count > budget:
                    break
                occupy(row, hrows, avail, mark, serial)
                occupy(near, hrows, avail, mark, serial)
    return count


@njit
def lift(buf, end, hrows, hcols, pairs, avail, pos, scratch, count, raw, serial):
    selected, mark, score, aux, load = scratch
    for slot in range(raw):
        row = selected[slot]
        mask = avail[row]
        total = 0
        while mask:
            point = hrows[row, first(mask) + 1]
            near = replacement(row, point, hrows, hcols, pairs, avail, pos, mark, serial)
            if near < 0:
                break
            selected[count + total] = pairs[row, near]
            total += 1
            mask &= mask - 1
        if not mask and total:
            buf[end] = 33
            buf[end + 1] = total
            end = write(buf, end + 2, total + count)
            for index in range(total + count):
                end = write(buf, end, selected[index])
                buf[end] = 1 if index >= count or index == slot else total
                end += 1
            return end
    return end


@njit
def branch(odd, length, hrows, avail, ban, scratch, policy, paths):
    best = 1 << 30
    winner = -1
    for index in range(length):
        row = odd[index]
        todo = np.int64(avail[row])
        cost = pop(todo) * policy[2]
        while todo:
            point = hrows[row, first(todo) + 1]
            cost += 100 * int(ban[point] == 0)
            todo &= todo - 1
        if (policy[0] or policy[1]) and len(paths):
            total = 0
            for near in range(length):
                total += paths[row, odd[near]]
            cost += policy[0] * (total & 65535) + policy[1] * (total >> 16)
        if cost < best:
            best = cost
            winner = row
    return winner


@njit(cache=True)
def traverse(limit, graph, state, scratch, buf, policy, extras):
    hrows, hcols, bits, grow, gcol, roots, orbit, hashes, filt, paths = graph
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
                stack[depth, 1] = todo & (todo - 1)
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
            end = write(buf, end + 2, close)
            continue
        if budget <= 2 and tail(hrows, avail, odd[0], budget, syndrome, hashes, filt):
            buf[end] = 38
            end = write(buf, end + 1, odd[0])
            continue
        if length >= budget or (len(extras[0]) and 2 * length > budget):
            count = pack(odd, length, hrows, avail, scratch, budget, serial, policy)
            raw = count
            if policy[4] and count <= budget:
                for index in range(raw):
                    row = scratch[0][index]
                    gap = first(~avail[row])
                    extras[5][row, gap] += 1
            paired = len(extras[4]) and policy[3] > 0
            if count <= budget and paired and (policy[3] & 1):
                count = repair(hrows, hcols, extras[4], avail, pos, scratch, count, length - raw, budget, serial)
            if count <= budget and len(extras[0]) and count + raw >= budget:
                count = add_shells(odd, length, avail, free, scratch, count, raw, budget, serial, extras, policy)
            if count <= budget and paired and (policy[3] & 2):
                count = repair(hrows, hcols, extras[4], avail, pos, scratch, count, length - raw, budget, serial)
            if count > budget:
                end = output_pack(buf, end, scratch[0], count)
                continue
            if count == budget and paired and (policy[3] & 4):
                stop = lift(buf, end, hrows, hcols, extras[4], avail, pos, scratch, count, raw, serial)
                if stop != end:
                    end = stop
                    continue
            if policy[6] and stack[depth, 3] < 32 and length > raw and budget - count < policy[6]:
                best = -1
                leader = -1
                for index in range(length - raw):
                    bit = scratch[3][1, index]
                    weight = 4 * int(ban[bit] > 0)
                    for slot in range(1, hcols[bit, 0] + 1):
                        weight += int(pos[hcols[bit, slot]] >= 0)
                    if weight > best:
                        best = weight
                        leader = bit
                if best >= policy[7]:
                    stack[depth, 0] = -leader - 1
                    stack[depth, 1] = 1
                    buf[end] = 18
                    end = write(buf, end + 1, leader)
                    continue
        split = branch(odd, length, hrows, avail, ban, scratch, policy, paths)
        stack[depth, 0] = split
        stack[depth, 1] = avail[split]
        stack[depth, 2] = avail[split]
        buf[end] = 16
        end = write(buf, end + 1, split)
    info[0], info[1], info[2] = depth, length, serial
    target[0] = syndrome
    return end, reason
