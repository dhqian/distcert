"""The compiled proof search of deg4_late_levels.

A node keeps up to 64 odd checks and a bit matrix that records which of them share a free qubit (transfer, discard).
decision either finds a packing of disjoint odd checks, possibly after splitting on a few shared qubits (SPLIT_QUBIT)
and exchanging odd checks for extra checks (exchange), or chooses an odd check to branch on (SPLIT_CHECK);
finish_pack writes the CLOSE_PACK record. blocks proves a level below each qubit orbit in turn and moves the orbit
to Out afterwards.
"""

import numpy as np
from numba.extending import register_jitable
from numba import njit, types
from numba.extending import intrinsic
from llvmlite import ir


@njit(cache=True, no_cfunc_wrapper=True)
def incidence(checks, width, degree, order):
    count, size = checks.shape
    rows = np.zeros((count, width), np.uint16)
    cols = np.zeros((size, degree), np.uint16)
    weights = np.zeros(count, np.int32)
    links = np.zeros(size, np.int32)
    for row in range(count):
        for col in order:
            if checks[row, col]:
                rows[row, weights[row]] = col
                cols[col, links[col]] = row
                weights[row] += 1
                links[col] += 1
    return rows, cols, weights, links


def incidence_of(mat, order):
    return incidence(mat, int(mat.sum(axis=1).max(initial=0)), int(mat.sum(axis=0).max(initial=0)), order)


@njit(cache=True, no_cfunc_wrapper=True)
def structure(rows, cols, weights, links):
    count = len(rows)
    size = len(cols)
    position = np.zeros((size, count), np.uint16)
    hit = np.zeros((size, count), np.uint8)
    cross = np.zeros((count, count), np.uint16)
    together = np.zeros((size, count), np.uint64)
    for row in range(count):
        for idx in range(weights[row]):
            col = rows[row, idx]
            position[col, row] = 1 << idx
            for end in range(links[col]):
                other = cols[col, end]
                if other != row:
                    if cross[row, other] != 0:
                        return False, position, hit, cross, together
                    cross[row, other] = 1 << idx
    for col in range(size):
        for idx in range(links[col]):
            row = cols[col, idx]
            hit[col, row] = 1 << idx
            for place in range(weights[row]):
                dst = rows[row, place]
                if dst == col:
                    continue
                for end in range(links[dst]):
                    other = cols[dst, end]
                    if other != row:
                        together[col, other] |= np.uint64(position[dst, other]) << np.uint64(idx * 16)
    return True, position, hit, cross, together


@intrinsic
def popcount(typer, word):
    def emit(context, builder, signature, args):
        return builder.ctpop(args[0])

    return types.int64(types.uint64), emit


@intrinsic
def first(typer, word):
    def emit(context, builder, signature, args):
        return builder.cttz(args[0], ir.Constant(ir.IntType(1), 0))

    return types.int64(types.uint64), emit


UNIT = np.uint64(1)


ZERO = np.uint64(0)


REPEAT = np.uint64(0x0001000100010001)


@njit(inline="always")
def bit(slot):
    return UNIT << np.uint64(slot)


@njit(inline="always")
def put(buf, offset, number):
    if number < 128:
        buf[offset] = number
        return offset + 1
    buf[offset] = number | 128
    buf[offset + 1] = number >> 7
    return offset + 2


@njit(inline="always")
def write_pack(buf, offset, ids, depth, chosen, need, style):
    buf[offset] = 32
    buf[offset + 1] = need
    offset += 2
    if style > 0:
        pos = offset
        large = ZERO
        for _ in range(need):
            slot = first(chosen)
            row = ids[depth, slot]
            chosen &= chosen - UNIT
            buf[pos] = row
            pos += row < 128
            large |= np.uint64(row >= 128) << np.uint64(slot)
        end = pos + 2 * popcount(large)
        place = end
        while large:
            row = ids[depth, first(large)]
            place -= 2
            buf[place] = row | 128
            buf[place + 1] = row >> 7
            large &= large - UNIT
        return end
    for _ in range(need):
        slot = first(chosen)
        offset = put(buf, offset, ids[depth, slot])
        chosen &= chosen - UNIT
    return offset


@njit(inline="always")
def block(cols, position, live, col):
    for end in range(4):
        row = cols[col, end]
        live[row] ^= position[col, row]


@njit(inline="always")
def transfer(col, depth, tables, live, ids, edges, alive, lanes, slots):
    rows, cols, position, hit, cross, together, reach = tables[:7]
    old = alive[depth - 1]
    scan = old
    remain = old
    new = 15
    while scan:
        idx = first(scan)
        scan &= scan - UNIT
        row = ids[depth - 1, idx]
        flag = hit[col, row]
        if flag:
            remain ^= bit(idx)
            new ^= flag
    mask = lanes[new]
    fresh = new
    total = remain
    while fresh:
        at = first(fresh)
        fresh &= fresh - 1
        slot = first(~total)
        total |= bit(slot)
        ids[depth, slot] = cols[col, at]
        edges[depth, slot] = ZERO
        slots[at] = slot
    scan = remain
    while scan:
        idx = first(scan)
        scan &= scan - UNIT
        row = ids[depth - 1, idx]
        ids[depth, idx] = row
        neighbors = edges[depth - 1, idx] & remain
        # Lane i of together[col, row] holds the positions in row of the qubits that row shares with the i-th
        # check through col.
        shared = together[col, row] & mask & (REPEAT * live[row])
        while shared:
            dest = slots[first(shared) >> 4]
            neighbors |= bit(dest)
            edges[depth, dest] |= bit(idx)
            shared &= shared - UNIT
        edges[depth, idx] = neighbors
    alive[depth] = total
    return total


@njit(inline="always")
def discard(depth, col, tables, ids, edges, alive):
    hit = tables[3]
    scan = alive[depth]
    removed = ZERO
    while scan:
        idx = first(scan)
        scan &= scan - UNIT
        if hit[col, ids[depth, idx]]:
            removed |= bit(idx)
    scan = removed
    while scan:
        idx = first(scan)
        scan &= scan - UNIT
        edges[depth, idx] &= ~removed


@njit(inline="always")
def prune(depth, edges, chosen, drops):
    for _ in range(drops):
        mask = chosen
        largest = 0
        cut = 0
        while mask:
            idx = first(mask)
            mask &= mask - UNIT
            degree = popcount(edges[depth, idx] & chosen)
            if degree > largest:
                largest = degree
                cut = idx
        if largest == 0:
            return chosen, True
        chosen ^= bit(cut)
    mask = chosen
    while mask:
        idx = first(mask)
        mask &= mask - UNIT
        if edges[depth, idx] & mask:
            return chosen, False
    return chosen, True


@njit(inline="always")
def peel(depth, edges, chosen, drops):
    active = chosen
    while active:
        mask = active
        largest = 0
        cut = 0
        while mask:
            idx = first(mask)
            mask &= mask - UNIT
            group = edges[depth, idx] & active
            degree = popcount(group)
            if degree == 0:
                active ^= bit(idx)
            elif degree == 1:
                cut = first(group)
                largest = degree
                break
            elif degree > largest:
                largest = degree
                cut = idx
        if not largest:
            break
        if drops == 0:
            return chosen, False
        drops -= 1
        active ^= bit(cut)
        chosen ^= bit(cut)
    return chosen, True


@njit(inline="always")
def extract(depth, ids, edges, chosen, tables, path, count):
    rows, cols, position, hit, cross, together, reach = tables[:7]
    length = 0
    mask = chosen
    while mask:
        idx = first(mask)
        mask &= mask - UNIT
        overlap = edges[depth, idx] & mask
        if not overlap:
            continue
        row = ids[depth, idx]
        remaining = 0
        while overlap:
            other = first(overlap)
            overlap &= overlap - UNIT
            remaining |= cross[row, ids[depth, other]]
        while remaining:
            col = rows[row, first(remaining)]
            remaining &= remaining - 1
            if count[col] == 0:
                count[col] = 1
                path[depth, length] = col
                length += 1
    for idx in range(length):
        count[path[depth, idx]] = 0
    return length


@njit(inline="always")
def price(depth, col, ids, alive, edges, tables, live, weight, params, lanes):
    rows, cols, position, hit, cross, together, reach = tables[:7]
    mask = alive[depth]
    loss = ZERO
    missing = 15
    while mask:
        idx = first(mask)
        mask &= mask - UNIT
        action = hit[col, ids[depth, idx]]
        if action:
            loss |= bit(idx)
            missing ^= action
    mask = alive[depth] ^ loss
    delta = 0
    isolated = 0
    combined = ZERO
    selector = lanes[missing]
    while mask:
        idx = first(mask)
        mask &= mask - UNIT
        row = ids[depth, idx]
        old = popcount(edges[depth, idx])
        removed = popcount(edges[depth, idx] & loss)
        beyond = together[col, row] & (REPEAT * live[row]) & selector
        combined |= beyond
        added = popcount(beyond)
        delta += added - removed
        isolated += int(old + added == removed) - int(old == 0)
    hits = popcount(loss)
    dispersed = int(bool(combined & 65535)) + int(bool(combined & 4294901760))
    dispersed += int(bool((combined >> np.uint64(32)) & 65535)) + int(bool(combined >> np.uint64(48)))
    score = params[0] * (hits - 1) + params[1] * delta + params[2] * isolated
    score += params[22] * dispersed
    return weight[min(255, max(0, int(128 + score)))], loss


@register_jitable(no_cfunc_wrapper=True)
def weighted(depth, drops, ids, alive, edges, tables, live, path, count, weight, params, scratch, chosen, length):
    members, penalty, rowcost, lanes = scratch
    full = alive[depth]
    span = extract(depth, ids, edges, full, tables, path, count)
    scan = full
    while scan:
        rowcost[first(scan)] = 0.0
        scan &= scan - UNIT
    value = 0.0
    for pos in range(span):
        col = path[depth, pos]
        cost, mask = price(depth, col, ids, alive, edges, tables, live, weight, params, lanes)
        members[pos] = mask
        count[col] = cost
        if popcount(mask & chosen) >= 2:
            value += cost
        if popcount(mask) >= 3:
            cost *= params[11]
        penalty[pos] = cost
        while mask:
            slot = first(mask)
            mask &= mask - UNIT
            rowcost[slot] += cost
    selected = full
    for _ in range(drops):
        scan = selected
        high = 0.0
        cut = first(scan)
        while scan:
            slot = first(scan)
            scan &= scan - UNIT
            if rowcost[slot] > high:
                cut = slot
                high = rowcost[slot]
        selected ^= bit(cut)
        for pos in range(span):
            mask = members[pos]
            if mask & bit(cut):
                mask ^= bit(cut)
                members[pos] = mask
                if popcount(mask) == 1:
                    rowcost[first(mask)] -= penalty[pos]
    alternative = 0.0
    for pos in range(span):
        col = path[depth, pos]
        if popcount(members[pos]) >= 2:
            alternative += count[col]
        count[col] = 0
    if alternative < value:
        chosen = selected
    return chosen, extract(depth, ids, edges, chosen, tables, path, count)


@register_jitable(no_cfunc_wrapper=True)
def exchange(depth, ids, alive, tables, live, path, length, chosen, alternate):
    rows, cols, position, hit, cross, together, reach, bridges, cover = tables
    done = 0
    keep = 0
    touched = ZERO
    for pos in range(length):
        col = path[depth, pos]
        if not bridges[col, 4, 0]:
            path[depth, keep] = col
            keep += 1
            continue
        scan = alive[depth]
        available = 15
        pair = ZERO
        while scan:
            slot = first(scan)
            scan &= scan - UNIT
            link = hit[col, ids[depth, slot]]
            if link:
                pair |= bit(slot)
                available ^= link
        pair &= chosen
        replaced = False
        if popcount(pair) == 2 and available:
            targets = pair & ~touched
            while targets and not replaced:
                slot = first(targets)
                targets &= targets - UNIT
                src = ids[depth, slot]
                start = first(hit[col, src])
                choices = available
                while choices:
                    end = first(choices)
                    choices &= choices - 1
                    key = bridges[col, start, end]
                    if not key:
                        continue
                    borrow = cols[col, end]
                    scan = chosen ^ pair
                    conflict = False
                    while scan:
                        idx = first(scan)
                        scan &= scan - UNIT
                        if cross[borrow, ids[depth, idx]] & live[borrow]:
                            conflict = True
                            break
                    for idx in range(done):
                        previous = alternate[depth, idx, 2]
                        if previous == borrow or (cross[borrow, previous] & live[borrow]):
                            conflict = True
                    if not conflict:
                        alternate[depth, done, 0] = slot
                        alternate[depth, done, 1] = key
                        alternate[depth, done, 2] = borrow
                        done += 1
                        touched |= bit(slot)
                        replaced = True
                        break
        if not replaced:
            path[depth, keep] = col
            keep += 1
    return keep, done


@njit(inline="always")
def finish_pack(buf, offset, ids, depth, chosen, need, style, alternate, repairs):
    for idx in range(repairs):
        ids[depth, alternate[depth, idx, 0]] = alternate[depth, idx, 1]
    return write_pack(buf, offset, ids, depth, chosen, need, style)


@njit(no_cfunc_wrapper=True)
def decision(depth, need, ids, alive, edges, tables, live, path, count, weight, params, enable, scratch):
    rows, cols, position, hit, cross, together, reach = tables[:7]
    full = alive[depth]
    drops = popcount(full) - need
    early = 0
    if enable and drops < 0 and drops >= -params[7] and depth <= params[9]:
        span = extract(depth, ids, edges, full, tables, path, count)
        for pos in range(span):
            col = path[depth, pos]
            score = price(depth, col, ids, alive, edges, tables, live, weight, params, scratch[3])[0]
            if score <= params[8]:
                dest = early
                while dest and count[path[depth, dest - 1]] > score:
                    path[depth, dest] = path[depth, dest - 1]
                    dest -= 1
                path[depth, dest] = col
                count[col] = score
                early += 1
        for pos in range(early):
            count[path[depth, pos]] = 0
        if early:
            return ZERO, early, -2
    if drops >= 0:
        chosen, done = prune(depth, edges, full, drops)
        if done:
            return chosen, 0, -1
        if params[20] and drops >= 2:
            alternate, done = peel(depth, edges, full, drops)
            if done:
                return alternate, 0, -1
        length = extract(depth, ids, edges, chosen, tables, path, count)
        if depth <= params[10] and drops > 0 and length >= params[12]:
            chosen, length = weighted(
                depth, drops, ids, alive, edges, tables, live, path, count, weight, params, scratch, chosen, length
            )
        if length <= params[3]:
            if length >= 2 and depth <= params[4]:
                for pos in range(length):
                    col = path[depth, pos]
                    score = (
                        params[21] * price(depth, col, ids, alive, edges, tables, live, weight, params, scratch[3])[0]
                    )
                    dest = pos
                    while dest and count[path[depth, dest - 1]] > score:
                        path[depth, dest] = path[depth, dest - 1]
                        dest -= 1
                    path[depth, dest] = col
                    count[col] = score
                for pos in range(length):
                    count[path[depth, pos]] = 0
            return chosen, length, -1
    best = np.inf
    pick = -1
    smooth = params[13] > 0 and drops < 0 and depth >= params[14]
    if smooth:
        scan = full
        while scan:
            if edges[depth, first(scan)]:
                smooth = False
                break
            scan &= scan - UNIT
    mask = full
    while mask:
        idx = first(mask)
        mask &= mask - UNIT
        row = ids[depth, idx]
        options = np.int64(live[row])
        if smooth:
            scan = full ^ bit(idx)
            seen = twice = triple = ZERO
            while scan:
                incoming = reach[row, ids[depth, first(scan)]]
                scan &= scan - UNIT
                triple |= twice & incoming
                twice |= seen & incoming
                seen |= incoming
            first_lane = seen >> np.uint64(16)
            second_lane = seen >> np.uint64(32)
            several = (seen & first_lane) | (seen & second_lane) | (first_lane & second_lane)
            all_three = seen & first_lane & second_lane
            active = np.uint64(options)
            score = 16.0 * popcount(options)
            score += params[13] * popcount(all_three & active)
            score += params[15] * popcount(several & active)
            score += params[16] * popcount(seen & (active * REPEAT))
            score += params[17] * (popcount(twice & (active * REPEAT)) + popcount(triple & (active * REPEAT)))
            score += params[18] * popcount(twice & (twice >> np.uint64(16)) & (twice >> np.uint64(32)) & active)
        elif depth <= params[5]:
            score = 0.0
            while options:
                col = rows[row, first(options)]
                options &= options - 1
                score += price(depth, col, ids, alive, edges, tables, live, weight, params, scratch[3])[0]
                if score >= best:
                    break
        else:
            score = popcount(options) + params[6] * popcount(edges[depth, idx])
        score *= 1.0 + params[24] * tables[8][row]
        if score < best:
            pick = np.int64(row)
            best = score
    options = np.int64(live[pick])
    length = 0
    while options:
        path[depth, length] = rows[pick, first(options)]
        options &= options - 1
        length += 1
    return ZERO, length, pick


@njit(cache=True, no_cfunc_wrapper=True)
def walk(level, depth, buf, tables, state, params):
    rows, cols, position, hit, cross, together, reach = tables[:7]
    style = params[19] if len(rows) > 64 else 0.0
    (
        live,
        ids,
        edges,
        alive,
        lanes,
        slots,
        paths,
        count,
        weight,
        length,
        step,
        chosen,
        stats,
        early,
        scratch,
        alternate,
        repairs,
    ) = state
    offset = 0
    while depth >= 0 and offset < len(buf) - 256:
        if step[depth] == length[depth]:
            if early[depth]:
                pack, span, row = decision(
                    depth,
                    level - depth + 1,
                    ids,
                    alive,
                    edges,
                    tables,
                    live,
                    paths,
                    count,
                    weight,
                    params,
                    False,
                    scratch,
                )
                stats[depth, 2] += 1
                buf[offset] = 16
                offset = put(buf, offset + 1, row)
                length[depth] = span
                step[depth] = 0
                early[depth] = False
                continue
            if chosen[depth]:
                offset = finish_pack(
                    buf, offset, ids, depth, chosen[depth], level - depth + 1, style, alternate, repairs[depth]
                )
            for idx in range(step[depth]):
                block(cols, position, live, paths[depth, idx])
            for idx in range(stats[depth, 5]):
                block(cols, position, live, paths[depth, 511 - idx])
            depth -= 1
            continue
        col = paths[depth, step[depth]]
        step[depth] += 1
        if chosen[depth] or early[depth]:
            buf[offset] = 18
            offset = put(buf, offset + 1, col)
        block(cols, position, live, col)
        depth += 1
        full = transfer(col, depth, tables, live, ids, edges, alive, lanes, slots)
        if step[depth - 1] < length[depth - 1] or early[depth - 1]:
            discard(depth - 1, col, tables, ids, edges, alive)
        stats[depth, 0] += 1
        if not full:
            return depth - 1, offset, depth
        if depth == level:
            depth -= 1
            continue
        need = level - depth + 1
        pack, span, row = decision(
            depth, need, ids, alive, edges, tables, live, paths, count, weight, params, True, scratch
        )
        repairs[depth] = 0
        if pack and span and params[23] > 0:
            span, repairs[depth] = exchange(depth, ids, alive, tables, live, paths, span, pack, alternate)
            stats[depth, 6] += repairs[depth]
        if pack and span == 0:
            offset = finish_pack(buf, offset, ids, depth, pack, need, style, alternate, repairs[depth])
            stats[depth, 1] += 1
            depth -= 1
            continue
        stats[depth, 5] = 0
        early[depth] = row == -2
        if early[depth]:
            stats[depth, 4] += span
            stats[depth, 5] = span
            for idx in range(span):
                paths[depth, 511 - idx] = paths[depth, idx]
        elif not pack:
            stats[depth, 2] += 1
            buf[offset] = 16
            offset = put(buf, offset + 1, row)
        else:
            stats[depth, 3] += 1
            stats[depth, 4] += span
        step[depth] = 0
        length[depth] = span
        chosen[depth] = pack
    return depth, offset, 0


@njit(cache=True, no_cfunc_wrapper=True)
def preview_table(rows, cols, weights, cross):
    result = np.zeros(cross.shape, np.uint64)
    for row in range(len(rows)):
        for idx in range(weights[row]):
            col = rows[row, idx]
            lane = idx
            for end in range(4):
                neighbor = cols[col, end]
                if neighbor != row:
                    for other in range(len(rows)):
                        if cross[neighbor, other]:
                            result[row, other] |= bit(lane)
                    lane += 16
    return result


def prepare(checks, order):
    rows, cols, weights, links = incidence_of(checks, order)
    if cols.shape[1] != 4 or links.min() != 4 or rows.shape[1] > 16:
        return None
    valid, position, hit, cross, together = structure(rows, cols, weights, links)
    if not valid:
        return None
    reach = preview_table(rows, cols, weights, cross)
    bridges = np.zeros((len(cols), 5, 4), np.int32)
    cover = np.zeros(len(rows))
    return (rows, cols, position, hit, cross, together, reach, bridges, cover), ((1 << weights) - 1).astype(np.uint16)


def bank(data, parts, params):
    if data is None or not params[23]:
        return []
    rows, cols, position, hit, cross, together, reach, bridges, cover = data[0]
    bridges.fill(0)
    cover.fill(0)
    count = len(rows)
    links = np.zeros(count)
    for pos, part in enumerate(parts[:4]):
        links[cols[part[0]]] += 0.48**pos
    links += (cross != 0) @ links * 0.04
    pairs = []
    for col, neighbors in enumerate(cols):
        for left in range(4):
            for right in range(left):
                value = params[25] * (links[neighbors[left]] + links[neighbors[right]])
                pairs.append((-value, col, left, right))
    pairs.sort()
    extra = []
    for _, col, left, right in pairs[:count]:
        bridges[col, 4, 0] = 1
        bridges[col, left, right] = bridges[col, right, left] = count + len(extra)
        cover[cols[col, left]] += 1.0 / (rows.shape[1] * 3)
        cover[cols[col, right]] += 1.0 / (rows.shape[1] * 3)
        extra.append([cols[col, left], cols[col, right]])
    return extra


def configuration():
    return np.array(
        [16, 2.72, -4, 13, 12, 9, 0.4, 17, 5, 12, 12, 0.6, 1, 24, 6, 2, 1, 1, 12, 1, 1, 1, 3, 1, 0.08, 1],
        dtype=np.float64,
    )


def allocate(data, level):
    tables, initial = data
    size = len(tables[1])
    height = level + 1
    lanes = np.array(
        [sum(65535 << (16 * idx) for idx in range(4) if flag & (1 << idx)) for flag in range(16)], np.uint64
    )
    return (
        initial.copy(),
        np.empty((height, 64), np.uint16),
        np.zeros((height, 64), np.uint64),
        np.zeros(height, np.uint64),
        lanes,
        np.zeros(4, np.int32),
        np.empty((height, 512), np.uint16),
        np.zeros(size),
        np.exp2((np.arange(256) - 128) / 16.0),
        np.zeros(height, np.int32),
        np.zeros(height, np.int32),
        np.zeros(height, np.uint64),
        np.zeros((height, 7), np.int64),
        np.zeros(height, np.bool_),
        (np.empty(512, np.uint64), np.empty(512), np.empty(64), lanes),
        np.empty((height, 64, 3), np.uint16),
        np.zeros(height, np.int32),
    )


@njit(cache=True, no_cfunc_wrapper=True)
def exclude(tables, live, members):
    for col in members:
        block(tables[1], tables[2], live, col)


def blocks(data, parts, level, params, labels, chunk=524288):
    tables, initial = data
    state = allocate(data, level)
    paths, length, step = state[6], state[9], state[10]
    buf = np.empty(chunk, np.uint8)
    for members in parts:
        depth = 0
        length[0] = 1
        step[0] = 0
        paths[0, 0] = members[0]
        while depth >= 0:
            depth, size, test = walk(level, depth, buf, tables, state, params)
            if size:
                yield buf[:size].tobytes()
            if test:
                support = [int(paths[idx, step[idx] - 1]) for idx in range(test)]
                if np.bitwise_xor.reduce(labels[support], axis=0).any():
                    return support
        exclude(tables, state[0], np.array(members, np.int32))
