"""The compiled proof search of mixed_degree.

visit proves the subtree below one root for one task. It branches on odd checks and on single qubits and closes nodes
by CLOSE_STAB with one stabilizer and by CLOSE_PACK with odd checks and fans. It writes 16-bit tokens instead of
bytes: small tokens are literal bytes and the others index the checks, extra checks, qubits and stabilizers of a
block, and translate turns the tokens into the records of each block through the table built by encoding.
"""

import numpy as np
from numba.extending import register_jitable
from numba import njit
from ..witness_algebra import popcount as pop, ctz as trail
from ..trees import span_work


def stack(graph, fullwidth, level):
    rows, lens, cols, degree, positions, rank = graph
    depth = level + 2
    bound = min(len(rows), depth * cols.shape[1]) + 1
    return (
        np.zeros(8, np.int32),
        np.zeros((depth, bound), np.uint16),
        np.zeros(depth, np.int32),
        np.zeros(len(rows), np.uint32),
        np.zeros(len(rows), np.uint32),
        np.zeros(depth, np.uint16),
        np.zeros(depth, np.uint16),
        np.zeros(depth, np.uint32),
        np.zeros(depth, np.int32),
        np.zeros(len(cols) + 1, np.uint16),
        np.zeros(bound, np.uint16),
        np.zeros(depth, np.int32),
        np.zeros((fullwidth + 63) // 64, np.uint64),
    )


@njit(cache=True, inline="always")
def flip(col, cols, degree, positions, free):
    for slot in range(degree[col]):
        free[cols[col, slot]] ^= positions[col, slot]


@njit(cache=True, inline="always")
def augment(available, needed, links):
    nothing = np.uint64(0)
    if np.int32(pop(available)) < needed:
        return nothing
    if needed == 1:
        return available & -available
    while available:
        bit = available & -available
        available ^= bit
        second = available & links[np.int32(trail(bit))]
        if needed == 2 and second:
            return bit | (second & -second)
        while second:
            nxt = second & -second
            second ^= nxt
            last = second & links[np.int32(trail(nxt))]
            if last:
                return bit | nxt | (last & -last)
    return nothing


@register_jitable(cache=True, _nrt=False, no_cfunc_wrapper=True)
def forecast(
    rows,
    cols,
    lens,
    free,
    joint,
    syndrome,
    depth,
    length,
    odd,
    member,
    collision,
    shadow,
    valid,
    blocked,
    repeated,
    needed,
    params,
):
    best = 1 << 30
    selected = -1
    for index in range(length):
        row = syndrome[depth, index]
        bits = np.int32(free[row])
        hits = collision[row, 0, bits & 31] | collision[row, 1, (bits >> 5) & 31]
        clear = ~((blocked & ~hits) | repeated)
        price = 0
        while bits:
            pos = np.int32(trail(np.uint64(bits)))
            bits &= bits - 1
            adj = rows[row, pos]
            first = cols[adj, 0]
            second = cols[adj, 1]
            if first == row:
                first = cols[adj, 2]
            elif second == row:
                second = cols[adj, 2]
            upper = 0
            lower = 0
            for prev in range(length):
                target = syndrome[depth, prev]
                if target != row:
                    upper |= joint[first, target]
                    lower |= joint[second, target]
            upper &= free[first]
            lower &= free[second]
            contacts = np.int32(pop(np.uint64(upper))) + np.int32(pop(np.uint64(lower)))
            both = int(upper != 0 and lower != 0)
            options = (valid ^ member[adj]) & clear & ~shadow[row, pos]
            count = np.int32(pop(options))
            penalty = params[6] * (4 if not count else 1 if count == 1 else 0)
            direct = params[3] * contacts + params[11] * both
            price += 16 + penalty + direct + (penalty * direct * params[12] >> 5)
            if price >= best:
                break
        if price < best:
            best = price
            selected = np.int32(row)
    return selected


@njit(cache=True, _nrt=False, no_cfunc_wrapper=True)
def visit(graph, tables, bank, workspace, root, level, data, images, output, params, activity, samples, stab):
    rows, lens, cols, degree, positions, rank = graph
    joint, path, low, channels = tables
    odd, member, links, collision, shadow, bonus, extra = bank
    nearby, weights, scores = stab
    state, syndrome, counts, free, marks, included, split, left, begin, removed, pack, logical, work = workspace
    depth = state[0]
    size = state[1]
    mode = state[2]
    offset = 0
    if mode == 0:
        for row in range(len(rows)):
            bits = 0
            for slot in range(lens[row]):
                if rank[rows[row, slot]] >= rank[root]:
                    bits |= 1 << slot
            free[row] = bits
        left[0] = 0
        size = 0
        depth = 0
    while True:
        if offset + 256 >= len(output):
            state[0] = depth
            state[1] = size
            state[2] = mode
            return offset, 0
        if mode == 2:
            if depth == 0:
                state[2] = 0
                return offset, -1
            while size > begin[depth]:
                size -= 1
                flip(removed[size], cols, degree, positions, free)
            depth -= 1
            if len(scores):
                col = included[depth]
                for hit in range(nearby.shape[1]):
                    scores[nearby[col, hit]] -= weights[col, hit]
            if left[depth] == 0:
                continue
            if left[depth] == 0x80000000:
                left[depth] = 0
                mode = 1
                activity[0] += 1
            else:
                mode = 3
        if mode != 1:
            if mode == 0:
                col = root
            else:
                bits = np.uint64(left[depth])
                col = np.int32(rows[split[depth], np.int32(trail(bits))])
                left[depth] = bits & (bits - np.uint64(1))
            removed[size] = col
            size += 1
            active = (1 << degree[col]) - 1
            for slot in range(degree[col]):
                row = cols[col, slot]
                marks[row] = 1 << slot
                free[row] ^= positions[col, slot]
            length = 0
            for index in range(counts[depth]):
                row = syndrome[depth, index]
                active &= ~np.int32(marks[row])
                syndrome[depth + 1, length] = row
                length += int(marks[row] == 0)
            for slot in range(degree[col]):
                row = cols[col, slot]
                marks[row] = 0
                if active & (1 << slot):
                    syndrome[depth + 1, length] = row
                    length += 1
            included[depth] = col
            depth += 1
            begin[depth] = size
            counts[depth] = length
            left[depth] = 0
            activity[0] += 1
            close_row = -1
            if len(scores):
                for hit in range(nearby.shape[1]):
                    check = nearby[col, hit]
                    scores[check] += weights[col, hit]
                    if scores[check] >= 0:
                        close_row = np.int32(check)
            if not length:
                for block in range(len(images)):
                    for idx in range(depth):
                        logical[idx] = images[block, included[idx]]
                    if not span_work(logical, depth, data[0], data[1], data[2], work):
                        return offset, depth
                mode = 2
                continue
            if depth == level:
                mode = 2
                continue
            if close_row >= 0:
                output[offset] = 0x24
                output[offset + 1] = 1
                output[offset + 2] = 256 + len(rows) + len(cols) + close_row
                offset += 3
                mode = 2
                continue
        length = counts[depth]
        budget = level - depth
        needed = budget + 1 - length
        conflict = -1
        packed = 0
        additions = np.uint64(0)
        reserve = 0
        for index in range(length):
            row = syndrome[depth, index]
            clash = 0
            for prev in range(packed):
                clash |= joint[row, pack[prev]]
            clash &= free[row]
            if clash:
                conflict = np.int32(rows[row, np.int32(trail(np.uint64(clash)))])
                if needed >= 0:
                    break
            else:
                pack[packed] = row
                packed += 1
                if packed > budget:
                    break
        valid = np.uint64(0)
        blocked = np.uint64(0)
        repeated = np.uint64(0)
        if (conflict < 0 or (needed == 1 and params[14])) and needed >= 1 and params[0]:
            if conflict < 0 and needed == 1 and state[3] < len(samples) and length < 16:
                sample = state[3]
                state[3] += 1
                samples[sample, 0] = length
                for index in range(length):
                    row = syndrome[depth, index]
                    samples[sample, 1 + index] = row
                    samples[sample, 17 + index] = free[row]
            for index in range(length):
                row = syndrome[depth, index]
                valid ^= odd[row]
                bits = free[row]
                hit = collision[row, 0, bits & 31] | collision[row, 1, (bits >> 5) & 31]
                repeated |= hit & blocked
                blocked |= hit
            if needed <= 3 and conflict < 0:
                additions = augment(valid & ~blocked, needed, links)
            if needed == 1 and conflict < 0 and not additions and len(bonus):
                eligible = np.uint64(0)
                refuse = np.uint64(0)
                for index in range(length):
                    row = syndrome[depth, index]
                    eligible ^= bonus[row]
                    bits = free[row]
                    refuse |= extra[row, 0, bits & 31] | extra[row, 1, (bits >> 5) & 31]
                eligible &= ~refuse
                if eligible:
                    additions = eligible & -eligible
                    reserve = 64
            if needed == 1 and params[14] and not additions and valid:
                for index in range(length):
                    row = syndrome[depth, index]
                    if conflict >= 0:
                        found = False
                        for slot in range(degree[conflict]):
                            if row == cols[conflict, slot]:
                                found = True
                                break
                        if not found:
                            continue
                    bits = free[row]
                    hits = collision[row, 0, bits & 31] | collision[row, 1, (bits >> 5) & 31]
                    spare = valid & ~((blocked & ~hits) | repeated)
                    pair = augment(spare, 2, links)
                    if pair:
                        packed = 0
                        for prev in range(length):
                            other = syndrome[depth, prev]
                            if other == row:
                                continue
                            clash = 0
                            for test in range(packed):
                                clash |= joint[other, pack[test]]
                            if clash & free[other]:
                                break
                            pack[packed] = other
                            packed += 1
                        if packed == length - 1:
                            additions = pair
                            break
            if conflict < 0 and needed == 1 and not additions and params[5] and valid:
                candidates = valid & ~repeated
                if not candidates and params[5] >= 2:
                    candidates = valid
                if candidates:
                    first = candidates & -candidates
                    if params[15]:
                        multiple = np.uint64(0)
                        touched = np.uint64(0)
                        for index in range(length):
                            row = syndrome[depth, index]
                            bits = np.int32(free[row])
                            hits = collision[row, 0, bits & 31] | collision[row, 1, (bits >> 5) & 31]
                            if hits & candidates:
                                while bits:
                                    pos = np.int32(trail(np.uint64(bits)))
                                    adj = rows[row, pos]
                                    multiple |= touched & member[adj]
                                    touched |= member[adj]
                                    bits &= bits - 1
                        single = candidates & ~multiple
                        if single:
                            first = single & -single
                        elif params[15] == 2:
                            first = np.uint64(0)
                    for index in range(length):
                        row = syndrome[depth, index]
                        bits = free[row]
                        if first & (collision[row, 0, bits & 31] | collision[row, 1, (bits >> 5) & 31]):
                            bits = np.int32(bits)
                            while bits:
                                adj = rows[row, np.int32(trail(np.uint64(bits)))]
                                if member[adj] & first:
                                    conflict = np.int32(adj)
                                    break
                                bits &= bits - 1
                            break
        if packed > budget or additions:
            activity[1 + max(needed, 0)] += 1
            output[offset] = 0x20
            output[offset + 1] = budget + 1
            offset += 2
            for index in range(packed):
                output[offset] = 128 + pack[index]
                offset += 1
            while additions:
                output[offset] = 128 + len(rows) + reserve + np.int32(trail(additions))
                additions &= additions - np.uint64(1)
                offset += 1
            mode = 2
            continue
        if conflict >= 0 and (needed <= 1 or params[1]):
            output[offset] = 0x12
            output[offset + 1] = 256 + len(rows) + conflict
            offset += 2
            activity[5] += 1
            left[depth] = 0x80000000
            for index in range(length):
                row = syndrome[depth, index]
                common = 0
                for pos in range(lens[row]):
                    if rows[row, pos] == conflict:
                        common = 1 << pos
                        break
                if common:
                    split[depth] = row
                    break
            left[depth] |= common
            mode = 3
            continue
        best = 1 << 30
        selected = -1
        entries = length
        if params[12] and not len(scores) and params[0] and conflict < 0 and needed >= 3:
            selected = forecast(
                rows,
                cols,
                lens,
                free,
                joint,
                syndrome,
                depth,
                length,
                odd,
                member,
                collision,
                shadow,
                valid,
                blocked,
                repeated,
                needed,
                params,
            )
            entries = 0
        for index in range(entries):
            row = syndrome[depth, index]
            bits = free[row]
            lower = np.int32(bits & low[row])
            price = 16 * np.int32(pop(np.uint64(lower))) + params[2] * np.int32(pop(np.uint64(bits ^ lower)))
            if price >= best:
                continue
            close = 0
            if params[11] and params[0]:
                twice = 0
                for prev in range(length):
                    channel = channels[row, syndrome[depth, prev]]
                    twice |= close & channel
                    close |= channel
                one = (close | (close >> 16)) & lower
                two = ((close & (close >> 16)) | twice | (twice >> 16)) & lower
                price += params[3] * np.int32(pop(np.uint64(one)))
                price += params[11] * np.int32(pop(np.uint64(two)))
            elif params[3]:
                for prev in range(length):
                    close |= path[row, syndrome[depth, prev]]
                price += params[3] * np.int32(pop(np.uint64(close & lower)))
            if params[6] and price < best:
                hits = collision[row, 0, bits & 31] | collision[row, 1, (bits >> 5) & 31]
                clear = ~((blocked & ~hits) | repeated)
                while lower:
                    pos = np.int32(trail(np.uint64(lower)))
                    adj = rows[row, pos]
                    count = np.int32(pop((valid ^ member[adj]) & clear & ~shadow[row, pos]))
                    price += params[6] * (4 if not count else 1 if count == 1 else 0)
                    lower &= lower - 1
            if price < best:
                best = price
                selected = np.int32(row)
        output[offset] = 0x10
        output[offset + 1] = 128 + selected
        offset += 2
        activity[6 + min(9, max(needed, 0))] += 1
        if free[selected]:
            split[depth] = selected
            left[depth] = free[selected]
            mode = 3
        else:
            mode = 2


@njit(cache=True, no_cfunc_wrapper=True)
def encoding(table):
    code = np.empty((len(table), table.shape[1] + 128, 3), np.uint8)
    for block in range(len(table)):
        for index in range(code.shape[1]):
            value = index if index < 128 else table[block, index - 128]
            code[block, index, 0] = value if value < 128 else 128 + (value & 127)
            code[block, index, 1] = value >> 7
            code[block, index, 2] = 1 + int(value >= 128)
    return code


@njit(cache=True, no_cfunc_wrapper=True)
def translate(tokens, length, code, buffer):
    offset = 0
    for idx in range(length):
        token = tokens[idx]
        buffer[offset] = code[token, 0]
        buffer[offset + 1] = code[token, 1]
        offset += code[token, 2]
    return offset
