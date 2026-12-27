"""Packing closures and branching choice of the deg4_pairs search, on rows stored as bit sets of at most 512 bits.
pack() packs odd checks with disjoint free qubits, repairs a collision with a pair extra check through the shared qubit,
and writes CLOSE_PACK when more terms than the budget fit; when exactly the budget fits, lift() tries to gain one more
term and writes CLOSE_PACK or CLOSE_LP. decide() returns an odd check without free qubits, writes a packing, or chooses
the qubit shared by two odd checks (SPLIT_QUBIT) or an odd check (SPLIT_CHECK) to branch on."""

import numpy as np
from llvmlite import ir
from numba import njit, types
from numba.extending import intrinsic


@intrinsic
def popcount(context, value):
    def emit(context, builder, signature, args):
        return builder.ctpop(args[0])

    return types.int64(types.uint64), emit


@intrinsic
def low(context, value):
    def emit(context, builder, signature, args):
        return builder.cttz(args[0], context.get_constant(types.boolean, False))

    return types.int64(types.uint64), emit


@intrinsic
def add_cover(context, adj_type, workspace_type, row_type):
    def emit(ctx, builder, signature, args):
        adj, workspace, row = args
        adj_data = ctx.make_array(adj_type)(ctx, builder, adj).data
        work_data = ctx.make_array(workspace_type)(ctx, builder, workspace).data
        offset = ctx.cast(builder, row, row_type, types.int64)
        vector_ptr = ir.VectorType(ir.IntType(64), 8).as_pointer()
        source = builder.bitcast(adj_data, vector_ptr)
        target = builder.bitcast(work_data, vector_ptr)
        mask = builder.load(builder.gep(source, [offset]), align=8)
        pointers = [builder.gep(target, [ir.Constant(ir.IntType(64), lane)]) for lane in (1, 2, 3)]
        once, twice, thrice = [builder.load(ptr, align=8) for ptr in pointers]
        builder.store(builder.or_(once, mask), pointers[0], align=8)
        builder.store(builder.or_(twice, builder.and_(once, mask)), pointers[1], align=8)
        builder.store(builder.or_(thrice, builder.and_(twice, mask)), pointers[2], align=8)
        return ctx.get_dummy_value()

    return types.void(adj_type, workspace_type, row_type), emit


@njit(_nrt=False, inline="always")
def write(output, end, num):
    while num >= 128:
        output[end] = num | 128
        num >>= 7
        end += 1
    output[end] = num
    return end + 1


@njit(_nrt=False, inline="always")
def unit(row):
    return np.uint64(1) << np.uint64(row & 63)


@njit(_nrt=False, inline="always")
def change_edges(cols, edge, bit):
    for first in range(4):
        row = cols[bit, first]
        for offset in range(1, 4):
            neighbor = cols[bit, (first + offset) & 3]
            edge[row, neighbor >> 6] ^= unit(neighbor)


@njit(_nrt=False, inline="always")
def marked(space, lane, row):
    return (space[lane, row >> 6] & unit(row)) != 0


@njit(_nrt=False, inline="always")
def degree(edge, marks, row):
    total = 0
    for word in range(8):
        total += popcount(edge[row, word] & marks[word])
    return total


@njit(_nrt=False, inline="always")
def neighbor(edge, space, row, except_row):
    for word in range(8):
        mask = edge[row, word] & space[0, word]
        if except_row >> 6 == word:
            mask &= ~unit(except_row)
        if mask:
            return word * 64 + low(mask)
    return -1


@njit(_nrt=False, inline="always")
def frontier(edge, space, row):
    add_cover(edge, space, row)


@njit(_nrt=False, inline="always")
def protect(edge, space, row):
    space[5, row >> 6] |= unit(row)
    for word in range(8):
        space[4, word] |= edge[row, word]
    space[4, row >> 6] |= unit(row)


@njit(_nrt=False, inline="always")
def available(cols, positions, space, bit, avoid, edge):
    for idx in range(4):
        row = cols[bit, idx]
        if positions[row] < 0 and not marked(space, 2, row) and not marked(space, 4, row):
            if avoid < 0 or (row != avoid and not (edge[row, avoid >> 6] & unit(avoid))):
                return row
    return -1


@njit(_nrt=False)
def repair(cols, tags, where, positions, edge, space, memo, row, packed, double):
    if marked(space, 4, row) or marked(space, 3, row):
        return False
    first = neighbor(edge, space, row, -1)
    if first < 0:
        return False
    other = neighbor(edge, space, row, first) if marked(space, 2, row) else -1
    if other >= 0 and not double:
        return False
    for turn in range(1 + int(other >= 0)):
        bit = where[row, first]
        for idx in range(4):
            via = cols[bit, idx]
            if positions[via] >= 0 or marked(space, 4, via) or marked(space, 3, via):
                continue
            donor = other
            if marked(space, 2, via):
                if not double or other >= 0:
                    continue
                donor = neighbor(edge, space, via, first)
                next_bit = where[via, donor]
                shift = available(cols, positions, space, next_bit, row, edge)
            elif other >= 0:
                next_bit = where[row, other]
                shift = available(cols, positions, space, next_bit, via, edge)
            else:
                shift = -1
            if donor >= 0:
                if shift < 0:
                    continue
                memo[2, memo[3, donor]] = tags[donor, shift]
                protect(edge, space, donor)
                protect(edge, space, shift)
                space[0, donor >> 6] &= ~unit(donor)
            memo[2, packed] = tags[row, via]
            protect(edge, space, row)
            protect(edge, space, via)
            return True
        first, other = other, first
    return False


@njit(_nrt=False, inline="always")
def transfer(cols, tags, where, edge, space, memo, bit, donor, used):
    for idx in range(4):
        via = cols[bit, idx]
        if marked(space, 6, via):
            memo[5, used] = donor
            memo[6, used] = tags[donor, via]
            memo[15, used] = via
            return used + 1
    for idx in range(4):
        via = cols[bit, idx]
        if marked(space, 7, via):
            other = neighbor(edge, space, via, donor)
            if other < 0:
                continue
            next_bit = where[other, via]
            for slot in range(4):
                shift = cols[next_bit, slot]
                if not marked(space, 6, shift):
                    continue
                memo[5, used] = donor
                memo[6, used] = tags[donor, via]
                memo[5, used + 1] = other
                memo[6, used + 1] = tags[other, shift]
                memo[15, used] = via
                memo[15, used + 1] = shift
                return used + 2
    return -1


@njit(_nrt=False)
def spread(cols, tags, where, edge, space, memo, bit, donor, used):
    for idx in range(4):
        via = cols[bit, idx]
        if not marked(space, 8, via):
            continue
        taken = used + 1
        for word in range(8):
            pending = edge[via, word] & space[0, word]
            if word == donor >> 6:
                pending &= ~unit(donor)
            while pending:
                other = word * 64 + low(pending)
                next_bit = where[via, other]
                taken = transfer(cols, tags, where, edge, space, memo, next_bit, other, taken)
                if taken < 0 or taken - used > 5:
                    taken = -1
                    break
                pending &= pending - np.uint64(1)
            if taken < 0:
                break
        if taken > 0:
            memo[5, used] = donor
            memo[6, used] = tags[donor, via]
            memo[15, used] = via
            return taken
    return -1


@njit(_nrt=False)
def emit_lp(output, end, memo, packed, used, added, original):
    denom = used + 1
    for idx in range(packed):
        memo[7, idx] = denom
    if original:
        memo[7, memo[3, added]] += 1
    terms = packed
    for idx in range(used):
        memo[7, memo[3, memo[5, idx]]] -= 1
        label = memo[6, idx]
        dst = packed
        while dst < terms and memo[2, dst] != label:
            dst += 1
        if dst == terms:
            memo[2, dst] = label
            memo[7, dst] = 0
            terms += 1
        memo[7, dst] += 1
    if not original:
        memo[2, terms] = added
        memo[7, terms] = 1
        terms += 1
    output[end] = 33
    end = write(output, end + 1, denom)
    end = write(output, end, terms)
    for idx in range(terms):
        end = write(output, end, memo[2, idx])
        end = write(output, end, memo[7, idx])
    return end


@njit(_nrt=False)
def blockers(cols, tags, where, edge, space, memo, row, blocked, used, deep):
    for word in range(8):
        neighbors = edge[row, word] & (space[0, word] | space[5, word])
        while neighbors:
            donor = word * 64 + low(neighbors)
            bit = where[row, donor]
            neighbors &= neighbors - np.uint64(1)
            if blocked == bit:
                continue
            taken = -1
            if marked(space, 0, donor):
                taken = transfer(cols, tags, where, edge, space, memo, bit, donor, used)
                if taken < 0 and deep:
                    taken = spread(cols, tags, where, edge, space, memo, bit, donor, used)
            if taken >= 0:
                used = taken
            elif blocked < 0:
                blocked = bit
            else:
                return -2, -1
    return blocked, used


@njit(_nrt=False)
def integral(tags, where, edge, space, memo, packed, used, row, via, output, end, grow):
    for idx in range(used):
        donor = memo[5, idx]
        extra = memo[15, idx]
        bit = where[donor, extra]
        if extra == via:
            return end
        if edge[row, extra >> 6] & unit(extra) and where[row, extra] != bit:
            return end
        if via >= 0 and edge[via, extra >> 6] & unit(extra) and where[via, extra] != bit:
            return end
        for prior in range(idx):
            prev = memo[15, prior]
            if memo[5, prior] == donor or prev == extra:
                return end
            if edge[prev, extra >> 6] & unit(extra):
                cross = where[prev, extra]
                if cross != bit and cross != memo[16, prior]:
                    return end
        memo[16, idx] = bit
    for idx in range(used):
        donor = memo[5, idx]
        memo[2, memo[3, donor]] = memo[6, idx]
        if grow:
            protect(edge, space, donor)
            protect(edge, space, memo[15, idx])
            space[0, donor >> 6] &= ~unit(donor)
    memo[2, packed] = row if via < 0 else tags[row, via]
    if grow:
        if via < 0:
            memo[3, row] = packed
            frontier(edge, space, row)
            space[0, row >> 6] |= unit(row)
        else:
            protect(edge, space, row)
            protect(edge, space, via)
        return end + 1
    output[end] = 32
    cursor = write(output, end + 1, packed + 1)
    for idx in range(packed + 1):
        cursor = write(output, cursor, memo[2, idx])
    return cursor


@njit(_nrt=False)
def lift(graph, live, aux, packed, skipped, output, end, grow):
    rows, widths, cols = graph[:3]
    tags, where = graph[-2:]
    states, odd, positions, hits, left = live
    marks, edge, space, memo = aux
    for word in range(8):
        ready = ~(marks[word] | space[4, word])
        space[6, word] = ready & ~space[2, word]
        space[7, word] = ready & ~space[3, word]
        space[8, word] = ready
    for idx in range(skipped):
        row = memo[4, idx]
        blocked, used = blockers(cols, tags, where, edge, space, memo, row, -1, 0, not grow)
        if blocked == -1:
            if used <= 5:
                cursor = integral(tags, where, edge, space, memo, packed, used, row, -1, output, end, grow)
                if cursor > end:
                    if grow:
                        memo[4, idx] = memo[4, skipped - 1]
                    return cursor
            if not grow:
                return emit_lp(output, end, memo, packed, used, row, False)
        if blocked >= 0:
            for slot in range(4):
                via = cols[blocked, slot]
                if positions[via] >= 0 or marked(space, 5, via):
                    continue
                check, taken = blockers(cols, tags, where, edge, space, memo, via, blocked, used, not grow)
                if taken >= 0:
                    if taken <= 5:
                        cursor = integral(tags, where, edge, space, memo, packed, taken, row, via, output, end, grow)
                        if cursor > end:
                            if grow:
                                memo[4, idx] = memo[4, skipped - 1]
                            return cursor
                    if not grow:
                        return emit_lp(output, end, memo, packed, taken, tags[row, via], False)
    if grow:
        return end
    for idx in range(packed):
        row = memo[2, idx]
        if row >= len(rows):
            continue
        used = 0
        for offset in range(widths[row]):
            bit = rows[row, offset]
            if states[bit] == 0:
                prior = used
                used = transfer(cols, tags, where, edge, space, memo, bit, row, used)
                if used < 0:
                    used = spread(cols, tags, where, edge, space, memo, bit, row, prior)
                if used < 0:
                    break
        if used >= 0:
            return emit_lp(output, end, memo, packed, used, row, True)
    return end


@njit(_nrt=False)
def pack(graph, live, aux, count, budget, output, end):
    cols, tags = graph[2], graph[-2]
    odd, positions = live[1:3]
    marks, edge, space, memo = aux
    for word in range(8):
        space[0, word] = np.uint64(0)
        space[1, word] = np.uint64(0)
        space[2, word] = np.uint64(0)
        space[3, word] = np.uint64(0)
        space[4, word] = np.uint64(0)
        space[5, word] = np.uint64(0)
    bins = np.uint64(0)
    for idx in range(count):
        row = odd[idx]
        bins += unit(min(7, memo[0, row]) * 8)
    bins *= np.uint64(0x0101010101010101)
    for idx in range(count):
        row = odd[idx]
        shift = min(7, memo[0, row]) * 8
        bins -= unit(shift)
        memo[1, (bins >> np.uint64(shift)) & np.uint64(255)] = row
    packed = 0
    skipped = 0
    for idx in range(count):
        row = memo[1, idx]
        if not marked(space, 1, row):
            frontier(edge, space, row)
            space[0, row >> 6] |= unit(row)
            memo[2, packed] = row
            memo[3, row] = packed
            packed += 1
            if packed > budget:
                break
        else:
            memo[4, skipped] = row
            skipped += 1
    if packed <= budget:
        failed = 0
        for idx in range(skipped):
            row = memo[4, idx]
            if repair(cols, tags, graph[-1], positions, edge, space, memo, row, packed, packed >= budget - 2):
                packed += 1
                if packed > budget:
                    break
            else:
                memo[4, failed] = row
                failed += 1
        skipped = failed
    if packed > budget:
        output[end] = 32
        cursor = write(output, end + 1, packed)
        for idx in range(packed):
            cursor = write(output, cursor, memo[2, idx])
        return cursor
    if packed == budget - 1:
        cursor = lift(graph, live, aux, packed, skipped, output, end, True)
        if cursor > end:
            packed += 1
            skipped -= 1
    if packed == budget:
        return lift(graph, live, aux, packed, skipped, output, end, False)
    return end


@njit(_nrt=False)
def choose(graph, live, aux, count, budget, pairs):
    rows, widths, cols = graph[:3]
    states, odd, positions, hits, left = live
    marks, edge, space, memo = aux
    gap = budget - count
    binary = gap <= 0 or (pairs > 3 and gap <= 2)
    if binary and pairs > 0:
        score = -1000000
        choice = -1
        for idx in range(count):
            row = odd[idx]
            if memo[0, row] == 0:
                continue
            for word in range(row >> 6, 8):
                shared = edge[row, word] & marks[word]
                while shared:
                    other = word * 64 + low(shared)
                    shared &= shared - np.uint64(1)
                    if other < row:
                        continue
                    bit = graph[-1][row, other]
                    value = 0
                    for slot in range(4):
                        adj = cols[bit, slot]
                        if positions[adj] >= 0:
                            value += 20 + memo[0, adj]
                        else:
                            value -= degree(edge, marks, adj)
                    if value > score:
                        score = value
                        choice = bit
        if choice >= 0:
            return len(rows) + choice
    best = 1 << 30
    winner = -1
    for idx in range(count):
        row = odd[idx]
        cost = 0
        for offset in range(widths[row]):
            bit = rows[row, offset]
            if states[bit]:
                continue
            odd_hits = 0
            change = 0
            for slot in range(4):
                adj = cols[bit, slot]
                if positions[adj] >= 0:
                    odd_hits += 1
                    change -= memo[0, adj]
                else:
                    change += degree(edge, marks, adj)
            change += (odd_hits * (odd_hits - 1)) // 2 - odd_hits * (4 - odd_hits)
            value = max(10, 100 + 25 * change + 13 * change * change // 5)
            for hit in range(odd_hits - 1):
                value = value * 11 // 4
            cost += value
            if cost >= best:
                break
        if cost < best:
            best = cost
            winner = row
    return winner


@njit(_nrt=False)
def decide(graph, live, aux, count, budget, output, end):
    odd, left = live[1], live[4]
    marks, edge, space, memo = aux
    pairs = 0
    for idx in range(count):
        row = odd[idx]
        if left[row] == 0:
            return end, row
        deg = degree(edge, marks, row)
        memo[0, row] = deg
        pairs += deg
    pairs //= 2
    if count >= budget and count < 256:
        cursor = pack(graph, live, aux, count, budget, output, end)
        if cursor > end:
            return cursor, -1
    return end, choose(graph, live, aux, count, budget, pairs)
