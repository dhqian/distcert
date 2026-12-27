"""Shared tables and the base proof kernel of the general search.

orbit_order splits a qubit order into symmetry orbits, and peel and weighted_order compute qubit orders orbit by
orbit. prepare builds the data of a proof: the checks sorted by qubit priority, the leading qubit of every stabilizer,
the orbits, the syndrome hashes and their filter for short-tail completion, root costs and bridge tables. mask_tables
builds the bit masks of check overlaps, in a preallocated buffer (MaskStorage) when possible. expand walks the tree
of one level and can be resumed in chunks: nodes are closed by a lightening stabilizer (CLOSE_STAB), short-tail
completion (CLOSE_TAIL) or a packing or fractional packing of odd checks (CLOSE_PACK, CLOSE_LP), and otherwise branch
on qubits (SPLIT_QUBIT) or on an odd check (SPLIT_CHECK). varint, sequence and write encode varints.
"""

import weakref
import numpy as np
from numba.extending import register_jitable
from numba import njit
from .witness_algebra import bit, ctz, popcount
from .mask_choices import rotate, preview, thin
from .perimeter import finish, narrow_pack
from .mixed import combine, forecast


def varint(value):
    value = int(value)
    result = bytearray()
    while value > 127:
        result.append((value & 127) | 128)
        value >>= 7
    result.append(value)
    return result


@njit(cache=True, no_cfunc_wrapper=True)
def sequence(values):
    result = np.empty(5 * len(values), np.uint8)
    pos = 0
    for idx in range(len(values)):
        pos = write(result, pos, values[idx])
    return result[:pos]


@njit(cache=True, no_cfunc_wrapper=True, _nrt=False, forceinline=True)
def write(buf, offset, value):
    if value < 16384:
        buf[offset] = value | (128 * (value >= 128))
        buf[offset + 1] = value >> 7
        return offset + 1 + int(value >= 128)
    while value >= 128:
        buf[offset] = value | 128
        offset += 1
        value >>= 7
    buf[offset] = value
    return offset + 1


@njit(cache=True, no_cfunc_wrapper=True)
def orbit_order(order, syms):
    size = len(order)
    orbit = np.full(size, -1, np.int32)
    roots = np.empty(size, np.int32)
    todo = np.empty(size, np.int32)
    count = 0
    for col in order:
        if orbit[col] >= 0:
            continue
        orbit[col] = count
        roots[count] = col
        todo[0] = col
        head = 0
        tail = 1
        while head < tail:
            current = todo[head]
            head += 1
            for idx in range(len(syms)):
                other = syms[idx, current]
                if orbit[other] == -1:
                    orbit[other] = count
                    todo[tail] = other
                    tail += 1
        count += 1
    return roots[:count], orbit


@njit(cache=True, no_cfunc_wrapper=True)
def peel(rows, cols, syms, first):
    size = len(cols)
    identity = np.arange(size, dtype=np.int32)
    roots, orbit = orbit_order(identity, syms)
    if len(roots) < 6 and cols[:, 0].max() == cols[:, 0].min():
        return identity
    live = rows[:, 0].copy()
    head = np.full(len(roots), -1, np.int32)
    link = np.empty(size, np.int32)
    mass = np.zeros(len(roots), np.int32)
    cost = np.zeros(len(roots), np.float64)
    degree = cols[:, 0]
    regular = 1 < degree.min() and (degree.max() <= degree.min() + 2 or rows.shape[1] <= 8)
    if regular and degree.min() != degree.max():
        seen = np.full(len(rows), -1, np.int32)
        for row in range(len(rows)):
            for pos in range(1, rows[row, 0] + 1):
                col = rows[row, pos]
                for idx in range(1, cols[col, 0] + 1):
                    other = cols[col, idx]
                    if other != row:
                        if seen[other] == row:
                            regular = False
                        seen[other] = row
    flat = degree.max() == degree.min()
    for col in range(size - 1, -1, -1):
        slot = orbit[col]
        link[col] = head[slot]
        head[slot] = col
        mass[slot] += 1
        for idx in range(1, cols[col, 0] + 1):
            cost[slot] += 1.0 / live[cols[col, idx]]
        if regular and not flat:
            cost[slot] -= cols[col, 0] / 6.0
    for idx in range(len(roots)):
        cost[idx] /= mass[idx]
        if len(roots) < 6:
            cost[idx] -= 4.0 * mass[idx] / size
    pos = 0
    order = np.empty(size, np.int32)
    for turn in range(len(roots)):
        slot = orbit[first] if turn == 0 and first >= 0 else np.argmax(cost)
        cost[slot] = -1e20
        col = head[slot]
        while col >= 0:
            order[pos] = col
            pos += 1
            for idx in range(1, cols[col, 0] + 1):
                row = cols[col, idx]
                length = live[row]
                live[row] -= 1
                if length > 1:
                    change = 1.0 / (length * (length - 1))
                    for offset in range(1, rows[row, 0] + 1):
                        other = orbit[rows[row, offset]]
                        cost[other] += change / mass[other]
            col = link[col]
    return order


@njit(cache=True, no_cfunc_wrapper=True)
def weighted_order(rows, cols, syms, scale, flatten):
    size = len(cols)
    roots, orbit = orbit_order(np.arange(size, dtype=np.int32), syms)
    weights = np.zeros(len(rows))
    values = 2.0 ** (-scale * cols[:, 0])
    shares = np.sqrt(values) if flatten else values
    cost = np.zeros(len(roots))
    head = np.full(len(roots), -1, np.int32)
    link = np.empty(size, np.int32)
    order = np.empty(size, np.int32)
    for col in range(size - 1, -1, -1):
        slot = orbit[col]
        link[col] = head[slot]
        head[slot] = col
        for idx in range(1, cols[col, 0] + 1):
            weights[cols[col, idx]] += values[col]
    for col in range(size):
        merit = (0.30 if flatten else 0.16) * cols[col, 0]
        for idx in range(1, cols[col, 0] + 1):
            share = values[col] / weights[cols[col, idx]]
            merit += np.sqrt(share) if flatten else share
        cost[orbit[col]] += merit
    pos = 0
    for turn in range(len(roots)):
        slot = np.argmax(cost)
        cost[slot] = -1.0e25
        col = head[slot]
        while col >= 0:
            order[pos] = col
            pos += 1
            for idx in range(1, cols[col, 0] + 1):
                row = cols[col, idx]
                prev = weights[row]
                weights[row] -= values[col]
                if weights[row] > 1.0e-9:
                    change = 1.0 / weights[row] - 1.0 / prev
                    if flatten:
                        change = 1.0 / np.sqrt(weights[row]) - 1.0 / np.sqrt(prev)
                    for step in range(1, rows[row, 0] + 1):
                        other = rows[row, step]
                        cost[orbit[other]] += change * shares[other]
            col = link[col]
    return order


@njit(cache=True, no_cfunc_wrapper=True)
def adjacent_costs(rows, cols, stabcols, orbit, costs):
    prices = 2.0 ** (-0.85 * cols[:, 0] + 0.1 * stabcols[:, 0])
    mass = np.zeros(len(rows))
    for col in range(len(cols)):
        for pos in range(1, cols[col, 0] + 1):
            mass[cols[col, pos]] += prices[col]
    mean = mass.mean()
    costs[:] = 0
    for col in range(len(cols)):
        ratio = 1.0
        for pos in range(1, cols[col, 0] + 1):
            ratio *= mass[cols[col, pos]] / mean
        value = max(1, min(1000000, round(10000 * prices[col] * np.sqrt(np.sqrt(ratio)))))
        for pos in range(1, cols[col, 0] + 1):
            costs[orbit[col], cols[col, pos]] += value
    for idx in range(len(costs) - 2, -1, -1):
        for row in range(len(rows)):
            costs[idx, row] += costs[idx + 1, row]


@register_jitable(cache=True, no_cfunc_wrapper=True)
def sort_rows(rows, priority):
    result = rows.copy()
    for row in range(len(rows)):
        for pos in range(2, rows[row, 0] + 1):
            col = rows[row, pos]
            where = pos
            while where > 1 and priority[result[row, where - 1]] > priority[col]:
                result[row, where] = result[row, where - 1]
                where -= 1
            result[row, where] = col
    return result


class MaskStorage:
    def __init__(self):
        self.buffer = np.empty(0, np.uint32)
        self.owner = None

    def reserve(self, words=16 << 20):
        self.buffer = np.empty(words, np.uint32)
        self.buffer.fill(0)
        self.owner = None
        self.dirty = 0

    def acquire(self, count, clear=None):
        if count > len(self.buffer) or count == 0:
            return None
        base = self.owner() if self.owner is not None else None
        if base is None:
            base = np.frombuffer(memoryview(self.buffer), np.uint32)
            self.owner = weakref.ref(base)
            self.used = 0
        start = self.used
        end = start + count
        if end > len(base):
            return None
        self.used = end
        if start < self.dirty:
            stop = end if clear is None else start + clear
            base[start : min(stop, self.dirty)].fill(0)
        self.dirty = max(self.dirty, end)
        return base[start:end]


mask_storage = MaskStorage()


def mask_tables(rows, cols, orbit, roots):
    height = len(rows)
    count = len(roots)
    block = mask_storage.acquire(height * (height + count), height * height)
    if block is None:
        return allocate_masks(rows, cols, orbit, count)
    joint = block[: height * height].reshape(height, height)
    suffix = block[height * height :].reshape(count, height)
    edge, multiple = fill_masks(rows, cols, orbit, joint, suffix)
    return joint, edge, suffix, multiple


@njit(cache=True, no_cfunc_wrapper=True)
def allocate_masks(rows, cols, orbit, count):
    joint = np.zeros((len(rows), len(rows)), np.uint32)
    suffix = np.empty((count, len(rows)), np.uint32)
    edge, multiple = fill_masks(rows, cols, orbit, joint, suffix)
    return joint, edge, suffix, multiple


@njit(cache=True, no_cfunc_wrapper=True)
def column_lists(orbit, count):
    heads = np.full(count, -1, np.int32)
    links = np.empty(len(orbit), np.int32)
    for col in range(len(orbit) - 1, -1, -1):
        group = orbit[col]
        links[col] = heads[group]
        heads[group] = col
    return heads, links


@njit(cache=True, no_cfunc_wrapper=True)
def fill_masks(rows, cols, orbit, joint, suffix):
    edge = np.zeros_like(cols, dtype=np.uint32)
    multiple = False
    for row in range(len(rows)):
        for pos in range(1, rows[row, 0] + 1):
            col = rows[row, pos]
            mask = np.uint32(1) << (pos - 1)
            for idx in range(1, cols[col, 0] + 1):
                other = cols[col, idx]
                if other == row:
                    edge[col, idx] = mask
                else:
                    multiple |= joint[row, other] != 0
                    joint[row, other] |= mask
    heads, links = column_lists(orbit, len(suffix))
    active = np.zeros(len(rows), np.uint32)
    for group in range(len(suffix) - 1, -1, -1):
        col = heads[group]
        while col >= 0:
            for pos in range(1, cols[col, 0] + 1):
                active[cols[col, pos]] |= edge[col, pos]
            col = links[col]
        for row in range(len(rows)):
            suffix[group, row] = active[row]
    return edge, multiple


@njit(cache=True, no_cfunc_wrapper=True, _nrt=False, forceinline=True)
def flip_mask(col, cols, edge, taken):
    for idx in range(1, cols[col, 0] + 1):
        taken[cols[col, idx]] ^= edge[col, idx]


def prepare(rows, cols, stabs, order, syms, entropy):
    roots, orbit = orbit_order(order, syms)
    shape = len(roots), len(rows)
    block = mask_storage.acquire(len(roots) * len(rows), 0)
    costs = np.empty(shape, np.int32) if block is None else block.view(np.int32).reshape(shape)
    return fill_data(rows, cols, stabs, order, roots, orbit, entropy, costs)


@njit(cache=True, no_cfunc_wrapper=True)
def fill_data(rows, cols, stabs, order, roots, orbit, entropy, costs):
    priority = np.empty(len(order), np.int32)
    for pos in range(len(order)):
        priority[order[pos]] = pos
    rows = sort_rows(rows, priority)
    leaders = np.zeros(len(stabs), np.int32)
    for row in range(len(stabs)):
        for pos in range(1, stabs[row, 0] + 1):
            col = stabs[row, pos]
            if pos == 1 or priority[col] < priority[leaders[row]]:
                leaders[row] = col
    heads, links = column_lists(orbit, len(roots))
    active = np.zeros(len(rows), np.int32)
    for group in range(len(roots) - 1, -1, -1):
        col = heads[group]
        while col >= 0:
            price = 64 >> min(cols[col, 0], 5)
            for pos in range(1, cols[col, 0] + 1):
                active[cols[col, pos]] += price
            col = links[col]
        for row in range(len(rows)):
            costs[group, row] = active[row]
    hashes = np.zeros(len(order), np.int32)
    filt = np.zeros(65536, np.uint8)
    for col in range(len(cols)):
        value = np.uint64(0)
        for pos in range(1, cols[col, 0] + 1):
            row = cols[col, pos]
            value ^= entropy[row]
        hashes[col] = np.int32(value & np.uint64(65535))
        filt[hashes[col]] = 1
    bridge, eligible = bridges(cols, rows)
    return rows, leaders, roots, orbit, hashes, filt, costs, bridge, eligible


@register_jitable(cache=True, no_cfunc_wrapper=True)
def bridges(cols, rows):
    eligible = np.zeros(len(cols), np.uint64)
    if cols.shape[1] > 11 or cols[:, 0].min() < 3 or len(cols) * len(rows) > 3000000:
        return np.empty((0, 0), np.uint16), eligible
    bridge = np.zeros((len(cols), len(rows)), np.uint16)
    for col in range(len(cols)):
        for pos in range(1, cols[col, 0] + 1):
            row = cols[col, pos]
            mask = bit(pos - 1)
            bridge[col, row] |= 32768
            if not (eligible[col] & bridge[col, row]):
                eligible[col] |= mask
            for idx in range(1, rows[row, 0] + 1):
                other = rows[row, idx]
                if other == col:
                    continue
                for item in range(1, cols[other, 0] + 1):
                    bridge[col, cols[other, item]] |= mask
    return bridge, eligible


@njit(cache=True, no_cfunc_wrapper=True, _nrt=False, forceinline=True)
def quick(qubit, cols, location, bridge, eligible, stored, depth, used, budget, buf, offset):
    if used + cols[qubit, 0] <= budget + 1:
        return offset
    new = eligible[qubit]
    overlaps = 0
    for pos in range(1, cols[qubit, 0] + 1):
        if location[cols[qubit, pos]] >= 0:
            overlaps += 1
            new &= ~bit(pos - 1)
    if overlaps != 1:
        return offset
    for idx in range(used):
        new &= ~np.uint64(bridge[qubit, stored[depth, idx]])
    if used + np.int64(popcount(new)) <= budget:
        return offset
    buf[offset] = 32
    offset = write(buf, offset + 1, budget + 1)
    for idx in range(used):
        offset = write(buf, offset, stored[depth, idx])
    for idx in range(used, budget + 1):
        offset = write(buf, offset, cols[qubit, ctz(new) + 1])
        new &= new - np.uint64(1)
    return offset


@register_jitable(cache=True, no_cfunc_wrapper=True)
def repair(qubit, cols, location, bridge, eligible, stored, depth, budget, buf, offset, pack):
    # Called only in the child that includes the last qubit of the chain. There no qubit shared by two packed
    # checks is free any more, so the stored packing can be reused.
    fresh = eligible[qubit]
    for idx in range(1, cols[qubit, 0] + 1):
        if location[cols[qubit, idx]] >= 0:
            fresh &= ~bit(idx - 1)
    if not fresh:
        return offset
    kept = 0
    for idx in range(budget + 2):
        row = stored[depth, idx]
        mask = bridge[qubit, row]
        if mask & 32768:
            continue
        fresh &= ~np.uint64(mask)
        if not fresh:
            return offset
        pack[kept] = row
        kept += 1
    if kept + popcount(fresh) <= budget:
        return offset
    buf[offset] = 32
    offset = write(buf, offset + 1, budget + 1)
    for idx in range(kept):
        offset = write(buf, offset, pack[idx])
    for idx in range(kept, budget + 1):
        offset = write(buf, offset, cols[qubit, ctz(fresh) + 1])
        fresh &= fresh - np.uint64(1)
    return offset


@njit(cache=True, no_cfunc_wrapper=True, _nrt=False, forceinline=True)
def toggle(qubit, cols, active, location, number):
    for idx in range(1, cols[qubit, 0] + 1):
        row = cols[qubit, idx]
        loc = location[row]
        if loc == -1:
            active[number] = row
            location[row] = number
            number += 1
        else:
            number -= 1
            moved = active[number]
            active[loc] = moved
            location[moved] = loc
            location[row] = -1
    return number


@register_jitable(cache=True, no_cfunc_wrapper=True)
def in_span(path, weight, echelon, marked, rev):
    return span_work(path, weight, echelon, marked, rev, np.empty(echelon.shape[1], np.uint64))


@register_jitable(cache=True, no_cfunc_wrapper=True)
def span_work(path, weight, echelon, marked, rev, vec):
    width = echelon.shape[1]
    for idx in range(width):
        vec[idx] = np.uint64(0)
    for pos in range(weight):
        col = rev[path[pos]]
        vec[col >> 6] |= bit(col)
    for start in range(width):
        while vec[start]:
            pivot = 64 * start + np.int64(ctz(vec[start]))
            if not marked[pivot]:
                return False
            for idx in range(start, width):
                vec[idx] ^= echelon[pivot, idx]
    return True


@njit(cache=True, no_cfunc_wrapper=True, _nrt=False, forceinline=True)
def terminal(qubit, cols, active, count, location, rows, hashes, filt, syndrome, budget):
    if not syndrome or filt[syndrome]:
        return -1
    picked = -1
    for pos in range(1, cols[qubit, 0] + 1):
        row = cols[qubit, pos]
        if location[row] < 0:
            picked = row
            break
    if picked < 0:
        for idx in range(count):
            row = active[idx]
            touched = False
            for pos in range(1, cols[qubit, 0] + 1):
                if cols[qubit, pos] == row:
                    touched = True
                    break
            if not touched:
                picked = row
                break
    if picked >= 0 and budget == 2:
        for pos in range(1, rows[picked, 0] + 1):
            col = rows[picked, pos]
            if col != qubit and filt[syndrome ^ hashes[col]]:
                return -1
    return picked


@njit(cache=True, no_cfunc_wrapper=True)
def proximity(rows, cols, shared):
    pairs = np.zeros_like(shared, dtype=np.int16)
    for row in range(len(rows)):
        for pos in range(1, rows[row, 0] + 1):
            col = rows[row, pos]
            for first in range(1, cols[col, 0] + 1):
                near = cols[col, first]
                if near == row:
                    continue
                for idx in range(1, rows[near, 0] + 1):
                    other = rows[near, idx]
                    if col == other:
                        continue
                    for second in range(1, cols[other, 0] + 1):
                        pairs[row, cols[other, second]] += 1
        pairs[row, row] = 0
    return pairs


@njit(cache=True, no_cfunc_wrapper=True)
def reach(rows, cols):
    pairs = np.zeros((len(rows), len(rows)), np.int16)
    for row in range(len(rows)):
        for pos in range(1, rows[row, 0] + 1):
            col = rows[row, pos]
            for first in range(1, cols[col, 0] + 1):
                near = cols[col, first]
                if near == row:
                    continue
                for idx in range(1, rows[near, 0] + 1):
                    other = rows[near, idx]
                    if col == other:
                        continue
                    for second in range(1, cols[other, 0] + 1):
                        pairs[row, cols[other, second]] |= 1 << (pos - 1)
        pairs[row, row] = 0
    return pairs


@njit(cache=True, no_cfunc_wrapper=True)
def prices(rows, cols, level):
    prices = np.zeros((len(rows), 1 << (rows.shape[1] - 1)), np.int32)
    low = cols[:, 0].min()
    for row in range(len(rows)):
        for pos in range(1, rows[row, 0] + 1):
            col = rows[row, pos]
            delta = min(4, cols[col, 0] - low)
            price = 16
            for step in range(delta):
                price = max(1, (price * (8 - level) + 4) // 8)
            for mask in range(1 << (pos - 1)):
                prices[row, mask + (1 << (pos - 1))] = prices[row, mask] + price
    return prices


@njit(inline="always", cache=True)
def rank_row(active, count, avail, joint, costs, pairs, discount, settings):
    best = 2147483647
    winner = -1
    direct = (settings // 100 % 100 - 50) * 2
    second = (settings % 100 - 50) * 2
    for idx in range(count):
        row = active[idx]
        contact = np.uint32(0)
        reachable = np.uint32(0)
        free = avail[row] & ~discount[row]
        for pos in range(count):
            other = active[pos]
            contact |= joint[row, other]
            reachable |= np.uint32(pairs[row, other])
        score = costs[row, free] + direct * popcount(contact & free) + second * popcount(reachable & free)
        if score < best:
            best = score
            winner = row
    return winner


@register_jitable(cache=True, no_cfunc_wrapper=True)
def greedy(active, count, budget, stored, depth, branch, limit, rows, joint, avail, method):
    selected = np.uint64(0)
    used = 0
    for pos in range(count):
        idx = count - 1 - pos if method == 3 else pos
        row = active[idx]
        free = avail[row]
        for prev in range(used):
            if free & joint[row, stored[depth, prev]]:
                break
        else:
            stored[depth, used] = row
            used += 1
            if used > budget:
                return 0
            selected |= bit(idx)
        if method == 1 and used + count - pos <= budget + 1:
            return -2
    size = 0
    todo = (bit(count) - np.uint64(1)) ^ selected
    while used <= budget:
        best = 128
        drop = 0
        extra = np.uint64(0)
        field = todo
        while field:
            idx = ctz(field)
            row = active[idx]
            overlap = np.uint64(0)
            for prev in range(used):
                overlap |= np.uint64(joint[row, stored[depth, prev]])
            overlap &= np.uint64(avail[row])
            score = popcount(overlap)
            if score < best:
                best = score
                drop = np.int64(idx)
                extra = overlap
                if score == 1:
                    break
            field &= field - np.uint64(1)
        row = active[drop]
        stored[depth, used] = row
        todo ^= bit(drop)
        used += 1
        while extra:
            col = rows[row, ctz(extra) + 1]
            for pos in range(size):
                if branch[depth, pos] == col:
                    break
            else:
                if size >= limit:
                    return -1
                branch[depth, size] = col
                size += 1
            extra &= extra - np.uint64(1)
    return size


@register_jitable(cache=True, no_cfunc_wrapper=True)
def fractional(active, count, budget, stored, depth, branch, limit, rows, joint, avail, temp):
    need = budget * 2 + 1
    used = 0
    pending = bit(count) - np.uint64(1)
    width = 0
    while used < need:
        scan = pending
        best = limit
        candidate = -1
        cover = np.uint64(0)
        while scan:
            idx = np.int64(ctz(scan))
            scan &= scan - np.uint64(1)
            row = active[idx]
            touched = np.uint64(0)
            extra = np.uint64(0)
            for pos in range(used):
                overlap = np.uint64(joint[row, temp[pos]])
                extra |= touched & overlap
                touched |= overlap
            extra &= np.uint64(avail[row])
            if not extra:
                temp[used] = row
                used += 1
                pending ^= bit(idx)
                if used == need:
                    break
            elif popcount(extra) < best:
                best = popcount(extra)
                cover = extra
                candidate = idx
        if used == need:
            break
        if candidate < 0:
            return limit
        row = active[candidate]
        pending ^= bit(candidate)
        touched = np.uint64(0)
        for pos in range(used):
            overlap = np.uint64(joint[row, temp[pos]])
            cover |= touched & overlap
            touched |= overlap
        cover &= np.uint64(avail[row])
        while cover:
            col = rows[row, ctz(cover) + 1]
            for pos in range(width):
                if temp[64 + pos] == col:
                    break
            else:
                temp[64 + width] = col
                width += 1
                if width >= limit:
                    return limit
            cover &= cover - np.uint64(1)
        temp[used] = row
        used += 1
    for pos in range(need):
        stored[depth, pos] = temp[pos]
    for pos in range(width):
        branch[depth, pos] = temp[64 + pos]
    return width


@njit(cache=True, no_cfunc_wrapper=True, _nrt=False, forceinline=True)
def emit_pack(buf, offset, stored, depth, budget, halves):
    if halves > 0:
        units = budget - (halves - 1) // 2
        buf[offset] = 33
        buf[offset + 1] = 2
        offset = write(buf, offset + 2, units + halves)
        for pos in range(units + halves):
            offset = write(buf, offset, stored[depth, pos])
            buf[offset] = 1 + (pos < units)
            offset += 1
    else:
        buf[offset] = 32
        offset = write(buf, offset + 1, budget + 1)
        for pos in range(budget + 1):
            offset = write(buf, offset, stored[depth, pos])
    return offset


@register_jitable(cache=True, no_cfunc_wrapper=True)
def prune(active, count, budget, stored, depth, branch, graph, limit, rows, joint, avail):
    covered_rows = np.uint64(0)
    for idx in range(count):
        row = active[idx]
        free = avail[row]
        links = np.uint64(0)
        for prev in range(idx):
            if joint[row, active[prev]] & free:
                links |= bit(prev)
                graph[prev] |= bit(idx)
        graph[idx] = links
        if links:
            covered_rows |= links | bit(idx)
    remaining = bit(count) - np.uint64(1)
    for turn in range(count - budget - 1):
        if not covered_rows:
            break
        worst = 0
        drop = 0
        field = covered_rows
        while field:
            idx = np.int64(ctz(field))
            degree = popcount(graph[idx] & remaining)
            if degree > worst:
                worst = degree
                drop = idx
            field &= field - np.uint64(1)
        if not worst:
            covered_rows = np.uint64(0)
            break
        covered_rows ^= bit(drop)
        remaining ^= bit(drop)
    size = 0
    for used in range(budget + 1):
        idx = ctz(remaining)
        row = active[idx]
        stored[depth, used] = row
        remaining &= remaining - np.uint64(1)
        field = graph[idx] & remaining
        if not field:
            continue
        covered = np.uint64(0)
        while field:
            covered |= np.uint64(joint[row, active[ctz(field)]])
            field &= field - np.uint64(1)
        covered &= np.uint64(avail[row])
        while covered:
            col = rows[row, ctz(covered) + 1]
            for pos in range(size):
                if branch[depth, pos] == col:
                    break
            else:
                if size >= limit:
                    return -1
                branch[depth, size] = col
                size += 1
            covered &= covered - np.uint64(1)
    return size


@njit(inline="always", cache=True)
def masked_row(active, count, avail, joint, costs, root, bonus, style, pairs, discount, guard):
    winner = -1
    best = 2147483647
    for idx in range(count):
        row = active[idx]
        cost = 2 * costs[root, row]
        if guard:
            cost = popcount(np.uint64(avail[row] & ~discount[row])) * 16
        if style or bonus:
            nearby = 0
            degree = 0
            for prev in range(count):
                other = active[prev]
                degree += (joint[row, other] & avail[row]) != 0
                if style:
                    nearby += pairs[row, other]
            if style:
                cost += (style // 10 - 5) * 8 * degree + (style % 10 - 5) * nearby
            else:
                cost += 2 * bonus * degree
        if cost < best:
            winner = row
            best = cost
    return winner


@njit(inline="always", cache=True)
def scratch_pack(active, count, split, joint, avail, stored, depth):
    used = 0
    for idx in range(count):
        row = active[idx]
        if row == split:
            continue
        free = avail[row]
        ok = True
        for prev in range(used):
            if joint[row, stored[depth, prev]] & free:
                ok = False
                break
        if ok:
            stored[depth, used] = row
            used += 1
    return used


def stack(size, checks, stabilizers, target):
    return (
        np.zeros(3, np.int32),
        np.zeros(size, np.int32),
        np.zeros(size, np.int32),
        np.zeros(stabilizers, np.int32),
        np.empty(checks, np.int32),
        np.full(checks, -1, np.int32),
        np.empty(target + 2, np.int32),
        np.empty(target + 2, np.int32),
        np.zeros(target + 2, np.int32),
        np.empty(max(96, target + 2, checks), np.int32),
        np.empty((target + 2, max(checks, target + 2)), np.int32),
        np.zeros(target + 2, np.int32),
        np.empty((target + 2, 32), np.int32),
        np.empty(max(128, (size + 63) // 64), np.uint64),
        np.zeros(checks, np.uint32),
        np.zeros(target + 2, np.uint64),
        np.zeros(checks, np.uint32),
    )


@njit(cache=True, no_cfunc_wrapper=True)
def triples(target, buf, data, cols, stabs, stabcols, span, tables, state, quota, mode):
    return expand(target, buf, data, cols, stabs, stabcols, span, tables, state, quota, mode, True)


@njit(cache=True, no_cfunc_wrapper=True)
def expand(target, buf, data, cols, stabs, stabcols, span, tables, state, quota, mode, triple=False):
    rows, leaders, roots, orbit, hashes, filt, costs, bridge, eligible = data
    (
        meta,
        blocked,
        kill,
        hits,
        active,
        location,
        path,
        split,
        ptr,
        pack,
        stored,
        packed,
        branch,
        graph,
        taken,
        pending,
        discount,
    ) = state
    joint, edge, suffix, pairs, refs, tools, shells = tables
    work = tools[1]
    ahead = mode // 10000000000
    model = ahead // 100
    ahead %= 100
    capacity = len(cols) if model else 0
    scratch = (np.empty(capacity, np.uint64), np.empty(capacity, np.int32), np.empty(64, np.uint64))
    method = mode // 1000000000 % 10
    use_words = method >= 5 or ahead > 0
    mode %= 1000000000
    style = mode // 10000000
    mode %= 10000000
    masked = len(edge) > 0 and mode >= 1000000
    if mode >= 1000000:
        mode -= 1000000
    guard = mode // 100000
    if guard > 0:
        mode %= 100000
    limit = mode // 1000
    mode = -(mode % 1000) if mode >= 1000 else mode
    exact = mode <= -200
    if exact:
        mode += 200
    fast = masked and len(bridge) > 0 and mode <= -100
    if mode <= -100:
        mode += 100
    if triple:
        mode = 0
        masked = True
        guard = 1
        method = 2
        style = 0
        limit = 12
    depth, count, syndrome = meta[0], np.int64(meta[1]), meta[2]
    offset = 0
    while offset < len(buf) - 64 - 12 * target and quota > 0:
        qubit = -1
        root = ptr[0] - 1
        if depth == 0:
            if ptr[0] == len(roots):
                buf[offset] = 2
                return offset + 1, 1
            root = ptr[0]
            qubit = roots[root]
            ptr[0] += 1
            if masked:
                for idx in range(len(taken)):
                    taken[idx] = suffix[root, idx]
            if use_words:
                work[0, :] = np.uint64(0)
                for col in range(len(orbit)):
                    if orbit[col] >= root:
                        work[0, col >> 6] |= bit(col)
        else:
            row = split[depth]
            if row < 0:
                if ptr[depth] < -row:
                    qubit = branch[depth, ptr[depth]]
                    ptr[depth] += 1
                    buf[offset] = 18
                    offset = write(buf, offset + 1, qubit)
                else:
                    offset = emit_pack(buf, offset, stored, depth, target - depth, -packed[depth])
                    for pos in range(-row):
                        blocked[branch[depth, pos]] = 0
                        if masked:
                            flip_mask(branch[depth, pos], cols, edge, taken)
                        if use_words:
                            col = branch[depth, pos]
                            work[0, col >> 6] ^= bit(col)
            elif masked:
                if pending[depth]:
                    qubit = rows[row, ctz(pending[depth]) + 1]
                    pending[depth] &= pending[depth] - np.uint64(1)
                else:
                    restore = np.uint64(ptr[depth])
                    while restore:
                        col = rows[row, ctz(restore) + 1]
                        flip_mask(col, cols, edge, taken)
                        if use_words:
                            work[0, col >> 6] ^= bit(col)
                        restore &= restore - np.uint64(1)
            else:
                while ptr[depth] < rows[row, 0]:
                    ptr[depth] += 1
                    col = rows[row, ptr[depth]]
                    if not blocked[col] and orbit[col] >= root:
                        qubit = col
                        break
                if qubit == -1:
                    for pos in range(1, rows[row, 0] + 1):
                        col = rows[row, pos]
                        if blocked[col] == depth + 1:
                            blocked[col] = 0
                            if masked:
                                flip_mask(col, cols, edge, taken)
            if qubit == -1:
                depth -= 1
                previous = path[depth]
                if not depth:
                    blocked[previous] = 0
                    if masked:
                        flip_mask(previous, cols, edge, taken)
                count = toggle(previous, cols, active, location, count)
                syndrome ^= hashes[previous]
                for idx in range(1, stabcols[previous, 0] + 1):
                    stab = stabcols[previous, idx]
                    if guard and hits[stab] + 2 >= stabs[stab, 0]:
                        for pos in range(1, stabs[stab, 0] + 1):
                            other = stabs[stab, pos]
                            if other != leaders[stab] or hits[stab] + 1 >= stabs[stab, 0]:
                                kill[other] -= 1
                                if masked and not kill[other]:
                                    flip_mask(other, cols, edge, discount)
                    hits[stab] -= 2 - (leaders[stab] == previous)
                continue
        quota -= 1
        weight = depth + 1
        if weight > target:
            continue
        budget = target - weight
        if use_words:
            work[0, qubit >> 6] ^= bit(qubit)
        if masked and depth:
            flip_mask(qubit, cols, edge, taken)
        if depth:
            if not masked:
                blocked[qubit] = weight
            if fast and budget > 2:
                after = offset
                if split[depth] >= 0:
                    after = quick(
                        qubit, cols, location, bridge, eligible, stored, depth, packed[depth], budget, buf, offset
                    )
                elif rows.shape[1] <= 13 and ptr[depth] == -split[depth] and packed[depth] == 0:
                    after = repair(qubit, cols, location, bridge, eligible, stored, depth, budget, buf, offset, pack)
                if after > offset:
                    offset = after
                    continue
        if budget <= 2:
            next_hash = syndrome ^ hashes[qubit]
            if not budget and next_hash:
                continue
            if budget:
                term = terminal(qubit, cols, active, count, location, rows, hashes, filt, next_hash, budget)
                if term >= 0:
                    buf[offset] = 38
                    offset = write(buf, offset + 1, term)
                    continue
        path[depth] = qubit
        if masked and not depth:
            flip_mask(qubit, cols, edge, taken)
        if not masked:
            blocked[qubit] = weight
        count = toggle(qubit, cols, active, location, count)
        syndrome ^= hashes[qubit]
        close = -1
        if not triple or kill[qubit] or not depth:
            for idx in range(1, stabcols[qubit, 0] + 1):
                stab = stabcols[qubit, idx]
                if hits[stab] + 2 - (leaders[stab] == qubit) >= stabs[stab, 0]:
                    close = stab
                    break
        if count == 0:
            if not in_span(path, weight, *span):
                buf[offset] = 3
                return offset + 1, -weight
        elif budget > 0:
            width = -1
            half = 0
            if masked and close < 0 and limit > 0 and count > budget and count < 64:
                if model:
                    width, half = combine(
                        active,
                        count,
                        budget,
                        stored,
                        weight,
                        branch,
                        graph,
                        limit,
                        cols,
                        location,
                        rows,
                        joint,
                        taken,
                        scratch,
                        model >= 100,
                    )
                elif method == 9:
                    width, frac = thin(
                        active, cols, location, count, stored, weight, branch, tools, graph, budget, limit
                    )
                    if frac:
                        half = 2 * budget + 1
                elif method >= 5:
                    width = rotate(active, count, budget, stored, weight, branch, limit, taken, tools, method - 4)
                elif method:
                    width = greedy(active, count, budget, stored, weight, branch, limit, rows, joint, taken, method)
                    if method == 4 and width != 0 and count > 2 * budget and 2 * budget + 1 <= len(orbit):
                        maximum = width if width > 0 else limit
                        narrow = fractional(
                            active, count, budget, stored, weight, branch, maximum, rows, joint, taken, pack
                        )
                        if narrow < maximum:
                            half = 2 * budget + 1
                            width = narrow
                if not method or width == -2:
                    width = prune(active, count, budget, stored, weight, branch, graph, limit, rows, joint, taken)
            elif count == budget and close < 0 and len(shells[0]) and budget < len(rows):
                if cols.shape[1] == 4 or cols.shape[1] > 6:
                    width = narrow_pack(
                        active,
                        count,
                        rows,
                        location,
                        taken,
                        joint,
                        stored,
                        branch,
                        weight,
                        shells,
                        2 if cols.shape[1] == 4 else 4,
                    )
                else:
                    width = finish(active, count, rows, location, taken, joint, stored, branch, weight, shells)
            if close >= 0:
                buf[offset] = 36
                if len(refs):
                    buf[offset + 1] = refs[close, 0]
                    offset += 2
                    for idx in range(1, refs[close, 0] + 1):
                        offset = write(buf, offset, refs[close, idx])
                else:
                    buf[offset + 1] = 1
                    offset = write(buf, offset + 2, close)
            elif width == 0:
                offset = emit_pack(buf, offset, stored, weight, budget, half)
            else:
                for idx in range(1, stabcols[qubit, 0] + 1):
                    stab = stabcols[qubit, idx]
                    hits[stab] += 2 - (leaders[stab] == qubit)
                    if guard and hits[stab] + 2 >= stabs[stab, 0]:
                        for pos in range(1, stabs[stab, 0] + 1):
                            other = stabs[stab, pos]
                            if other != leaders[stab] or hits[stab] + 1 >= stabs[stab, 0]:
                                if masked and not kill[other]:
                                    flip_mask(other, cols, edge, discount)
                                kill[other] += 1
                if width > 0:
                    if ahead and width > 1:
                        for pos in range(1, width):
                            col = branch[weight, pos]
                            dest = pos
                            while dest > 0 and cols[col, 0] > cols[branch[weight, dest - 1], 0]:
                                branch[weight, dest] = branch[weight, dest - 1]
                                dest -= 1
                            branch[weight, dest] = col
                    depth += 1
                    ptr[depth] = 0
                    packed[depth] = 1 if count == budget else -int(half)
                    split[depth] = -width
                    continue
                if model:
                    row = forecast(active, count, cols, location, rows, joint, taken, model)
                elif weight <= ahead:
                    row = preview(active, count, location, cols, rows, taken, tools, pack)
                elif masked:
                    row = masked_row(active, count, taken, joint, costs, root, mode, style, pairs, discount, guard)
                else:
                    row = active[0]
                    for pos in range(1, count):
                        if costs[root, active[pos]] < costs[root, row]:
                            row = active[pos]
                buf[offset] = 16
                offset = write(buf, offset + 1, row)
                depth += 1
                ptr[depth] = 0
                split[depth] = row
                if masked:
                    pending[depth] = taken[row]
                    ptr[depth] = taken[row]
                if fast and budget > 3:
                    packed[depth] = min(budget, scratch_pack(active, count, row, joint, taken, stored, depth))
                continue
        if not depth:
            blocked[qubit] = 0
            if masked:
                flip_mask(qubit, cols, edge, taken)
        count = toggle(qubit, cols, active, location, count)
        syndrome ^= hashes[qubit]
    meta[0] = depth
    meta[1] = count
    meta[2] = syndrome
    return offset, 0
