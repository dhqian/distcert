"""The compiled proof search of asymmetric.

walk proves one level below a SPLIT_SYM root without symmetries, so that every qubit is a root in turn. It branches on
odd checks (SPLIT_CHECK, or SPLIT_CHECK_ORD with its own qubit order) and on single qubits, and closes nodes by
CLOSE_PACK or by CLOSE_LP with weights 1/2 and 1 (packing). pair detects when the qubits after the largest degree
drop of the order form two isomorphic components; Tree then proves the root branches of the first component once
and translates their records to the second (translate), and falls back to the plain search if a record cannot be
translated.
"""

import igraph as ig
import numpy as np
from numba import njit
from .packing import encode, bit_index, pack, choose, emit, greedy, positions6
from ..structure import roots, csr, positions, header, numbers, toggle
from .packing import lane_choice, prepare, rates


def graph(matrix):
    rows, cols = matrix.nonzero()
    return ig.Graph(sum(matrix.shape), list(zip(cols, rows + matrix.shape[1])))


def pair(mat, order):
    degree = mat.sum(0, dtype=np.int32)[order]
    if len(degree) < 2:
        return None
    prefix = int(np.argmax(degree[:-1] - degree[1:])) + 1
    low = order[prefix:]
    labels = np.array(graph(mat[:, low]).connected_components().membership)
    components = []
    for group in np.unique(labels[: len(low)]):
        cols = low[labels[: len(low)] == group]
        rows = np.flatnonzero(labels[len(low) :] == group)
        components.append((rows, cols))
    if len(components) != 2:
        return None
    (rows, cols), (other, sites) = sorted(components, key=lambda part: len(part[0]))
    if len(cols) != len(sites) or len(other) > len(rows) + 1:
        return None
    source = mat[np.ix_(rows, cols)]
    plain = graph(source)
    colors = [0] * len(cols) + [1] * len(rows)
    choices = [other] if len(rows) == len(other) else (np.delete(other, idx) for idx in range(min(len(other), 12)))
    for subset in choices:
        target = graph(mat[np.ix_(subset, sites)])
        ok, perm, _ = plain.isomorphic_bliss(target, return_mapping_12=True, color1=colors, color2=colors)
        if not ok:
            continue
        image = sites[perm[: len(cols)]]
        checks = subset[np.asarray(perm[len(cols) :]) - len(cols)]
        if not np.array_equal(source, mat[np.ix_(checks, image)]):
            continue
        rowmap = np.full(len(mat), -1, np.int32)
        colmap = np.full(len(order), -1, np.int32)
        rowmap[rows], colmap[cols] = checks, image
        aligned = np.concatenate((order[:prefix], cols, image))
        return aligned, prefix, prefix + len(cols), rowmap, colmap
    return None


@njit(cache=True, _nrt=False, no_cfunc_wrapper=True)
def translate(block, rowmap, colmap, output):
    offset = 0
    cursor = 0
    while cursor < len(block):
        opcode = block[cursor]
        cursor += 1
        output[offset] = opcode
        offset += 1
        count = 1
        if opcode == 33:
            output[offset] = block[cursor]
            offset += 1
            cursor += 1
        if opcode == 32 or opcode == 33:
            count = int(block[cursor])
            output[offset] = count
            offset += 1
            cursor += 1
        elif opcode != 16 and opcode != 18:
            return -1
        for slot in range(count):
            number = np.int64(block[cursor])
            cursor += 1
            if number >= 128:
                number += 128 * (np.int64(block[cursor]) - 1)
                cursor += 1
            mapped = colmap[number] if opcode == 18 else rowmap[number]
            if mapped < 0:
                return -1
            offset = encode(output, offset, mapped)
            if opcode == 33:
                output[offset] = block[cursor]
                offset += 1
                cursor += 1
    return offset


@njit(cache=True, inline="always")
def logical(labels, selected, depth):
    for block in range(labels.shape[1]):
        parity = np.uint64(0)
        for idx in range(1, depth + 1):
            parity ^= labels[selected[idx], block]
        if parity:
            return True
    return False


@njit(cache=True, _nrt=False, no_cfunc_wrapper=True)
def walk(target, level, layout, masks, joint, labels, order, state, buffer, aux, cfg, stats, model, scratch):
    rows, cols, degree, width = layout
    free, flip, synd, sizes, chains, indices, lengths, selected, words, halves, root, groups, state6, free6 = state
    offset = 0
    while level >= 0 and offset < len(buffer) - 16384:
        idx = indices[level]
        if idx == lengths[level]:
            if not level:
                buffer[offset] = 2
                return -1, offset + 1
            if words[level] | halves[level]:
                offset = emit(buffer, offset, synd[level], words[level], halves[level])
            for jj in range(idx):
                toggle(free, masks, cols, degree, chains[level, jj])
                if cfg[31]:
                    oldcol = chains[level, jj]
                    free6[groups[oldcol, 0]] ^= groups[oldcol, 1]
            level -= 1
            continue
        indices[level] = idx + 1
        if not level:
            col = order[idx]
        else:
            col = chains[level, idx]
            if words[level] | halves[level]:
                buffer[offset] = 18
                offset = encode(buffer, offset + 1, col)
        toggle(free, masks, cols, degree, col)
        if cfg[31]:
            free6[groups[col, 0]] ^= groups[col, 1]
        depth = level + 1
        selected[depth] = col
        odd = synd[depth]
        add = (1 << degree[col]) - 1
        count = 0
        for jj in range(sizes[level]):
            row = synd[level, jj]
            flag = flip[col, row]
            add ^= flag
            odd[count] = row
            count += flag == 0
        while add:
            odd[count] = cols[col, bit_index(add)]
            count += 1
            add &= add - 1
        left = target - depth
        if not count:
            root[1] = 1
            if logical(labels, selected, depth):
                buffer[offset] = 3
                return -1 - depth, offset + 1
            continue
        if left == 0:
            continue
        chain = chains[depth]
        size = min(62, count)
        if cfg[31] and size >= cfg[32] * left + 1:
            whole, half = greedy(odd, size, left + 1, state6, free6, cfg[31] >= 2)
            if whole | half:
                offset = emit(buffer, offset, odd, whole, half)
                continue
        whole, half, length = pack(odd, size, left + 1, free, rows, joint, chain, aux, cfg)
        decision = -3
        if depth <= cfg[17] and length >= cfg[18] and length > 0:
            decision, length, live = lane_choice(
                odd, size, free, layout, joint, aux, cfg, chain, length, depth, left + 1, model, scratch
            )
            if decision == -1:
                whole, half = live, 0
            if decision >= 0:
                whole, half = 0, 0
                row = odd[decision]
                buffer[offset] = 16 + int(cfg[30] != 0)
                offset = encode(buffer, offset + 1, row)
                if cfg[30]:
                    offset = encode(buffer, offset, length)
                    for jj in range(length):
                        offset = encode(buffer, offset, chain[jj])
                if not length:
                    continue
        if cfg[15]:
            stats[0, idx if not level else root[0]] += 1
            stats[depth, 0 if length == 0 else 1 if length > cfg[6] else 2] += 1
            if not level:
                root[0] = idx
        if not length:
            offset = emit(buffer, offset, odd, whole, half)
            continue
        row = -1
        if decision == -3 and (length > cfg[6] or (depth <= cfg[7] and length >= cfg[9])):
            row = choose(odd, size, free, layout, joint, aux, cfg, depth, chain, length)
        if row >= 0:
            buffer[offset] = 16
            offset = encode(buffer, offset + 1, row)
            places = free[row]
            length = 0
            whole, half = 0, 0
            while places:
                chain[length] = rows[row, bit_index(places)]
                length += 1
                places &= places - 1
            if not length:
                continue
        sizes[depth] = count
        indices[depth] = 0
        lengths[depth] = length
        words[depth], halves[depth] = whole, half
        level = depth
    return level, offset


class Tree:
    def __init__(self, mat, labels):
        order, _ = roots(mat, [], 1.0)
        self.mirror = pair(mat, order)
        if self.mirror is not None:
            order = self.mirror[0]
        self.cfg = np.zeros(40)
        self.cfg[34] = 11
        self.header = header(mat, order, [])
        self.split = bytes((19, 0))
        self.order = order
        self.layout = tuple(array.astype(np.uint16) for array in csr(mat, order))
        # empirical settings of walk and packing.py: depth and size limits, cost exponents and switches
        self.cfg[2:7] = [2, 0.4, 0.05, 0.55, 18]
        self.cfg[17:34] = [5, 2, 6, 0, 0.95, 1.0, 0.12, 1.6, 0.15, 0.04, 6, 1.0, 1.0, 0, 0, 2, 1]
        self.labels = labels
        self.buffer = np.empty(1024 * 512, np.uint8)
        self.masks, self.joint = positions(*self.layout)
        self.joint = self.joint.astype(np.uint16)
        self.flip = np.zeros((len(order), len(mat)), np.uint16)
        for index, col in enumerate(self.layout[1]):
            count = self.layout[2][index]
            self.flip[index, col[:count]] = 1 << np.arange(count)
        self.groups, self.state6 = positions6(self.layout[0], self.layout[3], order)
        self.lanes = prepare(self.layout, order)
        self.aux = tuple(
            np.zeros(length, np.int64) for length in (64, 64, 64, len(mat), max(64, len(order)), len(order), 64)
        )

    def configure(self, target):
        if target < 12:
            self.cfg[18:20] = [5, 8]
            self.cfg[21:27] = [0.72, 1.0, 0.13, 1.45, 0.11, 0.028]
            self.cfg[31:33] = [2 if len(self.order) <= 384 else 0, 2.4]
        else:
            self.cfg[18:20] = [2, 6]
            self.cfg[21:27] = [0.95, 1.0, 0.12, 1.6, 0.15, 0.04]
            self.cfg[31] = 0

    def level(self, target):
        self.configure(target)
        return self.generate(target)

    def generate(self, target):
        self.done = target == 0
        self.reused = False
        if target == 0:
            self.witness = None
            yield numbers((1, 0)) + self.split + bytes((2,))
            return
        rows, cols, degree, width = self.layout
        size = target + 2
        model = (self.lanes, *rates(self.cfg, degree))
        extent = max(len(cols), 64)
        scratch = (
            np.zeros(extent),
            np.zeros(extent),
            np.zeros(extent),
            np.zeros(64),
            np.zeros(extent),
            np.zeros(64, np.int32),
            np.zeros(64, np.int64),
            np.zeros(64, np.int64),
        )
        free = np.left_shift(1, width.astype(np.int64)) - 1
        synd = np.empty((size, min(len(rows), size * int(degree.max())) + 1), np.uint16)
        chains = np.empty((size, 64), np.uint16)
        sizes, indices, lengths, selected, whole, half, root = (np.zeros(size, np.int64) for _ in range(7))
        self.stats = np.zeros((size, max(4, len(cols))), np.int64)
        self.witness = None
        lengths[0] = len(cols)
        state = (
            free,
            self.flip,
            synd,
            sizes,
            chains,
            indices,
            lengths,
            selected,
            whole,
            half,
            root,
            self.groups,
            self.state6,
            np.full(6, -1, np.int64),
        )
        start = numbers((1, target)) + self.split
        depth = 0
        phase = 2
        if self.mirror is not None and target <= self.cfg[34] and not self.cfg[30]:
            _, prefix, stop, rowmap, colmap = self.mirror
            lengths[0] = prefix
            phase = 0
            copies = []
            output = np.empty(2 * len(self.buffer) + 1, np.uint8)
        while depth >= 0:
            depth, used = walk(
                target,
                depth,
                self.layout,
                self.masks,
                self.joint,
                self.labels,
                self.order,
                state,
                self.buffer,
                self.aux,
                self.cfg,
                self.stats,
                model,
                scratch,
            )
            if phase < 2 and depth == -1:
                used -= 1
            if phase == 1 and not root[1] and depth >= -1:
                copied = translate(self.buffer[:used], rowmap, colmap, output)
                if copied < 0 or len(copies) >= 48:
                    root[1] = 1
                else:
                    copies.append(output[:copied].tobytes())
            if depth == -1 and phase == 0:
                root[1] = 0
                lengths[0] = stop
                phase = 1
                depth = 0
            elif depth == -1 and phase == 1:
                if not root[1]:
                    self.reused = True
                    yield self.buffer[:used].tobytes()
                    for index, chunk in enumerate(copies):
                        self.done = index + 1 == len(copies)
                        yield chunk + b"\x02" if self.done else chunk
                    return
                lengths[0] = len(cols)
                phase = 2
                depth = 0
            self.done = depth < 0
            if depth < -1:
                self.witness = selected[1:-depth].tolist()
            yield start + self.buffer[:used].tobytes()
            start = b""
