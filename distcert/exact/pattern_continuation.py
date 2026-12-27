"""Continuation of the proof from level 18 for codes whose low-degree qubits form identical copies of one pattern.

structure recognises the layout (pattern_opening.identify, pattern_opening.layout) when the pattern checks have weight
five to seven and the pattern qubits degree three. A background thread (generate) runs pattern_trace on the pattern and
passes the trace of its proof tree through a queue; emit translates the trace into the qubits and checks of every copy,
and high_roots writes the subtrees rooted at the higher-degree orbits with the proof's own kernel. header builds the
layout 5 certificate header with the class rows and class terms used by the copies. take_over writes the levels from 18
that lie below 22 and the upper bound, and returns whether the proved bound reaches the upper bound.
"""

import numpy as np
from . import pattern_opening
from . import mixed_degree_setup
from . import pattern_trace
from queue import SimpleQueue
from threading import Event, Thread
from numba import njit
from .trees import orbit_order, write as writer, varint, sequence


write = njit(inline="always", cache=True)(writer.py_func)


@njit(cache=True, boundscheck=True, no_cfunc_wrapper=True)
def translate(trace, offset, qubits, remap, buf):
    ptr = 0
    while offset < len(trace) and ptr + 512 < len(buf):
        op = trace[offset]
        idx = trace[offset + 1]
        offset += 2
        buf[ptr] = min(33, op)
        ptr += 1
        if op == 16:
            ptr = write(buf, ptr, remap[idx])
        elif op == 18:
            ptr = write(buf, ptr, qubits[idx])
        else:
            if op < 32 or op > 35 or idx <= 0 or idx >= 128:
                raise ValueError("invalid pack")
            if op >= 33:
                buf[ptr] = 2 + int(op == 35)
                ptr += 1
            buf[ptr] = idx
            ptr += 1
            for pos in range(idx):
                ptr = write(buf, ptr, remap[trace[offset + pos]])
                if op == 33:
                    buf[ptr] = 1 + int(pos < trace[offset + idx])
                    ptr += 1
                elif op >= 34:
                    buf[ptr] = trace[offset + idx + pos]
                    ptr += 1
            offset += idx + int(op == 33) + idx * int(op >= 34)
    return offset, ptr


@njit(cache=True, no_cfunc_wrapper=True)
def terms(rows, checks, source, chosen, first, parent):
    support = np.zeros(len(parent), np.int32)
    size = rows.shape[1] * source.shape[1] + 1
    flat = np.empty(size, np.int32)
    data = np.empty((size + 2) * len(chosen) * len(checks), np.int32)
    ptr = 0
    for part in range(len(checks)):
        for index in chosen:
            flat[0] = first
            support[first] = 1
            length = 1
            for local in source[index]:
                if local < 0:
                    break
                row = checks[part, local]
                for pos in range(1, rows[row, 0] + 1):
                    col = rows[row, pos]
                    flat[length] = col
                    length += 1
                    support[col] ^= 1
            data[ptr] = 1
            start = ptr + 1
            ptr += 2
            for pos in range(length):
                col = flat[pos]
                if support[col]:
                    support[col] = 0
                    data[ptr] = col
                    ptr += 1
            data[start] = ptr - start - 1
            if not data[start]:
                return data[:0]
    return data[:ptr]


def structure(run, original):
    rows, cols = run.adj[0]
    graph, colors, small, large = run.bundle
    maps = pattern_opening.identify(graph, colors, run.size, len(rows), small, large)
    syms = np.asarray(run.gens[:16], np.int32)
    plan = pattern_opening.layout(cols, syms, maps) if len(maps) else None
    if plan is None:
        return None
    _, top, period = plan
    base = np.flatnonzero(maps[0, : run.size] >= 0)
    checks = np.ascontiguousarray(maps[:, run.size + np.flatnonzero(maps[0, run.size :] >= 0)] - run.size)
    high = original[cols[original, 0] > 3]
    qubits = np.ascontiguousarray(maps[:, base])
    order = np.r_[high, qubits.ravel()].astype(np.int32)
    roots, orbit = orbit_order(order, syms)
    if len(roots) != top + period * len(maps):
        return None
    local = np.searchsorted(base, roots[top : top + period]).astype(np.int32)
    if not np.array_equal(qubits[:, local].ravel(), roots[top:]):
        return None
    mat = run.source[0][checks[0]][:, base]
    width = small
    if (
        width > 7
        or width < 5
        or len(base) > 64 * pattern_trace.WORDS
        or not np.all(mat.sum(1) == width)
        or not np.all(mat.sum(0) == 3)
    ):
        return None
    matrix = np.ascontiguousarray(np.nonzero(mat)[1].reshape(len(mat), width), np.int32)
    colmat = np.ascontiguousarray(np.nonzero(mat.T)[1].reshape(len(base), 3), np.int32)
    tables = pattern_trace.prepare(matrix, colmat)
    if np.any((tables[4] & (tables[4] - 1)) != 0):
        return None
    return order, qubits, checks, top, local, orbit[base] - top, matrix, colmat, tables


def header(proof, plan, source, chosen):
    order, qubits, checks, top, local, orbit, rows, cols, tables = plan
    original = proof.problem[0][0]
    height = len(original)
    images = len(checks)
    remap = np.full((images, len(source)), -1, np.int32)
    remap[:, : len(rows)] = checks
    representatives = qubits[:, local].ravel()
    used = len(proof.problem[6][1])
    start = height + used
    count = len(representatives)
    base = start + count
    selected, inverse = np.unique(np.sort(source[chosen], axis=1), axis=0, return_inverse=True, return_index=True)[1:]
    remap[:, chosen] = base + (len(selected) * np.arange(images)[:, None] + inverse.ravel()[None, :])
    chosen = chosen[selected]
    payload = terms(original, checks, source, chosen, int(representatives[0]), order)
    add = len(payload) - 2 * images * len(chosen)
    if not len(payload) or add + count > 2**22:
        return None, None
    allcols = np.r_[representatives, np.setdiff1d(order, representatives)]
    body = bytearray(proof.prefix[9:-4])
    body.extend(varint(len(order)))
    body.extend(sequence(np.stack((np.ones_like(allcols), allcols), axis=1).ravel()).tobytes())
    body.extend(varint(count + len(chosen) * images))
    for index, col in enumerate(representatives):
        body.extend(varint(index + 1) + b"\x01" + varint(int(col)))
    body.extend(sequence(payload).tobytes())
    body.extend(bytes(2))
    data = proof.prefix[:5] + len(body).to_bytes(4, "little") + bytes(body)
    surrounds = []
    before = bytearray(b"\x14")
    for idx in range(count):
        empty = b"\x10" + varint(start + idx)
        surrounds.append((bytes(before), empty * (len(order) - 1 - idx)))
        before.extend(empty)
    return data, (surrounds, remap)


def high_roots(proof, top, target, send):
    buf = proof.run.buf
    data = proof.problem[0]
    section = (*data[:2], data[2][:top], *data[3:])
    state = proof.allocate(proof.run.size, len(data[0]), len(proof.problem[2]), target)
    while True:
        size, status = proof.kernel(target, buf, section, *proof.problem[1:], state, 90000, proof.mode)
        if size > int(status == 1):
            send(buf[: size - int(status == 1)].tobytes())
        if status:
            if status < 0:
                proof.run.submit(0, state[6][:-status])
            return status == 1


def configuration(budget):
    return np.array(
        [1, 3, 4, 20, -44, 5, 7, 0, 4, 3, 4, budget, 25, 5, 40, 30, 0, 0, 0, 40, 3, 2, 6, 10, 2, 2, 2, 5, 1, 0, 8],
        np.int32,
    )


def build(plan):
    order, qubits, checks, top, local, orbit, rows, cols, tables = plan
    height, width = rows.shape
    atoms = height * width
    free = ((1 << 22) - qubits.size) // len(checks) - atoms * 19
    if free <= 0:
        return None
    params = configuration(free // (8 * width + 3))
    stride = 1 << (width - 1)
    limit = pattern_trace.allocate(rows, cols, local, orbit, params, min(32, stride))
    source, masks = pattern_trace.archive(rows, tables[0], stride)
    bound = height + 2 * atoms
    index = np.flatnonzero(np.arange(stride)[None, :] < limit[:atoms, None])
    chosen = np.r_[np.arange(height, bound), bound + index].astype(np.int64)
    return params, source, chosen, (masks, limit)


def generate(plan, params, library, targets, queue, stop):
    local, orbit, rows, cols, tables = plan[4:]
    try:
        for target in targets:
            stats = np.zeros((40, 12), np.int64)
            total = 0
            for idx, root in enumerate(local):
                work, stack, memory = pattern_trace.buffers(rows, cols, tables, target, np.flatnonzero(orbit < idx))
                while not stop.is_set():
                    chunk = np.empty(1 << 18, np.int32)
                    length = pattern_trace.run(
                        target, chunk, int(root), rows, cols, tables, library, params, work, stack, stats, memory
                    )
                    if length < 0:
                        return
                    done = length < len(chunk)
                    if not done:
                        length -= len(chunk)
                    total += length
                    if total > 1 << 27:
                        return
                    queue.put((chunk[:length], done))
                    if done:
                        break
                if stop.is_set():
                    return
    finally:
        queue.put(None)


def emit(plan, shells, queue, buf, send):
    surrounds, remap = shells
    qubits = plan[1]
    tapes = [[] for root in plan[4]]
    for part in range(len(qubits)):
        for idx, tape in enumerate(tapes):
            lead, tail = surrounds[len(tapes) * part + idx]
            send(lead)
            done = False
            chunk = 0
            while not done:
                if not part:
                    item = queue.get()
                    if item is None:
                        send(b"\x03")
                        return False
                    trace, done = item
                    tape.append(trace)
                else:
                    trace = tape[chunk]
                    chunk += 1
                    done = chunk == len(tape)
                offset = 0
                while offset < len(trace):
                    offset, ptr = translate(trace, offset, qubits[part], remap[part], buf)
                    send(buf[:ptr].tobytes())
            send(tail)
    send(b"\x02")
    return True


def take_over(run, original, proof_type):
    if (
        not original.periphery
        or not original.fans
        or run.dual is None
        or run.expanded
        or getattr(run, "bundle", None) is None
        or run.bundle[3] != 3
        or not run.even[0]
        or original.bound != 18
        or run.upper <= 20
        or run.ctx.time_left() < 1
    ):
        return False
    plan = structure(run, original.order)
    if plan is None:
        return False
    tools = build(plan)
    if tools is None:
        return False
    params, source, chosen, library = tools
    proof = proof_type(run, 0, run.gens, order=plan[0])
    pattern_opening.train(proof, mixed_degree_setup)
    mixed_degree_setup.install(proof, True)
    mixed_degree_setup.reprice(proof)
    head, shells = header(proof, plan, source, chosen)
    if not head:
        return False

    def send(data):
        run.ctx.proof("X", data)

    queue = SimpleQueue()
    stop = Event()
    targets = range(original.bound, min(22, run.upper), 2)
    thread = Thread(target=generate, args=(plan, params, library, targets, queue, stop))
    thread.start()
    try:
        send(head)
        for target in targets:
            send(bytes((1, target)) + proof.split)
            if not high_roots(proof, plan[3], target, send) or not emit(plan, shells, queue, run.buf, send):
                break
            original.bound = target + 2
            if run.upper <= original.bound:
                return True
    finally:
        stop.set()
        thread.join()
    original.prefix = original.header(
        original.order, len(original.problem[0][0]), original.syms, original.problem[6][1]
    )
    return False


def warmup():
    cols = np.stack([(np.arange(49) + step) % 49 for step in (0, 1, 3)], axis=1).astype(np.int32)
    cols = np.r_[cols, cols]
    rows = np.argsort(cols.ravel(), kind="stable").reshape(49, 6).astype(np.int32) // 3
    tables = pattern_trace.prepare(rows, cols)
    local = np.array([0], np.int32)
    checks = np.arange(49, dtype=np.int32)[None, :].copy()
    order = np.arange(len(cols), dtype=np.int32)
    plan = order, order[None, :], checks, 0, local, order * 0, rows, cols, tables
    params, source, chosen, library = build(plan)
    full = np.c_[np.full(len(rows), 6, np.int32), rows]
    terms(full, checks, source, chosen[:1], 0, order)
    queue = SimpleQueue()
    generate(plan, params, library, [8], queue, Event())
    translate(np.array([16, 0], np.int32), 0, order, order, np.empty(1024, np.uint8))
