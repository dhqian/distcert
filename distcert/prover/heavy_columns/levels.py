"""Level loop of the heavy_columns search. run() first tries heavy_columns.residual on codes without parity rounding,
then writes the header and proves levels with level(), which runs the stages in turn, copies the subtree of a stage to
its isomorphic successor, and ends the level with END, or with ABORT at a nontrivial logical of zero syndrome, which it
submits as an upper bound."""

import numpy as np
from .layout import encode, prepare
from .engine import memory, generate
from .remap import translate
from . import residual


def basis_of(matrix):
    basis = {}
    for row in np.packbits(matrix, axis=1, bitorder="little"):
        value = int.from_bytes(row, "little")
        while value:
            pivot = value.bit_length()
            if pivot not in basis:
                basis[pivot] = value
                break
            value ^= basis[pivot]
    return basis


def contains(basis, value):
    while value:
        pivot = value.bit_length()
        if pivot not in basis:
            return False
        value ^= basis[pivot]
    return True


def config(stage):
    degree = stage[3][:, 0]
    if degree.min() >= 5 and degree.max() > degree.min():
        return np.array([16, 6, 0, 1, 2, 1, 0, 6, 8, 9], np.int64)
    if degree.min() >= 5:
        if len(stage[0]) <= 8:
            return np.array([2, 11, -4, 1, 2, 1, 0, 10, 6, 0], np.int64)
        return np.array([2, 10, -4, 2, 2, 1, 0, 12, 0, 8], np.int64)
    return np.array([2, 25, 50, 2, 2, 0, 0, 0, 0, 0], np.int64)


def five(stage):
    return stage[8].shape[1] == 4 and len(stage[2]) < 256 and np.all(stage[3][:, 0] == 5)


def level(ctx, stab, bases, plan, maximum, params, diagnostics=None):
    head, start, stages = plan
    prefix = bytes([1]) + encode([maximum]) + start
    output = np.empty(max(262144, 128 * (maximum + max(stage[2].shape[1] for stage in stages) + 1)), np.uint8)
    output[: len(prefix)] = np.frombuffer(prefix, np.uint8)
    offset = len(prefix)
    copies = getattr(stages, "copies", {})
    skip = -1
    for index, (stage, options) in enumerate(zip(stages, params)):
        if skip == index:
            continue
        mirror = copies.get(index)
        if mirror is not None:
            chunks = []
            scratch = np.empty(len(output) * 5, np.uint8)
            saved = 0
        mem = memory(stage)
        if five(stage):
            options = (options,)
        stats = np.zeros(64, np.int64)
        while True:
            initial = offset
            offset, reason = generate(stage, mem, options, maximum, output, offset, stats)
            if mirror is not None:
                size = -1 if reason == 2 else translate(output, initial, offset, scratch, *mirror)
                if size < 0 or saved + size > 20 * 1024 * 1024:
                    mirror = None
                    chunks.clear()
                elif size:
                    chunks.append(scratch[:size].tobytes())
                    saved += size
            if reason == 1:
                if diagnostics is not None:
                    diagnostics(stage, mem[-1][4], stats, offset)
                if mirror is not None:
                    ctx.proof(output[:offset].tobytes())
                    offset = 0
                    for chunk in chunks:
                        ctx.proof(chunk)
                    skip = index + 1
                    if diagnostics is not None:
                        diagnostics(stages[skip], mem[-1][4], stats, offset)
                break
            if reason == 2:
                selected = stage[1][mem[1][:-1] == 2].tolist()
                if not bases:
                    bases.append(basis_of(stab))
                if not contains(bases[0], sum(1 << bit for bit in selected)):
                    ctx.proof(output[:offset].tobytes() + b"\x03")
                    ctx.submit(selected)
                    return False
            else:
                ctx.proof(output[:offset].tobytes())
                offset = 0
                if ctx.time_left() <= 0:
                    return False
    ctx.proof(output[:offset].tobytes() + b"\x02")
    return True


def run(ctx, check, stab, syms, groups, target, step):
    if step == 1 and residual.prove(ctx, check, stab, target, basis_of, contains):
        return True
    plan = prepare(check, stab, partition=(syms, groups))
    if step == 1 and not plan[2].copies:
        return False
    ctx.proof(plan[0])
    params = list(map(config, plan[-1]))
    bases = []
    degree = plan[2][0][3][:, 0]
    regular_five = step == 2 and len(params) == 1 and five(plan[2][0])
    levels = range(target, ctx.upper_bound, step)
    if step == 1:
        start = int(degree.min()) + 3
        levels = [value for value in levels if value in (start, start + 1, ctx.upper_bound - 1) or value >= start + 3]
    for maximum in levels:
        if step == 2 and len(params) == 1:
            params[0][9] = 10 if regular_five or maximum <= 14 else 0
        if not level(ctx, stab, bases, plan, maximum, params):
            break
    return True


def warmup(ctx):
    data = np.zeros(4, np.uint8)
    numbers = np.zeros(4, np.int32)
    translate(data, 0, 0, data, numbers, numbers)
    check, stab = ctx.toy_codes()["toric3"]
    plan = prepare(check, stab)
    level(ctx, stab, [], plan, 2, list(map(config, plan[-1])))
    stage = plan[2][0]
    generate(stage, memory(stage), (config(stage),), 2, data, 0, np.zeros(64, np.int64))
    residual.warmup()
