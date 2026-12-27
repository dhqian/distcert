"""Vector intrinsics of the wide search on qubit bit masks processed in blocks of 16 words. collect() lists the qubits
where a check meets the fully covered qubits, install() adds a check to the masks of qubits covered once, twice and
three times, and words_for() rounds a mask length up to whole blocks."""

import numpy as np
from numba import njit, types
from numba.extending import intrinsic
from llvmlite import ir


LANES = 16


def pointer(context, builder, array, value, offset):
    vector = ir.VectorType(ir.IntType(64), LANES)
    data = context.make_array(array)(context, builder, value).data
    return builder.bitcast(builder.gep(data, [offset]), vector.as_pointer())


@intrinsic
def hit_flags(typingctx, load, star, offset):
    def codegen(context, builder, sig, args):
        left = pointer(context, builder, sig.args[0], args[0], args[2])
        right = pointer(context, builder, sig.args[1], args[1], args[2])
        hits = builder.and_(builder.load(left, align=8), builder.load(right, align=8))
        flags = builder.icmp_unsigned("!=", hits, ir.Constant(hits.type, None))
        return builder.zext(builder.bitcast(flags, ir.IntType(LANES)), ir.IntType(64))

    return types.uint64(load, star, types.int64), codegen


@intrinsic
def insert(typingctx, once, twice, full, star, free, offset):
    def codegen(context, builder, sig, args):
        vectors = [pointer(context, builder, sig.args[pos], args[pos], args[5]) for pos in range(5)]
        low, mid, high, added, usable = [builder.load(value, align=8) for value in vectors]
        active = builder.and_(added, usable)
        builder.store(builder.or_(high, builder.and_(mid, active)), vectors[2], align=8)
        builder.store(builder.or_(mid, builder.and_(low, active)), vectors[1], align=8)
        builder.store(builder.or_(low, active), vectors[0], align=8)
        return context.get_dummy_value()

    return types.void(once, twice, full, star, free, types.int64), codegen


@intrinsic
def lowest(typingctx, word):
    def codegen(context, builder, sig, args):
        return builder.cttz(args[0], ir.Constant(ir.IntType(1), 1))

    return types.int64(types.uint64), codegen


@njit(cache=True, inline="always")
def collect(full, star, conflicts, limit):
    num = 0
    for start in range(0, len(full), LANES):
        flags = hit_flags(full, star, start)
        while flags:
            word = start + lowest(flags)
            hit = star[word] & full[word]
            while hit:
                if num == limit:
                    return limit + 1
                conflicts[num] = word * 64 + lowest(hit)
                num += 1
                hit &= hit - np.uint64(1)
            flags &= flags - np.uint64(1)
    return num


@njit(cache=True, inline="always")
def install(once, twice, full, star, free):
    for start in range(0, len(full), LANES):
        insert(once, twice, full, star, free, start)


def words_for(bits):
    return ((bits + 64 * LANES - 1) // (64 * LANES)) * LANES
