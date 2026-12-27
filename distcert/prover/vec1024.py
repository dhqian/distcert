"""Numba intrinsics that treat a row of sixteen 64-bit mask words (1024 qubits) as one LLVM vector. walk_pack1024 uses
them for the unions, overlaps and conflict tests of check masks."""

from llvmlite import ir
from numba import types
from numba.extending import intrinsic


def mask_ops(context, builder, signature, args):
    word = ir.IntType(64)
    group = ir.VectorType(word, 16)

    def pointer(table, index=None, offset=0):
        data = context.make_array(signature.args[table])(context, builder, args[table]).data
        row = word(offset) if index is None else context.cast(builder, args[index], signature.args[index], types.int64)
        return builder.bitcast(builder.gep(data, [builder.mul(row, word(16))]), group.as_pointer())

    def read(*location):
        return builder.load(pointer(*location), align=8)

    def nonempty(vector):
        flags = builder.icmp_unsigned("!=", vector, ir.Constant(vector.type, None))
        return builder.icmp_unsigned("!=", builder.bitcast(flags, ir.IntType(16)), ir.IntType(16)(0))

    return pointer, read, nonempty


@intrinsic
def accumulate(typingctx, masks, row, layers):
    def codegen(context, builder, signature, args):
        pointer, read, _ = mask_ops(context, builder, signature, args)
        bits = read(0, 1)
        union, shared = read(2, None, 2), read(2, None, 3)
        builder.store(builder.or_(shared, builder.and_(union, bits)), pointer(2, None, 3), align=8)
        builder.store(builder.or_(union, bits), pointer(2, None, 2), align=8)
        return context.get_dummy_value()

    return types.void(masks, row, layers), codegen


@intrinsic
def blocks(typingctx, masks, row, other, full):
    def codegen(context, builder, signature, args):
        _, read, nonempty = mask_ops(context, builder, signature, args)
        rest = builder.and_(builder.not_(read(0, 1)), read(0, 2))
        return nonempty(builder.and_(rest, read(3)))

    return types.boolean(masks, row, other, full), codegen


@intrinsic
def occupied(typingctx, masks, row, layers):
    def codegen(context, builder, signature, args):
        _, read, _ = mask_ops(context, builder, signature, args)
        hits = builder.and_(read(0, 1), read(2))
        flags = builder.icmp_unsigned("!=", hits, ir.Constant(hits.type, None))
        return builder.zext(builder.bitcast(flags, ir.IntType(16)), ir.IntType(64))

    return types.uint64(masks, row, layers), codegen


@intrinsic
def clash(typingctx, masks, row, other, layers):
    def codegen(context, builder, signature, args):
        _, read, nonempty = mask_ops(context, builder, signature, args)
        return nonempty(builder.and_(builder.xor(read(0, 1), read(0, 2)), read(3)))

    return types.boolean(masks, row, other, layers), codegen


@intrinsic
def take(typingctx, masks, row, other, layers, free, doubled):
    def codegen(context, builder, signature, args):
        pointer, read, _ = mask_ops(context, builder, signature, args)
        bits = builder.and_(builder.xor(read(0, 1), read(0, 2)), read(4))
        full = read(3)
        low = read(3, None, 1)
        capped = builder.select(args[5], builder.and_(low, bits), bits)
        builder.store(builder.or_(full, capped), pointer(3), align=8)
        builder.store(builder.or_(low, bits), pointer(3, None, 1), align=8)
        return context.get_dummy_value()

    return types.void(masks, row, other, layers, free, doubled), codegen
