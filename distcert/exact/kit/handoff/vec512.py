"""Numba intrinsics that compile tests and updates of qubit bit masks to LLVM vector operations.

The first group treats a row of eight 64-bit words (512 qubits) as one vector; the span-based group (occupied_words,
folded, insert, clashes) works on rows of len(span) words, where span is a tuple used only for its length. The
hand-off engines use them for the unions, overlaps and conflict tests of check masks in their packing closures.
"""

from llvmlite import ir
from numba import types
from numba.extending import intrinsic


def mask_ops(context, builder, signature, args):
    """Code-generation helpers for 8-word rows: a pointer to a row of an argument array, a load, a nonzero test."""
    word = ir.IntType(64)
    group = ir.VectorType(word, 8)

    def pointer(table, index=None, offset=0):
        data = context.make_array(signature.args[table])(context, builder, args[table]).data
        row = word(offset) if index is None else context.cast(builder, args[index], signature.args[index], types.int64)
        return builder.bitcast(builder.gep(data, [builder.mul(row, word(8))]), group.as_pointer())

    def read(*location):
        return builder.load(pointer(*location), align=8)

    def nonempty(vector):
        wide = ir.IntType(512)
        return builder.icmp_unsigned("!=", builder.bitcast(vector, wide), wide(0))

    return pointer, read, nonempty


@intrinsic
def accumulate(typingctx, masks, row, layers):
    """Add masks[row] to the union layers[2], first adding to layers[3] the qubits it shares with that union."""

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
    """Whether masks[other] has a qubit outside masks[row] that lies in full[0]."""

    def codegen(context, builder, signature, args):
        _, read, nonempty = mask_ops(context, builder, signature, args)
        rest = builder.and_(builder.not_(read(0, 1)), read(0, 2))
        return nonempty(builder.and_(rest, read(3)))

    return types.boolean(masks, row, other, full), codegen


@intrinsic
def occupied(typingctx, masks, row, layers):
    """An 8-bit mask whose bit i is set when word i of masks[row] meets word i of layers[0]."""

    def codegen(context, builder, signature, args):
        _, read, _ = mask_ops(context, builder, signature, args)
        hits = builder.and_(read(0, 1), read(2))
        flags = builder.icmp_unsigned("!=", hits, ir.Constant(hits.type, None))
        return builder.zext(builder.bitcast(flags, ir.IntType(8)), ir.IntType(64))

    return types.uint64(masks, row, layers), codegen


@intrinsic
def clash(typingctx, masks, row, other, layers):
    """Whether the sum masks[row] + masks[other] meets layers[0]."""

    def codegen(context, builder, signature, args):
        _, read, nonempty = mask_ops(context, builder, signature, args)
        return nonempty(builder.and_(builder.xor(read(0, 1), read(0, 2)), read(3)))

    return types.boolean(masks, row, other, layers), codegen


@intrinsic
def take(typingctx, masks, row, other, layers, free, doubled):
    """Add the free qubits of masks[row] + masks[other] to a packing.

    layers[1] collects the qubits used at least once and layers[0] the qubits that are full: with `doubled`, those
    used twice, otherwise those used once.
    """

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


@intrinsic
def trailing_zeros(typingctx, value):
    """Number of trailing zero bits of a uint64."""
    if value != types.uint64:
        return None
    signature = types.int64(types.uint64)

    def codegen(context, builder, signature, args):
        return builder.cttz(args[0], ir.Constant(ir.IntType(1), 0))

    return signature, codegen


@intrinsic
def occupied_words(typingctx, load, masks, row, span):
    """A mask whose bit i is set when word i of masks[row] meets word i of load."""

    def codegen(context, builder, signature, args):
        width = signature.args[3].count
        length = min(8, width)
        word = ir.IntType(64)
        lanes = ir.VectorType(word, length)
        occupied = context.make_array(signature.args[0])(context, builder, args[0]).data
        table = context.make_array(signature.args[1])(context, builder, args[1]).data
        index = context.cast(builder, args[2], signature.args[2], types.int64)
        base = builder.gep(table, [builder.mul(index, word(width))])
        result = word(0)
        for start in range(0, width, length):
            offset = word(min(start, width - length))
            current = builder.bitcast(builder.gep(occupied, [offset]), lanes.as_pointer())
            source = builder.bitcast(builder.gep(base, [offset]), lanes.as_pointer())
            hits = builder.and_(builder.load(current, align=8), builder.load(source, align=8))
            mask = builder.icmp_unsigned("!=", hits, ir.Constant(lanes, None))
            bits = builder.bitcast(mask, ir.IntType(length))
            result = builder.or_(result, builder.shl(builder.zext(bits, word), offset))
        return result

    return types.int64(load, masks, row, span), codegen


def vectors(context, builder, signature, args):
    """Yield (pointer into load, chunk of load, chunk of masks[row], word offset) for chunks of up to 4 words."""
    load, masks, row, span = args[:4]
    width = signature.args[3].count
    word = ir.IntType(64)
    occupied = context.make_array(signature.args[0])(context, builder, load).data
    table = context.make_array(signature.args[1])(context, builder, masks).data
    index = context.cast(builder, row, signature.args[2], types.int64)
    base = builder.gep(table, [builder.mul(index, word(width))])
    for start in range(0, width, 4):
        pointer = ir.VectorType(word, min(4, width - start)).as_pointer()
        dest = builder.bitcast(builder.gep(occupied, [word(start)]), pointer)
        source = builder.bitcast(builder.gep(base, [word(start)]), pointer)
        yield dest, builder.load(dest, align=8), builder.load(source, align=8), word(start)


@intrinsic
def folded(typingctx, load, masks, row, span):
    """The OR of the words of load & masks[row]; nonzero exactly when they meet."""

    def codegen(context, builder, signature, args):
        accum = None
        result = ir.IntType(64)(0)
        for dest, occupied, candidate, offset in vectors(context, builder, signature, args):
            product = builder.and_(occupied, candidate)
            if product.type.count == 4:
                accum = product if accum is None else builder.or_(accum, product)
            else:
                for index in range(product.type.count):
                    result = builder.or_(result, builder.extract_element(product, ir.IntType(32)(index)))
        if accum is not None:
            for index in range(4):
                result = builder.or_(result, builder.extract_element(accum, ir.IntType(32)(index)))
        return result

    return types.int64(load, masks, row, span), codegen


@intrinsic
def insert(typingctx, load, masks, row, span, free):
    """load |= masks[row] & free."""

    def codegen(context, builder, signature, args):
        available = context.make_array(signature.args[4])(context, builder, args[4]).data
        for dest, occupied, candidate, offset in vectors(context, builder, signature, args):
            source = builder.bitcast(builder.gep(available, [offset]), dest.type)
            update = builder.and_(candidate, builder.load(source, align=8))
            builder.store(builder.or_(occupied, update), dest, align=8)
        return context.get_dummy_value()

    return types.void(load, masks, row, span, free), codegen


@intrinsic
def clashes(typingctx, load, masks, other, row, span):
    """The OR of the words of load & masks[other] & ~masks[row]; nonzero when masks[other] meets load outside
    masks[row]."""

    def codegen(context, builder, signature, args):
        left = types.int64(*signature.args[:3], signature.args[4])
        right = types.int64(*signature.args[:2], *signature.args[3:])
        extra = vectors(context, builder, left, (*args[:3], args[4]))
        keep = vectors(context, builder, right, (*args[:2], *args[3:]))
        accum = None
        result = ir.IntType(64)(0)
        for first, second in zip(extra, keep):
            product = builder.and_(first[1], builder.and_(first[2], builder.not_(second[2])))
            if product.type.count == 4:
                accum = product if accum is None else builder.or_(accum, product)
            else:
                for index in range(product.type.count):
                    result = builder.or_(result, builder.extract_element(product, ir.IntType(32)(index)))
        for index in range(4):
            result = builder.or_(result, builder.extract_element(accum, ir.IntType(32)(index)))
        return result

    return types.int64(load, masks, other, row, span), codegen
