"""Numba intrinsics on rows of 64-bit mask words processed four words at a time as LLVM vectors; the number of
words is the length of the `span` tuple. folded() is nonzero when row `row` of `masks` meets `load`, and insert() adds
the part of the row inside `free` to `load`."""

from llvmlite import ir
from numba import types
from numba.extending import intrinsic


def vectors(context, builder, signature, args):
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
    def codegen(context, builder, signature, args):
        available = context.make_array(signature.args[4])(context, builder, args[4]).data
        for dest, occupied, candidate, offset in vectors(context, builder, signature, args):
            source = builder.bitcast(builder.gep(available, [offset]), dest.type)
            update = builder.and_(candidate, builder.load(source, align=8))
            builder.store(builder.or_(occupied, update), dest, align=8)
        return context.get_dummy_value()

    return types.void(load, masks, row, span, free), codegen
