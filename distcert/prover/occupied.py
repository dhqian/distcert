"""Numba intrinsic occupied_words(), used by compact and deg3_w6_extra: it returns an integer whose bit w is set when
word w of mask row `row` meets word w of `load`."""

from llvmlite import ir
from numba import types
from numba.extending import intrinsic


@intrinsic
def occupied_words(typingctx, load, masks, row, span):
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
