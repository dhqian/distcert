"""Fixed-width bit sets held in SIMD registers, as numba intrinsics.

A Bundle of w 64-bit words is kept as LLVM vectors of up to eight words. fetch loads w consecutive words starting at
word row * w of an array (w is the length of the tuple passed as span), commit stores a bundle into an array, hit
returns a mask with bit i set when the two bundles intersect in word i, and join returns value | (candidate & free).
"""

from llvmlite import ir
from numba import types
from numba.extending import intrinsic, register_model, models


class Bundle(types.Type):
    def __init__(self, width):
        self.width = width
        super().__init__(name=f"Bundle({width})")


def slices(width):
    word = ir.IntType(64)
    return [(start, ir.VectorType(word, min(8, width - start))) for start in range(0, width, 8)]


@register_model(Bundle)
class BundleModel(models.PrimitiveModel):
    def __init__(self, manager, typ):
        super().__init__(manager, typ, ir.LiteralStructType([kind for _, kind in slices(typ.width)]))


@intrinsic
def fetch(typingctx, masks, row, span):
    def lower(context, builder, sig, args):
        data = context.make_array(sig.args[0])(context, builder, args[0]).data
        index = context.cast(builder, args[1], sig.args[1], types.int64)
        word = ir.IntType(64)
        width = sig.return_type.width
        base = builder.gep(data, [builder.mul(index, word(width))])
        result = ir.Constant(context.get_value_type(sig.return_type), None)
        for slot, (start, kind) in enumerate(slices(width)):
            src = builder.bitcast(builder.gep(base, [word(start)]), kind.as_pointer())
            result = builder.insert_value(result, builder.load(src, align=8), slot)
        return result

    return Bundle(span.count)(masks, row, span), lower


@intrinsic
def commit(typingctx, value, load):
    def lower(context, builder, sig, args):
        data = context.make_array(sig.args[1])(context, builder, args[1]).data
        for slot, (start, kind) in enumerate(slices(value.width)):
            dest = builder.bitcast(builder.gep(data, [ir.IntType(64)(start)]), kind.as_pointer())
            builder.store(builder.extract_value(args[0], slot), dest, align=8)
        return context.get_dummy_value()

    return types.void(value, load), lower


@intrinsic
def hit(typingctx, value, candidate):
    def lower(context, builder, sig, args):
        word = ir.IntType(64)
        result = word(0)
        for slot, (start, kind) in enumerate(slices(value.width)):
            both = builder.and_(builder.extract_value(args[0], slot), builder.extract_value(args[1], slot))
            flags = builder.icmp_unsigned("!=", both, ir.Constant(kind, None))
            bits = builder.bitcast(flags, ir.IntType(kind.count))
            result = builder.or_(result, builder.shl(builder.zext(bits, word), word(start)))
        return result

    return types.int64(value, candidate), lower


@intrinsic
def join(typingctx, value, candidate, free):
    def lower(context, builder, sig, args):
        result = args[0]
        for slot in range(len(slices(value.width))):
            new = builder.and_(builder.extract_value(args[1], slot), builder.extract_value(args[2], slot))
            joined = builder.or_(builder.extract_value(args[0], slot), new)
            result = builder.insert_value(result, joined, slot)
        return result

    return value(value, candidate, free), lower
