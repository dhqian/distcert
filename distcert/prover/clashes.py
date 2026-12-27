"""Numba intrinsic clashes(), used by orbit_pack.tight: nonzero when the qubits of mask row `other` that are not in
mask row `row` meet `load`."""

from llvmlite import ir
from numba import types
from numba.extending import intrinsic
from .vec_lanes import vectors


@intrinsic
def clashes(typingctx, load, masks, other, row, span):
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
