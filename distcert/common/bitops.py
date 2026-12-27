"""Numba intrinsic for the number of trailing zero bits of a uint64 word, used by the compiled search kernels.

The count is defined for zero: trailing_zeros(0) is 64.
"""

from llvmlite import ir
from numba import types
from numba.extending import intrinsic


@intrinsic
def trailing_zeros(typingctx, value):
    if value != types.uint64:
        return None
    signature = types.int64(types.uint64)

    def codegen(context, builder, signature, args):
        return builder.cttz(args[0], ir.Constant(ir.IntType(1), 0))

    return signature, codegen
