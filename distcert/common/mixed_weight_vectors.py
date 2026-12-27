"""LLVM intrinsics for bit-vector operations on rows of packed masks, used by the mixed_weight packing searches.

Each operation reads row `check` (or rows `check` XOR `other`) of a C-contiguous uint64 array with 12 or 20 words
per row, four words at a time. disjoint* test whether it is disjoint from `load`, occupy* toggle its intersection
with `free` into `load`, and intersection returns the OR of the words of its intersection with `load`.
"""

from llvmlite import ir
from numba import types
from numba.extending import intrinsic


def generate_pair(update, paired, width=12):
    @intrinsic
    def operation(typingctx, load, free, masks, check, other):
        def codegen(context, builder, signature, args):
            load_ptr, free_ptr, mask_ptr = [
                context.make_array(kind)(context, builder, value=arg).data
                for kind, arg in zip(signature.args[:3], args[:3])
            ]
            integer = ir.IntType(64)
            vector = ir.VectorType(integer, 4)
            zero = ir.Constant(vector, [0] * 4)
            left = builder.mul(
                context.cast(builder, args[3], signature.args[3], types.int64), ir.Constant(integer, width)
            )
            right = builder.mul(
                context.cast(builder, args[4], signature.args[4], types.int64), ir.Constant(integer, width)
            )

            def pointer(base, position):
                return builder.bitcast(builder.gep(base, [position]), vector.as_pointer())

            accum = zero
            for start in range(0, width, 4):
                offset = ir.Constant(integer, start)
                piece = builder.load(pointer(mask_ptr, builder.add(left, offset)), align=8)
                if paired:
                    second = builder.load(pointer(mask_ptr, builder.add(right, offset)), align=8)
                    piece = builder.xor(piece, second)
                target = pointer(load_ptr, offset)
                current = builder.load(target, align=8)
                if update:
                    avail = builder.load(pointer(free_ptr, offset), align=8)
                    builder.store(builder.xor(current, builder.and_(piece, avail)), target, align=8)
                else:
                    accum = builder.or_(accum, builder.and_(current, piece))
            if update is None:
                result = ir.Constant(integer, 0)
                for lane in range(4):
                    result = builder.or_(result, builder.extract_element(accum, ir.Constant(integer, lane)))
                return result
            total = builder.bitcast(accum, ir.IntType(256))
            return builder.icmp_unsigned("==", total, ir.Constant(total.type, 0))

        result_type = types.uint64 if update is None else types.boolean
        return result_type(load, free, masks, check, other), codegen

    return operation


disjoint = generate_pair(False, False)
disjoint_pair = generate_pair(False, True)
occupy = generate_pair(True, False)
occupy_pair = generate_pair(True, True)
intersection = generate_pair(None, False)
wide_disjoint = generate_pair(False, False, 20)
wide_disjoint_pair = generate_pair(False, True, 20)
wide_occupy = generate_pair(True, False, 20)
wide_occupy_pair = generate_pair(True, True, 20)
wide_intersection = generate_pair(None, False, 20)


@intrinsic
def trailing(typingctx, word):
    def codegen(context, builder, signature, args):
        return builder.cttz(args[0], ir.Constant(ir.IntType(1), 0))

    return types.int64(word), codegen
