"""Qubit bit sets of the rows8 search. masks() stores every row and ring check as a bit vector over the qubits in
priority order; overlaps() and include() test a row against, and add its free qubits to, the set of qubits used by
a packing, with LLVM intrinsics that process 16 words per step."""

import numpy as np
from numba import njit, types
from numba.extending import intrinsic
from llvmlite import ir


def vector_op(writing):
    @intrinsic
    def operate(typingctx, matrix, row, busy, free):
        signature = types.boolean(matrix, row, busy, free)

        def codegen(context, builder, sig, args):
            table = context.make_array(matrix)(context, builder, args[0])
            filled = context.make_array(busy)(context, builder, args[2])
            available = context.make_array(free)(context, builder, args[3])
            word = ir.IntType(64)
            vector = ir.VectorType(word, 8)
            zero = word(0)
            length = builder.extract_value(filled.shape, 0)
            ident = context.cast(builder, args[1], row, types.int64)
            start = builder.gep(table.data, [builder.mul(ident, length)])
            before = builder.block
            body = builder.append_basic_block("vector_body")
            done = builder.append_basic_block("vector_done")
            builder.branch(body)
            builder.position_at_end(body)
            index = builder.phi(word)
            index.add_incoming(zero, before)
            if not writing:
                accu = builder.phi(vector)
                accu.add_incoming(ir.Constant(vector, None), before)

            def offset(ptr):
                return builder.bitcast(builder.gep(ptr, [index]), vector.as_pointer())

            updated = None
            for slot in range(2):

                def shifted(ptr):
                    return builder.gep(offset(ptr), [word(slot)])

                target = shifted(filled.data)
                previous = builder.load(target, align=8)
                load = builder.load(shifted(start), align=8)
                if writing:
                    mask = builder.load(shifted(available.data), align=8)
                    builder.store(builder.or_(previous, builder.and_(mask, load)), target, align=8)
                else:
                    updated = builder.or_(accu if slot == 0 else updated, builder.and_(previous, load))
            if not writing:
                accu.add_incoming(updated, body)
            next_index = builder.add(index, word(16))
            index.add_incoming(next_index, body)
            builder.cbranch(builder.icmp_unsigned("<", next_index, length), body, done)
            builder.position_at_end(done)
            if writing:
                return ir.IntType(1)(0)
            result = zero
            for lane in range(8):
                result = builder.or_(result, builder.extract_element(updated, word(lane)))
            return builder.icmp_unsigned("!=", result, zero)

        return signature, codegen

    return operate


_overlaps = vector_op(False)
_include = vector_op(True)


@njit(cache=True)
def masks(rows, terms, order):
    words = ((len(order) + 1023) // 1024) * 16
    offsets = np.empty(len(order), np.int32)
    values = np.empty(len(order), np.uint64)
    for rank in range(len(order)):
        bit = order[rank]
        offsets[bit] = rank >> 6
        values[bit] = np.uint64(1) << np.uint64(rank & 63)
    length = (len(rows) + len(terms)) * words
    storage = np.zeros(length + 2 * words + 7, np.uint64)
    offset = (-storage.ctypes.data // 8) & 7
    data = storage[offset : offset + length + 2 * words]
    table = data[:length].reshape(-1, words)
    for row in range(len(rows)):
        for slot in range(1, rows[row, 0] + 1):
            bit = rows[row, slot]
            table[row, offsets[bit]] |= values[bit]
    for index in range(len(terms)):
        for slot in range(1, terms[index, 0] + 1):
            source = terms[index, slot]
            for word in range(words):
                table[len(rows) + index, word] ^= table[source, word]
    return offsets, values, table, data[length : length + words], data[length + words :]


@njit(cache=True, inline="always")
def overlaps(table, row, busy):
    return _overlaps(table, row, busy, busy)


@njit(cache=True, inline="always")
def include(table, row, busy, free):
    _include(table, row, busy, free)


@njit(cache=True, _nrt=False)
def prepare(fixed, offsets, values, free):
    free[:] = np.uint64(0)
    for bit in range(len(fixed)):
        if fixed[bit] == 0:
            free[offsets[bit]] |= values[bit]
