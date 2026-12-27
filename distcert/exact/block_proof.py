"""Resumable depth-first proof search for one sector, on checks stored in CSR form or packed into 64-bit words.

Prover writes the certificate one level at a time. The root splits by symmetry orbits (SPLIT_SYM) or on a region
(SPLIT_CHECK), and inner nodes branch on the odd check with the fewest free qubits (SPLIT_CHECK), on the orbits of the
free qubits under the generators that preserve the node (SPLIT_SYM), or on a chain of qubits (SPLIT_QUBIT). Nodes are
closed by a lightening stabilizer (CLOSE_STAB), by short-tail completion (CLOSE_TAIL), or by a packing or fractional
packing of odd checks (CLOSE_PACK, CLOSE_LP). Sums of pairs of rows can be declared as extra checks.
"""

from copy import copy
import time
import numpy as np
from . import proof_packed
from numba.extending import register_jitable
from numba import literally, njit
from .binary import basis, compact_orbits, integers, residual, sparse, support, transpose_csr
from .proof_packed import OrbitFrames, orbit_prefix, short_pairs


@njit(cache=True, inline="always")
def emit_integer(buffer, offset, value):
    while value >= 128:
        buffer[offset] = (value & 127) | 128
        offset += 1
        value >>= 7
    buffer[offset] = value
    return offset + 1


def varints(values):
    buffer = bytearray()
    for value in values:
        while value >= 128:
            buffer.append((value & 127) | 128)
            value >>= 7
        buffer.append(value)
    return bytes(buffer)


@njit(cache=True, no_cfunc_wrapper=True)
def fingerprint_columns(row_ptr, row_bits, random_rows, size):
    fingerprints = np.zeros(size, np.uint64)
    for row, value in enumerate(random_rows):
        for pos in range(row_ptr[row], row_ptr[row + 1]):
            fingerprints[row_bits[pos]] ^= value
    return fingerprints


@njit(cache=True, no_cfunc_wrapper=True)
def reorder_supports(row_ptr, row_bits, ranks):
    mapped = ranks[row_bits]
    for row in range(len(row_ptr) - 1):
        mapped[row_ptr[row] : row_ptr[row + 1]].sort()
    return mapped


@njit(cache=True, inline="always")
def freedom(bit, delta, free, degrees, col_ptr, col_rows):
    free[bit] = delta > 0
    for idx in range(col_ptr[bit], col_ptr[bit + 1]):
        degrees[col_rows[idx]] += delta


@njit(cache=True, inline="always")
def toggle(bit, pos, odd, total, col_ptr, col_rows):
    for idx in range(col_ptr[bit], col_ptr[bit + 1]):
        row = col_rows[idx]
        old = pos[row]
        if old < 0:
            pos[row] = total
            odd[total] = row
            total += 1
        else:
            total -= 1
            replacement = odd[total]
            odd[old] = replacement
            pos[replacement] = old
            pos[row] = -1
    return total


@njit(cache=True, inline="always")
def tail_empty(
    row, budget, target, free, row_ptr, row_bits, fingerprints, sorted_fp, sorted_bits, buckets, shift, indexed
):
    for idx in range(row_ptr[row], row_ptr[row + 1]):
        bit = row_bits[idx]
        if not free[bit]:
            continue
        other = fingerprints[bit] ^ target
        if other == 0:
            return False
        if budget == 2:
            if indexed:
                slot = int(other >> np.uint64(shift))
                pos, last = buckets[slot], buckets[slot + 1]
            else:
                pos, last = np.searchsorted(sorted_fp, other), len(sorted_fp)
            while pos < last:
                value = sorted_fp[pos]
                if value > other or (not indexed and value != other):
                    break
                second = sorted_bits[pos]
                if value == other and second != bit and free[second]:
                    return False
                pos += 1
    return True


@register_jitable(cache=True, no_cfunc_wrapper=True)
def fractional(
    odd, odd_count, degrees, row_ptr, row_bits, pack_count, marks, owners, partners, marked_rows, clock, min_degree
):
    for position in range(pack_count):
        partners[position] = -1
    for idx in range(odd_count):
        row = odd[idx]
        if marked_rows[row] == clock or degrees[row] > min_degree + 4:
            continue
        group = -1
        for pos in range(row_ptr[row], row_ptr[row + 1]):
            bit = row_bits[pos]
            if marks[bit] != clock:
                continue
            owner = owners[bit]
            if group >= 0 and owner != group:
                group = -2
                break
            group = owner
        if group < 0:
            continue
        peer = partners[group]
        if peer < 0:
            partners[group] = row
            continue
        pos = row_ptr[row]
        other = row_ptr[peer]
        end = row_ptr[row + 1]
        peer_end = row_ptr[peer + 1]
        while pos < end and other < peer_end:
            bit = row_bits[pos]
            compare = row_bits[other]
            if bit == compare and marks[bit] == clock:
                break
            pos += bit <= compare
            other += compare <= bit
        if pos == end or other == peer_end:
            return group, peer, row
    return -1, -1, -1


@register_jitable(cache=True, no_cfunc_wrapper=True)
def tight_check(odd, odd_count, row_ptr, row_bits, marks, marked_rows, clock, cutoff):
    best = -1
    for idx in range(odd_count):
        row = odd[idx]
        if marked_rows[row] == clock:
            continue
        count = 0
        for pos in range(row_ptr[row], row_ptr[row + 1]):
            count += marks[row_bits[pos]] == clock
            if count >= cutoff:
                break
        if count < cutoff:
            best, cutoff = row, count
            if count == 0:
                break
    return best, cutoff


@register_jitable(cache=True, no_cfunc_wrapper=True)
def ordered_odds(odd, odd_count, degrees, ordered):
    for position in range(odd_count):
        row = odd[position]
        index = position
        while index and degrees[ordered[index - 1]] > degrees[row]:
            ordered[index] = ordered[index - 1]
            index -= 1
        ordered[index] = row


@register_jitable(cache=True, no_cfunc_wrapper=True)
def pair_conflicts(first, second, row_ptr, row_bits, free, marks, clock, ceiling, output):
    left, left_end = row_ptr[first], row_ptr[first + 1]
    right, right_end = row_ptr[second], row_ptr[second + 1]
    width = 0
    while left < left_end or right < right_end:
        bit_left = row_bits[left] if left < left_end else len(free)
        bit_right = row_bits[right] if right < right_end else len(free)
        bit = min(bit_left, bit_right)
        left += bit_left == bit
        right += bit_right == bit
        if free[bit] and (marks[bit] == clock or bit_left == bit_right):
            if width >= ceiling:
                return width + 1
            output[width] = bit
            width += 1
    return width


@register_jitable(cache=True, no_cfunc_wrapper=True)
def tight_pair(odd, odd_count, row_ptr, row_bits, free, marks, marked_rows, clock, maximum, choices, candidates, trial):
    count = 0
    for index in range(odd_count):
        row = odd[index]
        if marked_rows[row] == clock:
            continue
        clashes = 0
        for pos in range(row_ptr[row], row_ptr[row + 1]):
            clashes += marks[row_bits[pos]] == clock
            if clashes > maximum:
                break
        if clashes <= maximum:
            candidates[count] = row
            count += 1
            if count == 12:
                break
    best_width, first, second = maximum + 1, -1, -1
    for index in range(1, count):
        row = candidates[index]
        for other in range(index):
            peer = candidates[other]
            width = pair_conflicts(row, peer, row_ptr, row_bits, free, marks, clock, best_width - 1, trial)
            if width < best_width:
                best_width, first, second = width, row, peer
                for pos in range(width):
                    choices[pos] = trial[pos]
                if width <= 1:
                    return width, first, second
    return best_width, first, second


@njit(cache=True, inline="always")
def emit_pack(buffer, offset, checks, count):
    buffer[offset] = 0x20
    offset = emit_integer(buffer, offset + 1, count)
    for idx in range(count):
        offset = emit_integer(buffer, offset, checks[idx])
    return offset


@njit(cache=True, no_cfunc_wrapper=True)
def advance(packed_mode, arguments, orbit_data=None):
    packed_mode = literally(packed_mode)
    (
        limit,
        work,
        state,
        free,
        included,
        degrees,
        odd_pos,
        odd,
        pick,
        hashes,
        frames,
        cursor,
        lengths,
        tight,
        pack_frames,
        row_ptr,
        row_bits,
        col_ptr,
        col_rows,
        stab_ptr,
        stab_bits,
        stab_source_ptr,
        stab_source,
        inv_ptr,
        inv_stab,
        orbit_ptr,
        orbit_bits,
        fingerprints,
        sorted_fp,
        sorted_bits,
        buckets,
        shift,
        use_fractional,
        use_tight,
        pack_mode,
        scratch,
        marks,
        buffer,
        pack_data,
        coordinates,
    ) = arguments
    packed_rows, packed_free, union = pack_data
    if orbit_data is not None:
        (
            images,
            move_ptr,
            moves,
            orbit_state,
            orbit_counts,
            node_ptr,
            node_bits,
            parents,
            labels,
            members,
            generators,
        ) = orbit_data
    depth, odd_count, clock = state[0], state[1], state[2]
    packed, owners, partners, marked_rows, ordered, conflicts, trials, overlaps = scratch
    incremental = pack_mode & 4 != 0
    indexed = pack_mode & 8 != 0
    offset = 0
    visited = 0
    event = 0
    max_record = 24 + 6 * min(limit, len(degrees))
    if orbit_data is not None:
        max_record = max(max_record, 2 + len(images))
    while visited < work and offset + max_record < len(buffer):
        phase = cursor[depth]
        if phase == -1:
            visited += 1
            budget = limit - depth
            close = False
            tight[depth] = 0
            if orbit_data is not None and depth < len(orbit_counts):
                orbit_counts[depth] = 0
            if depth > 0:
                if budget < 0:
                    close = True
                elif odd_count == 0:
                    event = 2
                    break
                else:
                    close = budget == 0
            if depth == 0 and not close:
                lengths[0] = len(orbit_ptr) - 1
                cursor[0] = 0
                continue
            if not close:
                last = pick[depth]
                for idx in range(inv_ptr[last], inv_ptr[last + 1]):
                    stab = inv_stab[idx]
                    start, end = stab_ptr[stab], stab_ptr[stab + 1]
                    length = end - start
                    if length > 2 * depth:
                        continue
                    if incremental:
                        overlap = overlaps[stab]
                    else:
                        overlap = 0
                        for pos in range(start, end):
                            overlap += included[stab_bits[pos]]
                    if 2 * overlap > length or (2 * overlap == length and not included[stab_bits[start]]):
                        buffer[offset] = 0x24
                        first, end = stab_source_ptr[stab], stab_source_ptr[stab + 1]
                        offset = emit_integer(buffer, offset + 1, end - first)
                        for source in range(first, end):
                            offset = emit_integer(buffer, offset, stab_source[source])
                        close = True
                        break
            if not close:
                row = odd[0]
                smallest = degrees[row]
                for idx in range(1, odd_count):
                    candidate = odd[idx]
                    count = degrees[candidate]
                    if count < smallest:
                        row, smallest = candidate, count
                        if count == 0:
                            break
                if smallest == 0:
                    buffer[offset] = 0x10
                    offset = emit_integer(buffer, offset + 1, row)
                    close = True
                elif budget <= 2 and tail_empty(
                    row,
                    budget,
                    hashes[depth],
                    free,
                    row_ptr,
                    row_bits,
                    fingerprints,
                    sorted_fp,
                    sorted_bits,
                    buckets,
                    shift,
                    indexed,
                ):
                    buffer[offset] = 0x26
                    offset = emit_integer(buffer, offset + 1, row)
                    close = True
                elif odd_count > budget:
                    clock += 1
                    count = 0
                    if packed_mode:
                        union.fill(0)
                    degree_order = pack_mode & 1 and odd_count <= 64 and budget >= 3
                    if degree_order:
                        ordered_odds(odd, odd_count, degrees, ordered)
                    for step in range(odd_count):
                        if degree_order:
                            row_id = ordered[step]
                        else:
                            row_id = row if step == 0 else odd[step - 1]
                            if step and row_id == row:
                                row_id = odd[odd_count - 1]
                        start, end = row_ptr[row_id], row_ptr[row_id + 1]
                        disjoint = True
                        if packed_mode:
                            for word in range(len(union)):
                                if union[word] & packed_rows[row_id, word]:
                                    disjoint = False
                                    break
                        else:
                            for idx in range(start, end):
                                if marks[row_bits[idx]] == clock:
                                    disjoint = False
                                    break
                        if not disjoint:
                            continue
                        packed[count] = row_id
                        count += 1
                        if count > budget:
                            offset = emit_pack(buffer, offset, packed, count)
                            close = True
                            break
                        if packed_mode:
                            for word in range(len(union)):
                                union[word] |= packed_rows[row_id, word] & packed_free[word]
                        else:
                            for idx in range(start, end):
                                bit = row_bits[idx]
                                if free[bit]:
                                    marks[bit] = clock
                                    if use_fractional:
                                        owners[bit] = count - 1
                        if use_fractional or use_tight:
                            marked_rows[row_id] = clock
                    if packed_mode and not close and use_fractional and budget >= 3 and count == budget:
                        for packed_slot in range(count):
                            row_id = packed[packed_slot]
                            for idx in range(row_ptr[row_id], row_ptr[row_id + 1]):
                                bit = row_bits[idx]
                                if free[bit]:
                                    marks[bit] = clock
                                    owners[bit] = packed_slot
                    if not close and use_fractional and budget >= 3 and count == budget:
                        group, peer, extra = fractional(
                            odd,
                            odd_count,
                            degrees,
                            row_ptr,
                            row_bits,
                            count,
                            marks,
                            owners,
                            partners,
                            marked_rows,
                            clock,
                            smallest,
                        )
                        if group >= 0:
                            buffer[offset] = 0x21
                            buffer[offset + 1] = 2
                            offset = emit_integer(buffer, offset + 2, count + 2)
                            for idx in range(count):
                                offset = emit_integer(buffer, offset, packed[idx])
                                buffer[offset] = 1 if idx == group else 2
                                offset += 1
                            offset = emit_integer(buffer, offset, peer)
                            buffer[offset] = 1
                            offset = emit_integer(buffer, offset + 1, extra)
                            buffer[offset] = 1
                            offset += 1
                            close = True
                    if not close and use_tight and budget >= 3 and count == budget and smallest >= 3:
                        if packed_mode:
                            crossing, width = proof_packed.tight_check(
                                odd,
                                odd_count,
                                packed_rows,
                                union,
                                marked_rows,
                                clock,
                                smallest - 1,
                            )
                        else:
                            crossing, width = tight_check(
                                odd, odd_count, row_ptr, row_bits, marks, marked_rows, clock, smallest - 1
                            )
                        if crossing >= 0:
                            if width == 0:
                                packed[count] = crossing
                                offset = emit_pack(buffer, offset, packed, count + 1)
                                close = True
                            else:
                                tight[depth] = count + 1
                                for idx in range(count):
                                    pack_frames[depth, idx] = packed[idx]
                                pack_frames[depth, count] = crossing
                                child = 0
                                for idx in range(row_ptr[crossing], row_ptr[crossing + 1]):
                                    bit = row_bits[idx]
                                    if packed_mode:
                                        occupied = bool(union[bit >> 6] & proof_packed.bit_mask(bit))
                                    else:
                                        occupied = marks[bit] == clock
                                    if occupied:
                                        frames[depth, child] = bit
                                        child += 1
                                lengths[depth] = child
                                cursor[depth] = 0
                                continue
                    if (
                        not close
                        and use_tight
                        and pack_mode & 2
                        and 3 <= budget <= 8
                        and count == budget - 1
                        and smallest >= 3
                    ):
                        if packed_mode:
                            width, first, second = proof_packed.tight_pair(
                                ordered if degree_order else odd,
                                odd_count,
                                packed_rows,
                                packed_free,
                                union,
                                marked_rows,
                                clock,
                                min(3, smallest - 2),
                                frames[depth],
                                conflicts,
                                trials,
                            )
                        else:
                            width, first, second = tight_pair(
                                ordered if degree_order else odd,
                                odd_count,
                                row_ptr,
                                row_bits,
                                free,
                                marks,
                                marked_rows,
                                clock,
                                min(3, smallest - 2),
                                frames[depth],
                                conflicts,
                                trials,
                            )
                        if first >= 0:
                            packed[count], packed[count + 1] = first, second
                            if width == 0:
                                offset = emit_pack(buffer, offset, packed, count + 2)
                                close = True
                            else:
                                tight[depth] = count + 2
                                for idx in range(count + 2):
                                    pack_frames[depth, idx] = packed[idx]
                                lengths[depth] = width
                                cursor[depth] = 0
                                continue
                if not close:
                    if (
                        orbit_data is not None
                        and depth < len(orbit_counts)
                        and budget > 2
                        and smallest >= 3
                        and orbit_state[0] > 0
                    ):
                        orbit_state[0] -= 1
                        orbit_count, used = orbit_prefix(
                            images,
                            move_ptr,
                            moves,
                            free,
                            included,
                            pick,
                            depth,
                            row_bits[row_ptr[row] : row_ptr[row + 1]],
                            smallest,
                            parents,
                            labels,
                            members,
                            generators,
                            node_ptr[depth],
                            node_bits[depth],
                        )
                        if used:
                            orbit_counts[depth] = orbit_count
                            orbit_state[1] += 1
                            buffer[offset] = 0x13
                            offset = emit_integer(buffer, offset + 1, used)
                            for index in range(used):
                                offset = emit_integer(buffer, offset, generators[index])
                            lengths[depth] = orbit_count
                            cursor[depth] = 0
                            continue
                    buffer[offset] = 0x10
                    offset = emit_integer(buffer, offset + 1, row)
                    count = 0
                    for idx in range(row_ptr[row], row_ptr[row + 1]):
                        bit = row_bits[idx]
                        if free[bit]:
                            frames[depth, count] = bit
                            count += 1
                    lengths[depth] = count
                    cursor[depth] = 0
                    continue
            lengths[depth] = 0
            cursor[depth] = 0
        elif phase < lengths[depth]:
            if depth == 0:
                if phase:
                    for idx in range(orbit_ptr[phase - 1] + 1, orbit_ptr[phase]):
                        freedom(orbit_bits[idx], -1, free, degrees, col_ptr, col_rows)
                        if packed_mode:
                            proof_packed.set_free(packed_free, orbit_bits[idx], False)
                bit = orbit_bits[orbit_ptr[phase]]
            elif orbit_data is not None and depth < len(orbit_counts) and orbit_counts[depth]:
                if phase:
                    for index in range(node_ptr[depth, phase - 1] + 1, node_ptr[depth, phase]):
                        bit = node_bits[depth, index]
                        freedom(bit, -1, free, degrees, col_ptr, col_rows)
                        if packed_mode:
                            proof_packed.set_free(packed_free, bit, False)
                bit = node_bits[depth, node_ptr[depth, phase]]
            else:
                bit = frames[depth, phase]
                if tight[depth]:
                    visited += phase > 0
                    buffer[offset] = 0x12
                    offset = emit_integer(buffer, offset + 1, coordinates[bit])
            freedom(bit, -1, free, degrees, col_ptr, col_rows)
            if packed_mode:
                proof_packed.set_free(packed_free, bit, False)
            included[bit] = True
            if incremental:
                for index in range(inv_ptr[bit], inv_ptr[bit + 1]):
                    overlaps[inv_stab[index]] += 1
            odd_count = toggle(bit, odd_pos, odd, odd_count, col_ptr, col_rows)
            cursor[depth] += 1
            depth += 1
            pick[depth] = bit
            hashes[depth] = hashes[depth - 1] ^ fingerprints[bit]
            cursor[depth] = -1
        else:
            if depth == 0:
                event = 1
                break
            if tight[depth]:
                visited += 1
                offset = emit_pack(buffer, offset, pack_frames[depth], tight[depth])
            if orbit_data is not None and depth < len(orbit_counts) and orbit_counts[depth]:
                for index in range(node_ptr[depth, lengths[depth] - 1] + 1):
                    bit = node_bits[depth, index]
                    freedom(bit, 1, free, degrees, col_ptr, col_rows)
                    if packed_mode:
                        proof_packed.set_free(packed_free, bit, True)
            else:
                for idx in range(lengths[depth]):
                    freedom(frames[depth, idx], 1, free, degrees, col_ptr, col_rows)
                    if packed_mode:
                        proof_packed.set_free(packed_free, frames[depth, idx], True)
            bit = pick[depth]
            included[bit] = False
            if incremental:
                for index in range(inv_ptr[bit], inv_ptr[bit + 1]):
                    overlaps[inv_stab[index]] -= 1
            odd_count = toggle(bit, odd_pos, odd, odd_count, col_ptr, col_rows)
            depth -= 1
    state[0], state[1], state[2] = depth, odd_count, clock
    return event, visited, offset


@njit(cache=True, no_cfunc_wrapper=True)
def advance_csr(arguments):
    return advance(False, arguments)


@njit(cache=True, no_cfunc_wrapper=True)
def advance_packed(arguments):
    return advance(True, arguments)


@njit(cache=True, no_cfunc_wrapper=True)
def advance_packed_orbits(arguments, orbit_data):
    return advance(True, arguments, orbit_data)


class Prover:
    """Resumable proof search for one sector.

    start writes the header (if not yet written) and opens a level, work advances the search by a number of nodes and
    passes the records to ctx.proof, and abort ends an unfinished level. A nontrivial logical found by the search is
    reported to on_witness and ends the level with ABORT.
    """

    def __init__(
        self,
        sector,
        check,
        stabilizers,
        permutations=(),
        *,
        seed=0,
        on_witness=None,
        g_rows=None,
        g_basis=None,
        check_pairs=False,
        stab_pairs=False,
        use_fractional=False,
        use_tight=False,
        h_rows=None,
        h_basis=None,
        opening_sector=None,
        region=None,
        pack_mode=0,
        packed=False,
        coordinates=None,
    ):
        self.sector = sector
        self.size = check.shape[1]
        self.on_witness = on_witness
        self.witness = None
        self.use_tight = use_tight
        self.coordinates = np.arange(self.size, dtype=np.int32) if coordinates is None else coordinates
        self.ranks = None if coordinates is None else np.argsort(coordinates).astype(np.int32)
        rng = np.random.default_rng(seed)
        if opening_sector is not None:
            from .binary import integer

            checks = opening_sector.checks
            stabs = opening_sector.stabs
            self.parity = None if opening_sector.parity < 0 else opening_sector.parity
            self.gbasis = {int(pivot): integer(row) for pivot, row in zip(stabs.pivots, stabs.basis)}
            hrows = [integer(row) for row in checks.words] if check_pairs else None
            grows = [integer(row) for row in stabs.words] if stab_pairs else None
            nrows = len(checks.rows) - 1
        else:
            grows = integers(stabilizers) if g_rows is None else g_rows
            self.gbasis = basis(grows) if g_basis is None else g_basis
            all_ones = (1 << self.size) - 1
            hrows = integers(check) if h_rows is None else h_rows
            hbasis = basis(hrows) if h_basis is None else h_basis
            logicals = self.size - len(hbasis) - len(self.gbasis)
            if not residual(all_ones, hbasis):
                self.parity = 0
            elif logicals == 1 and not any(row.bit_count() % 2 for row in grows):
                self.parity = 1
            else:
                self.parity = None
            nrows = len(hrows)
        self.left_pivots = opening_sector is not None
        extra = short_pairs(hrows, self.size, rng, nrows) if check_pairs else []
        if opening_sector is not None:
            self.row_ptr, row_bits, col_ptr, col_rows = checks.adjacency
            if extra:
                extra_ptr, extra_bits = sparse([support(row) for row, _ in extra])
                self.row_ptr = np.concatenate((self.row_ptr, self.row_ptr[-1] + extra_ptr[1:]))
                row_bits = np.concatenate((row_bits, extra_bits))
                col_ptr, col_rows = transpose_csr(self.row_ptr, row_bits, self.size)
        else:
            self.row_ptr, row_bits = sparse([support(row) for row in hrows] + [support(row) for row, _ in extra])
            col_ptr, col_rows = transpose_csr(self.row_ptr, row_bits, self.size)
        if opening_sector is not None and not stab_pairs:
            stab_ptr, stab_bits, inv_ptr, inv_stab = stabs.adjacency
            stab_source_ptr = np.arange(len(stab_ptr), dtype=np.int32)
            stab_source = stab_source_ptr[:-1]
        else:
            moves = [(row, (idx,)) for idx, row in enumerate(grows) if 0 < row.bit_count() <= 32]
            if stab_pairs:
                moves += [
                    (row, src) for row, src in short_pairs(grows, self.size, rng, len(grows)) if row.bit_count() <= 32
                ]
            stab_ptr, stab_bits = sparse([support(row) for row, _ in moves])
            stab_source_ptr, stab_source = sparse([src for _, src in moves])
            inv_ptr, inv_stab = transpose_csr(stab_ptr, stab_bits, self.size)
        if opening_sector is None:
            fp = fingerprint_columns(self.row_ptr, row_bits, rng.bit_generator.random_raw(nrows), self.size)
            idx = np.argsort(fp).astype(np.int32)
            fingerprint_data = fp, fp[idx], idx
        else:
            fingerprint_data = opening_sector.fingerprints
        if self.ranks is not None:
            row_bits = reorder_supports(self.row_ptr, row_bits, self.ranks)
            col_ptr, col_rows = transpose_csr(self.row_ptr, row_bits, self.size)
            stab_bits = reorder_supports(stab_ptr, stab_bits, self.ranks)
            inv_ptr, inv_stab = transpose_csr(stab_ptr, stab_bits, self.size)
            fingerprints, sorted_fp, sorted_bits = fingerprint_data
            fingerprint_data = fingerprints[self.coordinates], sorted_fp, self.ranks[sorted_bits]
            if region is not None:
                region = np.sort(self.ranks[region])
        shift = 64 - max(4, min(13, max(1, self.size).bit_length()))
        cuts = np.arange(1 << (64 - shift), dtype=np.uint64) << np.uint64(shift)
        buckets = np.append(np.searchsorted(fingerprint_data[1], cuts), self.size).astype(np.int32)
        count = len(self.row_ptr) - 1
        self.advance = advance_packed if packed else advance_csr
        self.orbit_frames = None
        words = (self.size + 63) // 64 if packed else 0
        rows = proof_packed.pack_checks(self.row_ptr, row_bits, words) if packed else np.empty((0, 0), np.uint64)
        self.pack_data = rows, np.empty(words, np.uint64), np.empty(words, np.uint64)
        scratch = (
            np.empty(count, np.int32),
            np.empty(self.size, np.int32),
            np.empty(count, np.int32),
            np.zeros(count, np.int64),
            np.empty(count, np.int32),
            np.empty(12, np.int32),
            np.empty(3, np.int32),
            np.zeros(len(stab_ptr) - 1, np.int32),
        )
        self.arrays = (
            self.row_ptr,
            row_bits,
            col_ptr,
            col_rows,
            stab_ptr,
            stab_bits,
            stab_source_ptr,
            stab_source,
            inv_ptr,
            inv_stab,
            *fingerprint_data,
            buckets,
            shift,
            use_fractional,
            use_tight,
            pack_mode,
            scratch,
            np.zeros(self.size, np.int64),
            np.empty(1 << 17, np.uint8),
        )
        self.max_row = max(1, int(np.diff(self.row_ptr).max(initial=0)))
        self.region = region
        self.original_rows = nrows
        self.extra_checks = varints((len(extra),)) + b"".join(varints((len(src), *src)) for _, src in extra)
        self.set_header_checks()
        self.region_id = count
        self.permutations = None
        self.active = False
        self.lower = 0
        self.level = -1
        self.nodes = 0
        self.spent = 0.0
        self.configure_root(permutations)

    def set_header_checks(self):
        self.header_checks = varints((self.size, self.original_rows, int(self.ranks is not None)))
        if self.ranks is not None:
            self.header_checks += varints(self.coordinates)
        self.header_checks += self.extra_checks

    def sample(self, level, max_nodes, stop):
        if self.active:
            raise RuntimeError("finish or abort the active layer before sampling")

        class Meter:
            size = 0

            def proof(self, sector, data):
                self.size += len(data)

        meter = Meter()
        probe = copy(self)
        probe.header = b""
        probe.on_witness = None
        probe.start(meter, level)
        while probe.active and probe.nodes < max_nodes and time.perf_counter() < stop:
            probe.work(meter, min(2048, max_nodes - probe.nodes))
        return not probe.active and probe.witness is None, probe.nodes, meter.size

    def configure_root(self, permutations):
        """Set the symmetry generators for the root of the following levels and rebuild the certificate header.

        Bounds already proved are kept. If a region with fewer qubits than there are orbits is set, the root splits on
        that region instead (layout 4 header).
        """
        if self.active:
            raise RuntimeError("finish or abort the active layer before changing its root")
        permutations = tuple(tuple(row) for row in np.asarray(permutations, np.int32).tolist())
        if self.permutations == permutations:
            return
        self.orbit_frames = None
        self.permutations = permutations
        ordered_generators = (
            tuple(self.ranks[np.asarray(img)[self.coordinates]] for img in permutations)
            if self.ranks is not None
            else permutations
        )
        self.ordered_generators = ordered_generators
        self.orbits = compact_orbits(ordered_generators, self.size)
        layout = b"\x03"
        region_data = b""
        self.root_record = b"\x13" + varints((len(permutations), *range(len(permutations))))
        if self.region is not None and 0 < len(self.region) < len(self.orbits[0]) - 1:
            self.orbits = np.arange(len(self.region) + 1, dtype=np.int32), self.region
            permutations = ()
            layout = b"\x04"
            region_data = varints((1, len(self.region), *self.coordinates[self.region]))
            self.root_record = b"\x10" + varints((self.region_id,))
        header = self.header_checks + varints((len(permutations),))
        header += b"".join(varints(img) for img in permutations) + b"\x00" + region_data
        self.header = b"FDLB" + layout + len(header).to_bytes(4, "little") + header

    def enable_orbit_prefixes(self, max_depth=6, max_probes=128):
        if self.active or self.advance is not advance_packed or self.root_record[0] != 0x13:
            raise ValueError("orbit prefixes require an inactive packed prover with a symmetry root")
        self.orbit_frames = OrbitFrames(self.ordered_generators, max_depth, max_probes)

    def nontrivial(self, vector):
        if not self.left_pivots:
            return bool(residual(vector, self.gbasis))
        while vector:
            pivot = (vector & -vector).bit_length() - 1
            row = self.gbasis.get(pivot)
            if row is None:
                return True
            vector ^= row
        return False

    def start(self, ctx, level):
        if self.active or not 0 <= level <= self.size:
            raise ValueError("start requires an inactive prover and a level between 0 and n")
        self.level = level
        self.nodes = 0
        self.spent = 0.0
        self.witness = None
        depth = max(2, level + 1)
        size, rows = self.size, len(self.row_ptr) - 1
        self.arrays[-2].fill(0)
        self.arrays[-3][3].fill(0)
        self.arrays[-3][-1].fill(0)
        self.pack_data[1].fill(np.uint64(0xFFFFFFFFFFFFFFFF))
        if self.orbit_frames is not None:
            self.orbit_frames.reset()
        self.search = (
            np.zeros(3, np.int64),
            np.ones(size, np.bool_),
            np.zeros(size, np.bool_),
            np.diff(self.row_ptr),
            np.full(rows, -1, np.int32),
            np.empty(rows, np.int32),
            np.empty(depth, np.int32),
            np.zeros(depth, np.uint64),
            np.empty((depth, self.max_row), np.int32),
            np.full(depth, -1, np.int32),
            np.empty(depth, np.int32),
            np.zeros(depth, np.int32),
            np.empty((depth, min(level + 1, rows) if self.use_tight else 0), np.int32),
        )
        ctx.proof(self.sector, self.header + b"\x01" + varints((level,)) + (self.root_record if size else b""))
        self.header = b""
        self.active = True

    def abort(self, ctx):
        if self.active:
            ctx.proof(self.sector, b"\x03")
            self.active = False

    def work(self, ctx, steps):
        if not self.active:
            return
        arguments = (
            self.level,
            steps,
            *self.search,
            *self.arrays[:10],
            *self.orbits,
            *self.arrays[10:],
            self.pack_data,
            self.coordinates,
        )
        if self.orbit_frames is None:
            event, visited, offset = self.advance(arguments)
        else:
            event, visited, offset = advance_packed_orbits(arguments, self.orbit_frames.data)
        self.nodes += visited
        payload = self.arrays[-1][:offset].tobytes()
        if event == 1:
            ctx.proof(self.sector, payload + b"\x02")
            self.active = False
            bound = self.level + (2 if self.level % 2 == self.parity else 1)
            self.lower = max(self.lower, bound)
        elif event == 2:
            state, _, _, _, _, _, pick, _, _, cursor, lengths, _, _ = self.search
            size = int(state[0])
            vector = sum(1 << int(self.coordinates[bit]) for bit in pick[1 : size + 1])
            if self.nontrivial(vector):
                self.witness = support(vector)
                if self.on_witness is not None:
                    self.on_witness(self.witness)
                ctx.proof(self.sector, payload + b"\x03")
                self.active = False
            else:
                if payload:
                    ctx.proof(self.sector, payload)
                cursor[size] = 0
                lengths[size] = 0
        elif payload:
            ctx.proof(self.sector, payload)

    def next_level(self, upper):
        if not self.lower:
            candidate = 1 if self.parity == 1 else 2
        else:
            candidate = self.lower
        candidate = min(candidate, upper - 1)
        if self.parity is not None and candidate % 2 != self.parity:
            candidate -= 1
        return max(0, candidate)


def warmup_proof():
    """Compile the proof kernels on a small example."""

    class Sink:
        def proof(self, sector, payload):
            pass

    check = np.array([[1, 1, 0, 0], [0, 1, 1, 0]], np.uint8)
    stabs = np.empty((0, 4), np.uint8)
    sink = Sink()
    prover = Prover(
        "X",
        check,
        stabs,
        check_pairs=True,
        use_tight=True,
        pack_mode=14,
        packed=True,
        coordinates=np.array([2, 0, 3, 1], np.int32),
    )
    prover.start(sink, 2)
    prover.work(sink, 64)
    prover.abort(sink)
    prover.configure_root((np.arange(check.shape[1], dtype=np.int32),))
    prover.enable_orbit_prefixes()
    prover.start(sink, 2)
    prover.work(sink, 64)
