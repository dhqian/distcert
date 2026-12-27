"""Shell checks for check matrices whose rows have one weight between 9 and 12 and contain exactly six qubits of
column weight 3, the other qubits being heavier. compact() detects this structure and returns the number of rows of a
shell check (6 if every row meets some other row in two of its weight-3 qubits, otherwise 7, and 0 without the
structure); build() picks for every row `width` sums of the row and one further row through each weight-3 qubit that
cancel all its weight-3 qubits, for use as extra checks by the packing search."""

import numpy as np
from numba import njit
from .rings import empty


def compact(rlist, clist):
    sizes = rlist[:, 0]
    if not (
        9 <= sizes[0] <= 12
        and sizes.min() == sizes.max()
        and clist[:, 0].min() == 3
        and clist[:, 0].max() > 3
        and len(rlist) * len(clist) <= 8_000_000
    ):
        return 0
    return recurrent(rlist, clist)


@njit(cache=True)
def recurrent(rlist, clist):
    seen = np.full(len(rlist), -1, np.int32)
    short = True
    for row in range(len(rlist)):
        degree = 0
        repeated = False
        for pos in range(1, rlist[row, 0] + 1):
            bit = rlist[row, pos]
            if clist[bit, 0] == 3:
                degree += 1
                for slot in range(1, 4):
                    other = clist[bit, slot]
                    if other != row:
                        repeated |= seen[other] == row
                        seen[other] = row
        if degree != 6:
            return 0
        short &= repeated
    return 6 if short else 7


@njit(cache=True)
def forms(rlist, clist, width, arity):
    rows = len(rlist)
    refs = np.empty((rows * width, 7), np.int32)
    incident = np.zeros((rows, len(clist)), np.uint32)
    bodies = np.zeros((rows * width, rlist.shape[1] * 7 + 1), np.int32)
    tmp = np.zeros(len(clist), np.uint8)
    choices = np.empty((6, 2), np.int32)
    selected = np.empty(7, np.int32)
    variants = np.empty((64, 7), np.int32)
    supports = np.empty((64, bodies.shape[1]), np.int32)
    scores = np.empty(64, np.int32)
    seen = np.zeros(len(clist), np.int32)
    for row in range(rows):
        count = 0
        for slot in range(1, rlist[row, 0] + 1):
            bit = rlist[row, slot]
            if clist[bit, 0] == 3:
                if count >= 6:
                    return False, refs, incident, bodies
                size = 0
                for idx in range(1, 4):
                    other = clist[bit, idx]
                    if other != row:
                        choices[count, size] = other
                        size += 1
                count += 1
        if count != 6:
            return False, refs, incident, bodies
        selected[0] = row
        count = 0
        for step in range(64):
            trial = ((step // 2) * 13) % 32
            if step & 1:
                trial = 63 - trial
            length = 1
            for idx in range(6):
                other = choices[idx, (trial >> idx) & 1]
                for prev in range(1, length):
                    if selected[prev] == other:
                        break
                else:
                    selected[length] = other
                    length += 1
            if length != arity:
                continue
            for other in selected[:length]:
                for slot in range(1, rlist[other, 0] + 1):
                    tmp[rlist[other, slot]] ^= 1
            valid = True
            for slot in range(1, rlist[row, 0] + 1):
                bit = rlist[row, slot]
                if clist[bit, 0] == 3 and tmp[bit]:
                    valid = False
            size = 0
            score = 0
            for other in selected[:length]:
                for slot in range(1, rlist[other, 0] + 1):
                    bit = rlist[other, slot]
                    if tmp[bit]:
                        tmp[bit] = 0
                        size += 1
                        score += 18 if clist[bit, 0] == 3 else 4
                        supports[count, size] = bit
            if not valid:
                continue
            supports[count, 0] = size
            variants[count, :length] = selected[:length]
            scores[count] = score
            count += 1
        if count < width:
            return False, refs, incident, bodies
        seen.fill(0)
        for idx in range(width):
            best = 1 << 30
            winner = -1
            for option in range(count):
                score = scores[option]
                if score >= best:
                    continue
                for pos in range(1, supports[option, 0] + 1):
                    score += seen[supports[option, pos]]
                if score < best:
                    best = score
                    winner = option
            scores[winner] = 1 << 30
            tag = row * width + idx
            refs[tag, :arity] = variants[winner, :arity]
            bodies[tag, 0] = supports[winner, 0]
            for pos in range(1, supports[winner, 0] + 1):
                bit = supports[winner, pos]
                bodies[tag, pos] = bit
                incident[row, bit] |= 1 << idx
                seen[bit] += 3 if clist[bit, 0] == 3 else 1
    return True, refs[:, :arity].copy(), incident, bodies


def build(rlist, clist, width, arity):
    ok, refs, incident, bodies = forms(rlist, clist, width, arity)
    return (refs, incident, bodies, np.empty(0, np.uint8), -100 - width) if ok else empty()
