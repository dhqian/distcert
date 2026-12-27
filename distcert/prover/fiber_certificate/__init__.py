"""Least weights of the projected codes of the fiber certificates (CLOSE_PROJ).

projected_distances(pd) runs through the nonzero words of the projected code in Gray-code order and returns, for every
vector a of pd["avecs"], the least weight of a word whose coordinates in the basis have odd inner product with a;
fiber_stage uses these values as the projection terms of its certificate."""


def projected_distances(pd):
    k = pd["rank"]
    basis = [sum(1 << j for j, c in enumerate(pd["columns"]) if c >> i & 1) for i in range(k)]
    mins = [len(pd["groups"]) + 1] * len(pd["avecs"])
    word = 0
    for j in range(1, 1 << k):
        word ^= basis[(j & -j).bit_length() - 1]
        gray = j ^ (j >> 1)
        weight = word.bit_count()
        for i, a in enumerate(pd["avecs"]):
            if (gray & a).bit_count() & 1 and weight < mins[i]:
                mins[i] = weight
    return mins
