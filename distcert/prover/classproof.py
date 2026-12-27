"""Lower bounds from logical strings for codes with one logical qubit, odd-weight logical operators and rowspace(G)
contained in rowspace(H). The layout-5 certificate declares the all-ones vector as the only class row and sampled
strings (strings.sample, or quotient.generate under a symmetry of order three) as class terms, and proves each level
with SPLIT_CLASS and one CLOSE_LP whose weights come from balance or reweight."""

import numpy as np
import igraph as ig
from numba import njit

from .balance import balance
from .front.header_fast import put as emit
from .strings import pair_edges, sample, sparse
from .front.sparse.kernels import leading_zeros
from .fiber_transport import row_words
from . import reweight
from . import quotient


def number(value):
    value = int(value)
    out = bytearray()
    while value >= 128:
        out.append((value & 127) | 128)
        value >>= 7
    out.append(value)
    return out


def numbers(values):
    return b"".join(map(number, values))


def header(data):
    return b"FDLB\x05" + len(data).to_bytes(4, "little") + data


@njit(cache=True)
def contained(words, basis):
    for row in words:
        for word in range(len(row) - 1, -1, -1):
            while row[word]:
                pivot = 64 * word + 63 - leading_zeros(row[word])
                if not basis[pivot, word]:
                    return False
                for idx in range(word + 1):
                    row[idx] ^= basis[pivot, idx]
    return True


@njit(cache=True)
def array_form(ptr, indices):
    data = np.full((len(ptr) - 1, np.max(np.diff(ptr))), -1, np.int32)
    for row in range(len(ptr) - 1):
        for pos in range(ptr[row], ptr[row + 1]):
            data[row, pos - ptr[row]] = indices[pos]
    return data


@njit(cache=True)
def encode_paths(masks, buffer, pos):
    for mask in masks:
        pos = emit(buffer, pos, 1)
        pos = emit(buffer, pos, mask.sum())
        for bit in range(len(mask)):
            if mask[bit]:
                pos = emit(buffer, pos, bit)
    pos = emit(buffer, pos, 0)
    return emit(buffer, pos, 0)


@njit(cache=True)
def encode_terms(masks, start, denominator, weights, buffer):
    pos = emit(buffer, 0, len(masks))
    end = encode_paths(masks, buffer, pos)
    pos = emit(buffer, end, 0x14)
    pos = emit(buffer, pos, 0x21)
    pos = emit(buffer, pos, denominator)
    pos = emit(buffer, pos, len(masks))
    for idx in range(len(masks)):
        pos = emit(buffer, pos, start + idx)
        pos = emit(buffer, pos, weights[idx])
    return end, pos


def rotations(checks):
    bits = len(checks[2]) - 1
    rows = len(checks[0]) - 1
    points = np.repeat(np.arange(bits), np.diff(checks[2]))
    edges = list(zip(points.tolist(), (checks[3] + bits).tolist()))
    graph = ig.Graph(n=bits + rows, edges=edges)
    generators = graph.automorphism_group(color=[0] * bits + [1] * rows)
    for generator in generators[:8]:
        image = np.asarray(generator[:bits])
        twice = image[image]
        if np.all(image[twice] == np.arange(bits)) and np.any(image != twice):
            action = np.asarray(generator[bits:]) - bits
            if np.all(action[action[action]] == np.arange(rows)):
                return np.array([np.arange(bits), image, twice]), np.array([np.arange(rows), action, action[action]])
    return None


def orbit_level(checks, rows, cols, pointers, edges, preamble, ctx, boundary):
    if not (np.max(np.diff(checks[2])) == 3 and rows.shape[1] <= 8 and len(cols) <= 8192):
        return 1
    sym = rotations(checks)
    if sym is None:
        return 1
    sym, cycles = sym
    bits = len(cols)
    counts = np.zeros(bits, np.int32)
    lower = 1
    pool = []
    for amount, fraction in [(152, 0.55), (92, 0.58)]:
        batch = quotient.generate(rows, cols, pointers, edges, sym, cycles, amount, 0.32, counts)
        if not len(batch):
            break
        pool.append(batch)
        lower = price_orbit(np.vstack(pool), sym, fraction, rows, preamble, ctx, lower)
        if lower >= ctx.upper_bound:
            break
    if (
        boundary
        and len(pool) == 2
        and 16 < lower < ctx.upper_bound
        and lower >= 0.55 * ctx.upper_bound
        and ctx.time_left() > 0
    ):
        batch = quotient.generate(rows, cols, pointers, edges, sym, cycles, 556, 0.18, counts)
        if len(batch):
            samples = np.vstack([*pool, batch])
            lower = price_orbit(samples, sym, 0.61, rows, preamble, ctx, lower)
    return lower


def price_orbit(pool, sym, fraction, rows, preamble, ctx, lower):
    bits = pool.shape[1]
    goal = min(ctx.upper_bound - 2, int(fraction * ctx.upper_bound))
    goal -= (goal + 1) % 2
    if goal < lower:
        return lower
    prices, _, _ = quotient.fit(pool, sym, goal)
    masks = np.ascontiguousarray(pool[:, sym].reshape(-1, bits))
    weights = np.repeat(prices, 3)
    ptr, sites = reweight.sparse(masks)
    if len(sites) > 2**22:
        return lower
    coeff, den = reweight.integral(ptr, sites, bits, weights)
    if den > 2**20 or coeff.max() > 2**20 or coeff.min() < 0:
        return lower
    level = min((int(coeff.sum()) - 1) // den, ctx.upper_bound - 2)
    level -= (level + 1) % 2
    if level < lower:
        return lower
    buf = np.empty(5 * len(sites) + 16 * len(masks) + 64, np.uint8)
    end, pos = encode_terms(masks[coeff > 0], len(rows), den, coeff[coeff > 0], buf)
    ctx.proof(header(preamble + buf[:end].tobytes()) + b"\x01" + number(level) + buf[end:pos].tobytes() + b"\x02")
    return level + 2


def prove_strings(checks, stabilizers, basis, ctx, boundary):
    if not contained(row_words(*stabilizers[:2], len(checks[2]) - 1), basis):
        return 1
    rows = array_form(*checks[:2])
    cols = array_form(*checks[2:4])
    pointers, edges = pair_edges(rows, cols)
    bits = len(cols)
    counts = np.zeros(bits)
    preamble = numbers([bits, len(rows), 0, 0, 0, 0, 0, 1, bits]) + numbers(range(bits))
    batches = []
    total = 0
    lower = orbit_level(checks, rows, cols, pointers, edges, preamble, ctx, boundary)
    if lower >= ctx.upper_bound or ctx.time_left() <= 0:
        return lower
    resume = lower >= 0.53 * ctx.upper_bound
    for target, step, fraction in [
        (96, 0.8, 0.46),
        (214, 0.75, 0.54),
        (520, 0.37, 0.58),
        (1050, 0.26, 0.61),
        (3000, 0.19, 0.61),
        (5600, 0.18, 0.61),
    ]:
        if ctx.time_left() <= 0 or bits * target > 200_000_000:
            break
        generated = sample(rows, cols, pointers, edges, target - total, step, counts, 0.0, True)
        if not len(generated):
            break
        batches.append(generated)
        total = target
        if resume and target < 3000:
            continue
        if target == 3000 and lower > int(fraction * ctx.upper_bound):
            return lower
        masks = np.vstack(batches)
        denominator = int(counts.max())
        weights = np.ones(total, np.int64)
        level = min((total - 1) // denominator, ctx.upper_bound - 2)
        goal = min(ctx.upper_bound - 2, int(fraction * ctx.upper_bound))
        goal -= (goal + 1) % 2
        if goal < lower and target < 3000:
            continue
        if target > 3000 and lower > goal:
            break
        if goal >= level and goal > 0:
            if target >= 3000:
                ptr, sites = reweight.sparse(masks)
                initial = np.full(len(masks), (goal + 0.03) / len(masks))
                weights_pg, _, _ = reweight.fit(ptr, sites, bits, goal, 150, 4.8, initial, 0, 1.0)
                coeff, den = reweight.integral(ptr, sites, bits, weights_pg)
            else:
                coeff, den, _ = balance(masks, goal + 0.02, 180)
            if 0 < den <= 2**20 and coeff.min() >= 0 and coeff.max() <= 2**20:
                adjusted = min((int(coeff.sum()) - 1) // den, ctx.upper_bound - 2)
                if adjusted > level:
                    level = adjusted
                    denominator = den
                    masks = masks[coeff > 0]
                    weights = coeff[coeff > 0]
        level -= (level + 1) % 2
        if level < lower:
            continue
        entries = int(counts.sum())
        if entries > 2**22:
            break
        buf = np.empty(5 * entries + 16 * total + 64, dtype=np.uint8)
        end, pos = encode_terms(masks, len(rows), denominator, weights, buf)
        body = header(preamble + buf[:end].tobytes())
        ctx.proof(body + b"\x01" + number(level) + buf[end:pos].tobytes() + b"\x02")
        lower = level + 2
        if lower >= ctx.upper_bound or (target >= 3000 and lower > goal):
            return lower
    return lower


def warmup(ctx):
    array_form(np.arange(4), np.arange(3))
    contained(np.eye(1, dtype=np.uint64), np.eye(1, dtype=np.uint64))
    checks, stabs = ctx.toy_codes()["steane"]
    rows, cols = sparse(checks)
    grows, gcols = sparse(stabs)
    pointers, edges = pair_edges(rows, cols)
    counts = np.zeros(len(cols))
    quotient.warmup(rows, cols, pointers, edges)
    masks = sample(rows, cols, pointers, edges, 8, 1.0, counts, 0.0, True)
    buf = np.empty(4096, np.uint8)
    encode_paths(masks, buf, 0)
    weights, denominator, _ = balance(masks, 1.02, 3)
    encode_terms(masks, len(rows), denominator, weights, buf)
    ptr, sites = reweight.sparse(masks)
    reweight.restrict(ptr, sites, np.arange(len(masks)), np.zeros(len(cols), bool))
    result, _, _ = reweight.fit(ptr, sites, len(cols), 1, 3, 4.8, np.ones(len(masks)), 0, 1.0)
    reweight.integral(ptr, sites, len(cols), result)
