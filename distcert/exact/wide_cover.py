"""Proof search for one sector of a code in which some qubit lies in at least 64 checks of one type.

images finds symmetry generators of the code: from a hierarchy of blocks (sets of qubits joined by the checks, taken
in order of increasing weight), whose isomorphic children give cyclic shifts and swaps that are kept if they preserve
both row spaces, or else from the automorphism group of the coloured Tanner graph. try_cover runs block_proof.Prover
with these generators level by level.
"""

from dataclasses import dataclass
from time import thread_time
import numpy as np
import time
from . import block_proof
from . import proof_packed
from .binary import support, integers, basis, residual


@dataclass
class Block:
    bits: list
    children: list


def hierarchy(rows, size):
    parents = list(range(size))
    blocks = {bit: Block([bit], []) for bit in range(size)}
    by_weight = {}
    for word in rows:
        if word:
            by_weight.setdefault(word.bit_count(), []).append(support(word))

    def find(bit):
        while parents[bit] != bit:
            parents[bit] = parents[parents[bit]]
            bit = parents[bit]
        return bit

    for weight in sorted(by_weight):
        for row in by_weight[weight]:
            root = find(row[0])
            for bit in row[1:]:
                parents[find(bit)] = root
        groups = {}
        for bit, block in blocks.items():
            groups.setdefault(find(bit), []).append(block)
        blocks = {
            bit: group[0]
            if len(group) == 1
            else Block(
                sorted(qubit for child in group for qubit in child.bits), sorted(group, key=lambda child: child.bits[0])
            )
            for bit, group in groups.items()
        }
        if len(blocks) == 1:
            return next(iter(blocks.values()))
    return None


def aligned_children(block, checks, stabilizers, deadline):
    import igraph

    children = block.children
    width = len(children[0].bits)
    owners = {bit: index for index, child in enumerate(children) for bit in child.bits}
    profiles = dict.fromkeys(block.bits, 0)
    crossing = 0

    def partition(rows):
        nonlocal crossing
        local = [[] for _ in children]
        for word in rows:
            if not word:
                continue
            bits = support(word)
            owner = owners[bits[0]]
            if all(owners[bit] == owner for bit in bits):
                local[owner].append(word)
            else:
                for bit in bits:
                    profiles[bit] |= 1 << crossing
                crossing += 1
        return local

    own_h, own_g = partition(checks), partition(stabilizers)
    first = sorted(profiles[bit] for bit in children[0].bits)
    if any(sorted(profiles[bit] for bit in child.bits) != first for child in children[1:]):
        return None
    colors = {value: index + 2 for index, value in enumerate(sorted(set(first)))}

    maps = []
    for index, child in enumerate(children):
        if thread_time() >= deadline:
            return None
        ranks = {bit: rank for rank, bit in enumerate(child.bits)}
        rows_h, rows_g = own_h[index], own_g[index]
        edges = [(ranks[bit], width + row) for row, word in enumerate(rows_h + rows_g) for bit in support(word)]
        graph = igraph.Graph(n=width + len(rows_h) + len(rows_g), edges=edges)
        color = [colors[profiles[bit]] for bit in child.bits] + [0] * len(rows_h) + [1] * len(rows_g)
        permutation = graph.canonical_permutation(color=color)
        order = np.argsort(permutation)
        signature = (
            tuple(color[vertex] for vertex in order),
            tuple(sorted(tuple(sorted((permutation[left], permutation[right]))) for left, right in edges)),
        )
        if not maps:
            anchor_order = order
            anchor_signature = signature
        elif signature != anchor_signature:
            return None
        image = np.empty(width, np.int32)
        columns = anchor_order < width
        image[anchor_order[columns]] = np.asarray(child.bits, np.int32)[order[columns]]
        maps.append(image)
    return maps, own_h[0], own_g[0]


def block_images(block, checks, stabilizers, size, deadline, cap):
    children = block.children
    if not children or len({len(child.bits) for child in children}) != 1 or thread_time() >= deadline:
        return [], []
    aligned = aligned_children(block, checks, stabilizers, deadline)
    if aligned is None:
        return [], []
    maps, rows_h, rows_g = aligned
    identity = np.arange(size, dtype=np.int32)
    cycle = identity.copy()
    for index, source in enumerate(maps):
        cycle[source] = maps[(index + 1) % len(maps)]
    sub_cycles, sub_swaps = block_images(children[0], rows_h, rows_g, size, deadline, cap)

    def lift(image):
        relative = np.searchsorted(maps[0], image[maps[0]])
        lifted = identity.copy()
        for mapping in maps:
            lifted[mapping] = mapping[relative]
        return lifted

    swaps = []
    for hub in range(len(maps) - 1, 0, -1):
        for peer in range(hub - 1, -1, -1):
            if len(swaps) >= cap or thread_time() >= deadline:
                break
            first, second = maps[hub], maps[peer]
            image = identity.copy()
            image[first], image[second] = second, first
            swaps.append(image)
        if len(swaps) >= cap or thread_time() >= deadline:
            break
    return [cycle, *map(lift, sub_cycles)], [swaps, *([lift(image) for image in group] for group in sub_swaps)]


def warmup():
    proof_packed.warmup()
    block_proof.warmup_proof()


def images(check, stabilizers):
    rows, stabs = integers(check), integers(stabilizers)
    n = check.shape[1]
    root = hierarchy(rows + stabs, n)
    order, generators = None, []
    if root and root.children and root.children[0].children:
        cycles, swaps = block_images(root, rows, stabs, n, time.thread_time() + 0.2, 24)
        candidates = cycles + [a for group in zip(*swaps) for a in group] if swaps else cycles
        h, g = basis(rows), basis(stabs)
        for image in candidates[:24]:
            if not np.array_equal(np.sort(image), np.arange(n)):
                continue
            if all(
                not residual(sum(1 << int(image[q]) for q in support(row)), pivots)
                for records, pivots in [(rows, h), (stabs, g)]
                for row in records
            ):
                generators.append(image)

        def ordered(block):
            if not block.children:
                return block.bits
            return [q for child in block.children for q in ordered(child)]

        order = np.asarray(ordered(root), dtype=np.int32)
    if len(generators) < 2:
        import igraph as ig

        edges = []
        for offset, mat in ((n, check), (n + len(check), stabilizers)):
            i, j = np.nonzero(mat)
            edges.extend(zip(j.tolist(), (i + offset).tolist()))
        colors = [0] * n + [1] * len(check) + [2] * len(stabilizers)
        graph = ig.Graph(n=len(colors), edges=edges)
        generators = [np.array(gen[:n], dtype=np.int32) for gen in graph.automorphism_group(color=colors)[:24]]
    return generators, order


class Stream:
    def __init__(self, ctx):
        self.ctx = ctx

    def proof(self, sector, data):
        self.ctx.proof(data)


def try_cover(x, z, ctx):
    h, g = (z, x) if ctx.sector == "X" else (x, z)
    n = h.shape[1]
    if h.sum(axis=0).max(initial=0) < 64 and g.sum(axis=0).max(initial=0) < 64:
        return False
    if n - len(h) - len(g) <= 1 or n > 24 * 64:
        return False
    gens, order = images(h, g)
    prover = block_proof.Prover(
        ctx.sector,
        h,
        g,
        gens,
        packed=True,
        seed=ctx.seed,
        check_pairs=True,
        use_tight=True,
        pack_mode=14,
        coordinates=order,
        on_witness=ctx.submit,
    )
    if order is not None and len(gens) >= 2:
        prover.enable_orbit_prefixes()
    stream = Stream(ctx)
    ctx.log("block fallback", ctx.sector, len(gens), order is not None)
    while ctx.time_left() > 0.008 and prover.lower < ctx.upper_bound:
        target = prover.next_level(ctx.upper_bound)
        prover.start(stream, target)
        while prover.active and ctx.time_left() > 0.008:
            prover.work(stream, 4096)
        if prover.active:
            prover.abort(stream)
            break
        if prover.witness is not None:
            break
    return True
