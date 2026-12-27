"""Column orders for the information sets of the upper-bound search.

local_order traverses the Tanner graph breadth-first or depth-first from random qubits, optionally reversed.
OrderRace chooses between such traversals and spectral orders by their recent results. component_masks and
parity_useful serve the optional component and even-subcode information sets of driver.
"""

import numpy as np
from numba import njit


@njit(cache=True)
def local_order(ri, rl, ci, cl, n, mode):
    seen = np.zeros(n, np.uint8)
    used = np.zeros(len(rl), np.uint8)
    queue = np.empty(n, np.int64)
    head = 0
    tail = 0
    while tail < n or (mode >= 2 and head < tail):
        if head == tail:
            q = np.random.randint(n)
            while seen[q]:
                q = np.random.randint(n)
            queue[tail] = q
            tail += 1
            seen[q] = 1
        if mode >= 2:
            last = tail - 1
            queue[head], queue[last] = queue[last], queue[head]
        q = queue[head]
        head += 1
        degree = cl[q]
        start = np.random.randint(max(1, degree))
        for z in range(degree):
            i = ci[q, (start + z) % degree]
            if used[i]:
                continue
            used[i] = 1
            length = rl[i]
            shift = np.random.randint(max(1, length))
            for t in range(length):
                p = ri[i, (shift + t) % length]
                if not seen[p]:
                    seen[p] = 1
                    queue[tail] = p
                    tail += 1
    if mode % 2:
        return queue[::-1].copy()
    return queue


@njit(cache=True)
def overlap_labels(hi, hl, si, sl, n):
    graph = np.zeros((n, n), np.uint8)
    for sector in range(2):
        ri = hi if sector == 0 else si
        rl = hl if sector == 0 else sl
        bit = np.uint8(1 if sector == 0 else 2)
        for i in range(len(rl)):
            for a in range(rl[i]):
                u = ri[i, a]
                for b in range(a):
                    v = ri[i, b]
                    graph[u, v] |= bit
                    graph[v, u] |= bit
    labels = np.full(n, -1, np.int64)
    queue = np.empty(n, np.int64)
    count = 0
    for root in range(n):
        if labels[root] >= 0:
            continue
        labels[root] = count
        queue[0] = root
        head = 0
        tail = 1
        while head < tail:
            u = queue[head]
            head += 1
            for v in range(n):
                if labels[v] < 0 and graph[u, v] == 1:
                    labels[v] = count
                    queue[tail] = v
                    tail += 1
        count += 1
    return labels


def component_masks(graphs, n):
    hi, hl, _, _ = graphs[1]
    si, sl, _, _ = graphs[2]
    work = int(np.sum(hl * (hl - 1)) + np.sum(sl * (sl - 1)))
    if n * n > 16 * 1024 * 1024 or work > 2048 * n:
        return []
    labels = overlap_labels(hi, hl, si, sl, n)
    sizes = np.bincount(labels)
    parts = [np.flatnonzero(labels == i) for i in np.flatnonzero((sizes > 1) & (sizes < 0.9 * n))]
    parts.sort(key=len)
    return parts


def parity_useful(g, weights, words, stabilizer_weights):
    if np.any(stabilizer_weights % 2):
        return False
    odd = weights % 2 == 1
    if not np.any(odd):
        return False
    # The even-weight subcode is spanned by the even generators and the sums of two odd generators, so it has a
    # nontrivial element exactly when one of these has a nonzero label.
    tags = g[:, words:]
    if np.any(tags[~odd]):
        return True
    odd_tags = tags[odd]
    return len(odd_tags) > 1 and bool(np.any(odd_tags != odd_tags[0]))


class OrderRace:
    """Chooses column orders from two sources: Tanner-graph traversals (local_order, sometimes a random
    permutation) and pairs of leading eigenvectors of the combined graph (by angle, or by a random combination).

    Each source, and each eigenvector pair, is scored by the lower octile of the weights it produced in its last
    32 uses (observe). The next source is drawn with a probability that favours the lower score and stays between
    0.15 and 0.85."""

    def __init__(self):
        self.counts = np.zeros(2, np.int64)
        self.history = np.zeros((2, 32))
        self.quality = np.zeros(2)
        self.local_cycle = 0
        self.pair_counts = np.zeros(4, np.int64)
        self.pair_history = np.zeros((4, 32))
        self.pair_quality = np.zeros(4)
        self.pair_cycles = np.zeros(4, np.int64)
        self.last_arm = 0
        self.last_pair = 0

    def next(self, graphs, spectra, n, rng, best):
        if self.counts[0] < 4:
            arm = 0
        elif self.counts[1] < 4:
            arm = 1
        else:
            temperature = max(1.0, 0.025 * best)
            advantage = np.clip((self.quality[0] - self.quality[1]) / temperature, -8.0, 8.0)
            probability = np.clip(1.0 / (1.0 + np.exp(-advantage)), 0.15, 0.85)
            arm = int(rng.random() < probability)
        self.last_arm = arm
        if arm == 0:
            mode = self.local_cycle % 12
            self.local_cycle += 1
            gi = 2 if mode == 8 else 1
            if mode == 9:
                return rng.permutation(n)
            local_mode = 1 if mode == 8 else mode % 4
            return local_order(*graphs[gi], n, local_mode)
        vec = spectra[0][1]
        pairs = min(4, len(vec) // 2)
        if pairs == 0:
            self.last_arm = 0
            return local_order(*graphs[1], n, 0)
        counts = self.pair_counts[:pairs]
        quality = self.pair_quality[:pairs]
        if np.min(counts) < 3:
            pair = int(np.argmin(counts))
        else:
            temperature = max(1.0, 0.025 * np.min(quality))
            probability = np.exp(-np.minimum((quality - np.min(quality)) / temperature, 12.0))
            probability = 0.8 * probability / probability.sum() + 0.2 / pairs
            pair = int(rng.choice(pairs, p=probability))
        self.last_pair = pair
        cycle = int(self.pair_cycles[pair])
        self.pair_cycles[pair] += 1
        u = vec[len(vec) - 1 - 2 * pair]
        v = vec[len(vec) - 2 - 2 * pair]
        mode = cycle % 5
        if mode < 2:
            order = np.roll(np.argsort(np.arctan2(u, v)), int(rng.integers(n)))
            return order[::-1].copy() if mode else order
        value = u * rng.normal() + v * rng.normal()
        noise = 0.0 if mode == 2 else (0.1 if mode == 3 else 0.4)
        value += rng.normal(size=n) * np.std(value) * noise
        return np.argsort(value)

    def observe(self, weight):
        arm = self.last_arm
        self.history[arm, self.counts[arm] % 32] = weight
        self.counts[arm] += 1
        recent = self.history[arm, : min(32, int(self.counts[arm]))]
        self.quality[arm] = np.partition(recent, (len(recent) - 1) // 8)[(len(recent) - 1) // 8]
        if arm:
            pair = self.last_pair
            self.pair_history[pair, self.pair_counts[pair] % 32] = weight
            self.pair_counts[pair] += 1
            recent = self.pair_history[pair, : min(32, int(self.pair_counts[pair]))]
            rank = (len(recent) - 1) // 8
            self.pair_quality[pair] = np.partition(recent, rank)[rank]
