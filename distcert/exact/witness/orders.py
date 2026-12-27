"""Column orders that choose the information sets of the upper-bound search.

The orders come from randomized breadth-first traversals of a Tanner graph, from eigenvectors of the normalized
qubit adjacency matrix (computed by Lanczos iteration), and from connected groups of qubits in which linked qubits
share a check but no stabilizer.
"""

import numpy as np
from numba import njit


@njit(cache=True, no_cfunc_wrapper=True)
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


@njit(cache=True, no_cfunc_wrapper=True)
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
    # The even kernel vectors are spanned by the even basis vectors and by the sums of each odd basis vector with
    # the first odd one, so they include a nontrivial logical exactly when one of these has a nonzero label.
    tags = g[:, words:]
    if np.any(tags[~odd]):
        return True
    odd_tags = tags[odd]
    return len(odd_tags) > 1 and bool(np.any(odd_tags != odd_tags[0]))


@njit(cache=True, no_cfunc_wrapper=True)
def lanczos(hi, hl, ci, cl, n, dim):
    dim = min(dim, n - 1)
    scale = np.zeros(n)
    for c in range(n):
        for z in range(cl[c]):
            scale[c] += hl[ci[c, z]] - 1
    constant = np.sqrt(scale)
    cn = np.sqrt(np.sum(constant * constant))
    if cn > 0:
        constant /= cn
    for c in range(n):
        scale[c] = 1 / np.sqrt(max(1.0, scale[c]))
    q = np.random.normal(0.0, 1.0, n)
    q -= np.sum(q * constant) * constant
    q /= max(1e-30, np.sqrt(np.sum(q * q)))
    basis = np.zeros((dim, n))
    alpha = np.zeros(dim)
    beta = np.zeros(max(0, dim - 1))
    y = np.zeros(len(hl))
    done = 0
    for j in range(dim):
        basis[j] = q
        for i in range(len(hl)):
            acc = 0.0
            for z in range(hl[i]):
                c = hi[i, z]
                acc += q[c] * scale[c]
            y[i] = acc
        zq = np.zeros(n)
        for c in range(n):
            acc = 0.0
            for t in range(cl[c]):
                acc += y[ci[c, t]]
            zq[c] = (acc - cl[c] * q[c] * scale[c]) * scale[c]
        alpha[j] = np.sum(q * zq)
        zq -= alpha[j] * q
        if j > 0:
            zq -= beta[j - 1] * basis[j - 1]
        zq -= np.sum(zq * constant) * constant
        for jj in range(j + 1):
            zq -= np.sum(zq * basis[jj]) * basis[jj]
        done = j + 1
        norm = np.sqrt(np.sum(zq * zq))
        if norm < 1e-12 or j + 1 == dim:
            break
        beta[j] = norm
        q = zq / norm
    return basis[:done], alpha[:done], beta[: max(0, done - 1)]


def modes(graph, n, dim=48):
    basis, a, b = lanczos(*graph, n, dim)
    tri = np.diag(a) + np.diag(b, 1) + np.diag(b, -1)
    vals, vecs = np.linalg.eigh(tri)
    return vals, vecs.T @ basis


class OrderRace:
    """Chooses between local traversal orders and spectral orders for the next information set.

    Each kind of order, and each of the first four pairs of eigenvectors, is scored by the lower octile of the
    weights found in its last 32 uses; the kind with the lower score is preferred, with probability at most 0.85.
    """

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
