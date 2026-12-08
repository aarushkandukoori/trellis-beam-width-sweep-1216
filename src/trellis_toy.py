"""Toy bitshift trellis quantizer, searched with beam search or full Viterbi.

Toy illustration on synthetic data only. Inspired by Gordon et al., MiSTiQ:
MicroScaling Trellis Quantization for Extreme KV Cache Compression
(arXiv:2611.21216). Every design choice below belongs to this toy:

* State: the last L bits written, kept in a shift register that starts at 0.
* Rate: each element appends exactly one new bit, so 1 bit per element.
* Reconstruction: a fixed bijective integer hash maps each L-bit state to one
  of the 2^L standard Gaussian quantiles. The decoder only needs the bits and
  the hash function, not a trained codebook.

Only the Python standard library is used, so numpy is not needed.
"""

import math
from operator import itemgetter
from statistics import NormalDist

INF = float("inf")


def mix_state(s, L):
    """Bijective hash of an L-bit integer (xorshifts and odd multiplies mod 2^L)."""
    mask = (1 << L) - 1
    h = max(1, L // 2)
    s &= mask
    s ^= s >> h
    s = (s * 0x9E3B) & mask  # odd multiplier, so this step is a bijection
    s ^= s >> h
    s = (s * 0x85EB) & mask
    s ^= s >> h
    return s


def hash_values(L):
    """Return the reconstruction value of every L-bit state as a list of floats."""
    n = 1 << L
    perm = [mix_state(s, L) for s in range(n)]
    if len(set(perm)) < n:
        raise RuntimeError("state hash is not a bijection")
    nd = NormalDist()
    return [nd.inv_cdf((p + 0.5) / n) for p in perm]


def decode(bits, v, L):
    """Replay a bit string through the shift register and return reconstructions."""
    mask = (1 << L) - 1
    s = 0
    out = []
    for b in bits:
        s = ((s << 1) | b) & mask
        out.append(v[s])
    return out


def viterbi_mse(x, v, L, check=False):
    """Exhaustive trellis search (Viterbi). Returns the optimal MSE per element.

    With check=True the best path is traced back, decoded from its bits alone,
    and its distortion is recomputed as a self test.
    """
    n = 1 << L
    half = n >> 1
    cost = [INF] * n
    cost[0] = 0.0  # the shift register starts at state 0
    back = []
    for xt in x:
        new = [0.0] * n
        bp = bytearray(n)
        for s2 in range(n):
            # the two predecessors of s2 differ only in their top bit
            p0 = s2 >> 1
            c = cost[p0]
            c1 = cost[p0 | half]
            if c1 < c:
                c = c1
                bp[s2] = 1
            d = xt - v[s2]
            new[s2] = c + d * d
        cost = new
        back.append(bp)
    s = min(range(n), key=cost.__getitem__)
    best = cost[s]
    if check:
        states = [0] * len(x)
        for t in range(len(x) - 1, -1, -1):
            states[t] = s
            s = (s >> 1) | (back[t][s] * half)
        if s:
            raise RuntimeError("traceback did not return to the start state")
        y = decode([st & 1 for st in states], v, L)
        replay = 0.0
        for a, b in zip(x, y):
            replay += (a - b) * (a - b)
        if abs(replay - best) > 1e-9 * max(1.0, best):
            raise RuntimeError("decoded path does not match the Viterbi cost")
    return best / len(x)


def beam_mse(x, v, L, width):
    """Beam search over the trellis keeping at most `width` states per step.

    Paths that reach the same state are merged (only the cheaper survives),
    because their futures are identical. With width = 2^L this is exactly
    Viterbi. Returns the MSE per element of the best surviving path.
    """
    mask = (1 << L) - 1
    beam = [(0, 0.0)]
    for xt in x:
        cand = {}
        for s, c in beam:
            base = (s << 1) & mask
            for s2 in (base, base | 1):
                d = xt - v[s2]
                c2 = c + d * d
                if c2 < cand.get(s2, INF):
                    cand[s2] = c2
        items = list(cand.items())
        if len(items) > width:
            items.sort(key=itemgetter(1))
            items = items[:width]
        beam = items
    return min(c for _, c in beam) / len(x)


def scalar_1bit_mse(data):
    """MSE of the 1-bit Lloyd-Max quantizer for a unit Gaussian (levels +-sqrt(2/pi))."""
    c = math.sqrt(2.0 / math.pi)
    total, count = 0.0, 0
    for x in data:
        for a in x:
            total += (abs(a) - c) ** 2
            count += 1
    return total / count
