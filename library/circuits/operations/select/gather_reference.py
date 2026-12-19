"""`GatherRows_v1` and `GatherSettings_v1` in numpy: the two networks' layouts, their settings and their outputs on arrays."""
from __future__ import annotations

import functools

import numpy as np

NETWORKS = ("butterfly", "waksman")
#: the tags' rank field: a member's rank mod 2^15, so K <= 2^15
RANK_BITS = 15


def rank_bits(K: int) -> int:
    """kb, the rank bits a member's tag needs: ceil(log2 K), at least 1."""
    return max(1, (K - 1).bit_length())


def positions(N: int) -> int:
    """P, the butterfly's positions: 2^ceil(log2 N), at least 2."""
    return 1 << max(1, (N - 1).bit_length())


def check(N: int, K: int, network: str) -> None:
    if network not in NETWORKS:
        raise ValueError(f"a network is one of {NETWORKS}, not {network!r}")
    if not 1 <= K <= N or N < 2 or (network == "butterfly" and K > 1 << RANK_BITS):
        raise ValueError(f"a {network} network of N >= 2 rows and 1 <= K <= N outputs (N={N}, K={K})")


# --- the butterfly ------------------------------------------------------------------------------------------------------------

@functools.lru_cache(maxsize=None)
def butterfly_plan(N: int, K: int) -> tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]:
    """Per stage t, (its swaps, its picks), each the switches' lower positions p (the upper is p + 2^t) in settings order: the
    inverse butterfly over `positions`(N), pruned to the switches whose lower input can hold a row and whose lower output can
    reach an output below K (a pick when its upper output reaches none)."""
    check(N, K, "butterfly")
    plan = []
    for t in range(max(1, (N - 1).bit_length())):
        blocks = -(-N >> (t + 1))
        swaps: list[int] = []
        picks: list[int] = []
        for v in range(min(1 << t, K)):
            (swaps if v + (1 << t) < K else picks).extend(h << (t + 1) | v for h in range(blocks))
        plan.append((tuple(swaps), tuple(picks)))
    return tuple(plan)


# --- the Waksman network ------------------------------------------------------------------------------------------------------

def sub_live(n: int, k: int) -> tuple[int, int, list[int]]:
    """Of a Waksman network of n >= 3 rows whose outputs 0..k-1 are live: the top's and the bottom's live outputs and the output
    switches that have a setting, ascending (an even n's last is fixed straight)."""
    h, c = n // 2, -(-k // 2)
    k2 = min(h, c) + (k == n) if n % 2 else min(h, c) - (k == n - 1)
    return min(h, c), k2, [j for j in range(h - (n % 2 == 0)) if 2 * j < k]


@functools.lru_cache(maxsize=None)
def waksman_switches(n: int, k: int) -> int:
    if n <= 2:
        return n - 1
    k1, k2, outs = sub_live(n, k)
    return n // 2 + waksman_switches(n // 2, k1) + waksman_switches(n - n // 2, k2) + len(outs)


def switches(N: int, K: int, network: str) -> int:
    """The settings bits of the network."""
    if network == "butterfly":
        return sum(len(s) + len(p) for s, p in butterfly_plan(N, K))
    check(N, K, network)
    return waksman_switches(N, K)


def _route(n: int, dest: list[int]):
    """The settings that send row p to output dest[p], a permutation: None for one row, the bit for two, else (input column,
    top's, bottom's, output column), each switch's two rows two-coloured by the subnetwork they cross."""
    if n == 1:
        return None
    if n == 2:
        return dest[0]
    h = n // 2
    src = [0] * n
    for p, d in enumerate(dest):
        src[d] = p
    colour = [-1] * n

    def paint(p: int, c: int) -> None:
        stack = [(p, c)]
        while stack:
            p, c = stack.pop()
            if colour[p] == c:
                continue
            if colour[p] != -1:
                raise AssertionError(f"Waksman routing: row {p} of {n} is coloured both ways")
            colour[p] = c
            if p < 2 * h:
                stack.append((p ^ 1, 1 - c))
            if dest[p] < 2 * h:
                stack.append((src[dest[p] ^ 1], 1 - c))

    if n % 2:
        paint(n - 1, 1)
        paint(src[n - 1], 1)
    else:
        paint(src[n - 2], 0)
    for p in range(n):
        if colour[p] == -1:
            paint(p, 0)
    top, bot = [0] * h, [0] * (n - h)
    for p, d in enumerate(dest):
        if colour[p]:
            bot[p // 2 if p < 2 * h else h] = d // 2 if d < 2 * h else h
        else:
            top[p // 2] = d // 2
    return [colour[2 * i] for i in range(h)], _route(h, top), _route(n - h, bot), [colour[src[2 * j]] for j in range(h)]


def _bits(n: int, k: int, tree) -> list[int]:
    if n <= 2:
        return [] if n == 1 else [tree]
    ins, top, bot, outs_ = tree
    k1, k2, outs = sub_live(n, k)
    return ins + _bits(n // 2, k1, top) + _bits(n - n // 2, k2, bot) + [outs_[j] for j in outs]


def waksman_settings(order, N: int) -> list[int]:
    """The Waksman settings (K = len(order)) that put rows[order[s]] at output s."""
    got = [int(x) for x in order]
    if not 1 <= len(got) <= N or len(set(got)) != len(got) or not all(0 <= x < N for x in got):
        raise ValueError(f"a Waksman order is 1..{N} distinct indices in [0, {N}), not {len(got)} of them")
    dest: list = [None] * N
    for s, p in enumerate(got):
        dest[p] = s
    rest = iter(range(len(got), N))
    return _bits(N, len(got), _route(N, [d if d is not None else next(rest) for d in dest]))


# --- the evaluator --------------------------------------------------------------------------------------------------------------

def _butterfly_stages(N: int, K: int):
    i = 0
    for t, stage in enumerate(butterfly_plan(N, K)):
        for ps, two in zip(stage, (True, False)):
            if ps:
                p = np.asarray(ps, dtype=np.int64)
                yield t, p, p + (1 << t), two, i
                i += len(ps)


def gather_settings(mask, K: int) -> np.ndarray:
    """`GatherSettings_v1{N,K}`: mask (..., N) bits -> (..., switches) bits, each member tagged with its rank mod 2^kb and the
    tags routed through the switches as they are set."""
    m = np.asarray(mask).astype(np.int64) & 1
    N = m.shape[-1]
    m = m.reshape(-1, N)
    kb, P = rank_bits(K), positions(N)
    valid, rank = np.zeros((len(m), P), np.int64), np.zeros((len(m), P), np.int64)
    valid[:, :N], rank[:, :N] = m, (np.cumsum(m, axis=1) - m) % (1 << kb) * m
    out = np.zeros((len(m), switches(N, K, "butterfly")), np.uint8)
    for t, p, q, two, i in _butterfly_stages(N, K):
        vl, dl, vh, dh = valid[:, p], rank[:, p], valid[:, q], rank[:, q]
        sw = np.where(vl == 1, dl >> t & 1, vh & (1 - (dh >> t & 1))) if t < kb else vh
        out[:, i:i + len(p)] = sw
        valid[:, p], rank[:, p] = np.where(sw == 1, vh, vl), np.where(sw == 1, dh, dl)
        valid[:, q], rank[:, q] = (np.where(sw == 1, vl, vh), np.where(sw == 1, dl, dh)) if two else (0, 0)
    return out.reshape(*np.shape(mask)[:-1], out.shape[1])


def _waksman(sw: np.ndarray, x: np.ndarray, k: int) -> np.ndarray:
    n = x.shape[1]
    if n <= 2:
        if n == 1:
            return x
        cross = sw[:, 0, None, None].astype(bool)
        return np.where(cross, x[:, ::-1], x)[:, :k]
    h = n // 2
    k1, k2, outs = sub_live(n, k)
    s1, s2 = waksman_switches(h, k1), waksman_switches(n - h, k2)
    cross = sw[:, :h, None].astype(bool)
    a, b = x[:, 0:2 * h:2], x[:, 1:2 * h:2]
    top = _waksman(sw[:, h:h + s1], np.where(cross, b, a), k1)
    bot = _waksman(sw[:, h + s1:h + s1 + s2], np.concatenate([np.where(cross, a, b), x[:, 2 * h:]], axis=1), k2)
    out = []
    for c, j in enumerate(outs):
        cr = sw[:, h + s1 + s2 + c, None].astype(bool)
        out += [np.where(cr, bot[:, j], top[:, j]), np.where(cr, top[:, j], bot[:, j])]
    if n % 2 == 0 and k >= n - 1:
        out += [top[:, h - 1]] + ([bot[:, h - 1]] if k == n else [])
    if n % 2 and k == n:
        out.append(bot[:, h])
    return np.stack(out[:k], axis=1)


def gather_rows(settings, rows, pad=None, *, size: int, k: int, network: str) -> np.ndarray:
    """`GatherRows_v1`: settings (..., switches) bits, rows (..., rows, width) words and the pad (..., size - rows, width) ->
    (..., k, width) words; an empty butterfly position is a zero row."""
    N, K = size, k
    check(N, K, network)
    x = np.asarray(rows)
    lead, T, W = x.shape[:-2], x.shape[-2], x.shape[-1]
    x = x.reshape(-1, T, W)
    if pad is not None:
        x = np.concatenate([x, np.asarray(pad).reshape(len(x), N - T, W)], axis=1)
    s = np.asarray(settings).reshape(len(x), -1).astype(np.int64) & 1
    if network == "waksman":
        out = _waksman(s, x, K)
    else:
        pos = np.zeros((len(x), positions(N), W), x.dtype)
        pos[:, :N] = x
        for _, p, q, two, i in _butterfly_stages(N, K):
            cross, lo, hi = s[:, i:i + len(p), None].astype(bool), pos[:, p], pos[:, q]
            pos[:, p] = np.where(cross, hi, lo)
            pos[:, q] = np.where(cross, lo, hi) if two else 0
        out = pos[:, :K]
    return out.reshape(*lead, K, W)
