"""One word gathered by an index, and rows gathered through a routing network.

    Gather_v1{rows, format}
        (index: i32, column: rows words of format) -> column[index] for 0 <= index < rows (unsigned), else the format's fill

``format`` is "bf16" (fill 0x7FFF), "f32" (0x7FC00000), "e4m3" (0x7F) or "i32" (0xFFFFFFFF). The gather is the multiplexer
tree over the index's bits (`GatherIndex_v1`); past 1024 words, the chunks of 1024 by the index's low 10 bits, then their
words by the rest.

Rows gathered through a routing network: k rows out of ``size``, each output the row its switches' settings route to it.

    GatherRows_v1{rows, size, k, width, word_bits, network}
        (settings: switches(size, k, network) bits, x: rows x width words of word_bits[, x_pad: size - rows such rows when
         rows < size]) -> k such rows
    GatherSettings_v1{size, k}
        (mask: size bits) -> switches(size, k, "butterfly") bits

``network`` "butterfly" is an order-preserving concentrator, the inverse butterfly over P = 2^ceil(log2 size) positions,
position j < size holding row j: stage t has a switch over each pair (p, p + 2^t), p's bit t zero, crossed when its setting
bit is 1, and an empty position is a zero row. At `GatherSettings_v1` of a mask of k members, output s is the s-th member's
row: each member's tag (valid, its rank mod 2^rank_bits) travels through the switches as they are set, a switch's setting
being the lower tag's rank bit t when the lower is valid, else the upper valid and its rank bit t zero, and past the rank
bits the upper valid. Two members j < j' never contend for one output, since 0 < r_j' - r_j <= j' - j. The network is
pruned (`gather_reference.butterfly_plan`).

``network`` "waksman" is the arbitrary-size Waksman permutation network with its outputs past k pruned; at
`gather_reference.waksman_settings`(order, size) output s is x[order[s]]. Of n >= 3 rows, h = n // 2: an input column of h
switches over rows (2i, 2i + 1), a top subnetwork of h rows and a bottom one of n - h (an odd n's last row enters the
bottom unswitched), and an output column of switches over the subnetworks' outputs j.

A switch is ``mux(s, b, a)`` a bit for its lower output and ``a ^ b ^ lower`` for its upper: one AND a bit
(`GatherSwitch_v1`, ``swap`` False keeping the lower output only). The rows are the ``rows`` given and then the pad, a row
of ``rows`` keys gathered at its size class ``size``.
"""
from __future__ import annotations

from verity.circuits import boolean as BL
from verity.circuits.boolean.forms import NOT, ZERO, add, mux
from verity.circuits.boolean.gather import gather
from verity.circuits.boolean.trace import part
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.ops.boolean import elementwise as EW
from verity.circuits.refs import Coll, broadcast, concat, strided_view
from verity.circuits.types import Array, Tuple

from operations.select import gather_reference as R

__all__ = ["Gather", "GatherIndex", "GatherRoute", "GatherRows", "GatherSettings", "GatherSwitch", "GatherTags", "launch"]

BIT = BL.BIT
WORDS = (8, 16, 32)


def _row(S):
    return Array(S.width, Array(S.word_bits, BIT))


def _refuse_row(b: dict) -> str | None:
    if b.get("word_bits") is not None and b["word_bits"] not in WORDS:
        return f"rows of 8-, 16- or 32-bit words (word_bits={b['E']})"
    if b.get("width") is not None and b["width"] < 1:
        return f"rows of W >= 1 words (width={b['W']})"
    return None


# --- one word by an index ------------------------------------------------------------------------------------------------------

#: format -> (its word's bits, the word an index past the column selects)
FORMATS = {"bf16": (16, 0x7FFF), "f32": (32, 0x7FC00000), "e4m3": (8, 0x7F), "i32": (32, 0xFFFFFFFF)}
CHUNK_BITS = 10
CHUNK = 1 << CHUNK_BITS


def _index_signature(S):
    if S.format not in FORMATS or not 1 <= S.rows <= 1 << S.index_bits:
        raise ValueError(f"GatherIndex: {S.rows} {S.format} words by a {S.index_bits}-bit index")
    word = Array(FORMATS[S.format][0], BIT)
    return (("index", Array(S.index_bits, BIT)), ("column", Array(S.rows, word))), word


GatherIndex = part("GatherIndex", ("rows", "index_bits", "format"), _index_signature,
                   lambda C, S, index, *column: gather(C, index, list(column), FORMATS[S.format][1]),
                   "column[index] by an unsigned index, the format's fill past rows: the multiplexer tree over its bits.")


def _gather_signature(S):
    if S.format not in FORMATS or S.rows < 1:
        raise ValueError(f"Gather: {S.rows} words of format {S.format!r} (one of {sorted(FORMATS)})")
    word = Array(FORMATS[S.format][0], BIT)
    return (("index", Array(32, BIT)), ("column", Array(S.rows, word))), word


def _gather(B, S, index, column):
    n, f = S.rows, S.format
    if n <= CHUNK:
        return B.call(bind(GatherIndex, rows=n, index_bits=32, format=f), index, column)
    word = Array(FORMATS[f][0], BIT)
    full, r = divmod(n, CHUNK)
    lo = index[0:CHUNK_BITS]
    words = []
    if full:
        chunks = Coll(Array(full, Array(CHUNK, word)), column.refs.slice(0, full * CHUNK * word.leaves))
        words.append(B.batch(bind(GatherIndex, rows=CHUNK, index_bits=CHUNK_BITS, format=f), lo, chunks, axes=(None, 0)).refs)
    if r:
        words.append(B.call(bind(GatherIndex, rows=r, index_bits=CHUNK_BITS, format=f), lo, column[full * CHUNK:n]).refs)
    m = full + (1 if r else 0)
    return B.call(bind(GatherIndex, rows=m, index_bits=32 - CHUNK_BITS, format=f), index[CHUNK_BITS:32],
                  Coll(Array(m, word), concat(words)))


Gather = CompositeDefinition("Gather", 1, ("rows", "format"), _gather_signature, _gather, conformance="exact-model-tested",
                             doc="column[index] for 0 <= index < rows, else the format's fill (the module's doc).")


# --- the switch ----------------------------------------------------------------------------------------------------------------

def _switch_signature(S):
    X = _row(S)
    return (("s", BIT), ("a", X), ("b", X)), Array(2, X) if S.swap else X


def _switch(C, S, s, *words):
    a, b = words[:S.width], words[S.width:]
    out = [mux(C, s[0], list(v), list(w)) for w, v in zip(a, b)]
    if not S.swap:
        return out
    return out + [[x ^ y ^ z for x, y, z in zip(w, v, u)] for w, v, u in zip(a, b, out)]


GatherSwitch = part("GatherSwitch", ("width", "word_bits", "swap"), _switch_signature, _switch,
                    "One switch over two rows: (a, b) when s is 0, (b, a) when 1; only the first output when not ``swap``.")


# --- the networks' wiring ------------------------------------------------------------------------------------------------------

def _run(X, srcs: list, dead: Coll) -> Coll:
    """The Array<len(srcs), X> of the elements ``srcs`` names, each (a Coll, the element's first leaf in it) or None for
    ``dead`` (one leaf, repeated): a strided view per run of one Coll at a constant positive step."""
    w, parts, i = X.leaves, [], 0
    while i < len(srcs):
        if srcs[i] is None:
            j = i
            while j < len(srcs) and srcs[j] is None:
                j += 1
            parts.append(broadcast(dead.refs.space, dead.refs.idx, dead.refs.base, (j - i) * w))
            i = j
            continue
        c, a = srcs[i]
        j, step = i + 1, None
        while j < len(srcs) and srcs[j] is not None and srcs[j][0] is c:
            d = srcs[j][1] - srcs[j - 1][1]
            if d <= 0 or (step is not None and d != step):
                break
            step, j = d, j + 1
        parts.append(strided_view(c, a, w, step or w, 1, (j - i) * w))
        i = j
    return Coll(Array(len(srcs), X), concat(parts))


def butterfly(N: int, K: int, X, items: Coll, dead: Coll, switch) -> Coll:
    """The butterfly's wiring over ``items`` (Array<N, X>): per stage, its swaps' and its picks' batch, ``switch(t, i, n, two, lo,
    hi)`` over the switches' inputs (Array<n, X>) whose settings are bits i..i+n, returning (its output, the leaves of one
    switch's output in it, the lower output's offset, the upper's or None). Returns outputs 0..K-1."""
    w = X.leaves
    where: list = [(items, j * w) for j in range(N)] + [None] * (R.positions(N) - N)
    i = 0
    for t, stage in enumerate(R.butterfly_plan(N, K)):
        nxt = list(where)
        for ps, two in zip(stage, (True, False)):
            if not ps:
                continue
            out, m, lo, hi = switch(t, i, len(ps), two, _run(X, [where[p] for p in ps], dead),
                                    _run(X, [where[p + (1 << t)] for p in ps], dead))
            for k, p in enumerate(ps):
                nxt[p] = (out, k * m + lo)
                nxt[p + (1 << t)] = (out, k * m + hi) if two else None
            i += len(ps)
        where = nxt
    return _run(X, where[:K], dead)


def waksman(B, N: int, K: int, X, sw, rows, switch, sub) -> Coll:
    """The Waksman network's wiring over ``rows`` (Array<N, X>): ``switch(two)`` the switch, ``sub(n, k)`` a subnetwork."""
    if N == 2:
        return B.call(switch(True), sw[0], rows[0], rows[1]) if K == 2 else \
            Coll(Array(1, X), B.call(switch(False), sw[0], rows[0], rows[1]).refs)
    L, h = X.leaves, N // 2
    k1, k2, outs = R.sub_live(N, K)
    s1, s2 = R.waksman_switches(h, k1), R.waksman_switches(N - h, k2)
    col = B.batch(switch(True), sw[0:h], Coll(Array(h, X), strided_view(rows, 0, L, 2 * L, 1, h * L)),
                  Coll(Array(h, X), strided_view(rows, L, L, 2 * L, 1, h * L)), axes=(0, 0, 0))
    top = Coll(Array(h, X), strided_view(col, 0, L, 2 * L, 1, h * L))
    bot = Coll(Array(N - h, X), concat([strided_view(col, L, L, 2 * L, 1, h * L), *([rows[N - 1].refs] if N % 2 else [])]))
    t = top if h == 1 else B.call(sub(h, k1), sw[h:h + s1], top)
    u = B.call(sub(N - h, k2), sw[h + s1:h + s1 + s2], bot)
    o, m = h + s1 + s2, sum(2 * j + 1 < K for j in outs)
    parts = [B.batch(switch(True), sw[o:o + m], t[0:m], u[0:m], axes=(0, 0, 0)).refs] if m else []
    if len(outs) > m:
        parts.append(B.call(switch(False), sw[o + m], t[m], u[m]).refs)
    if N % 2 == 0 and K >= N - 1:
        parts += [t[h - 1].refs] + ([u[h - 1].refs] if K == N else [])
    if N % 2 and K == N:
        parts.append(u[h].refs)
    return Coll(Array(K, X), concat(parts))


# --- GatherRows ----------------------------------------------------------------------------------------------------------------

def _refuse(b: dict) -> str | None:
    N, K, T, net = b.get("size"), b.get("k"), b.get("rows"), b.get("network")
    if None not in (N, K, net):
        try:
            R.check(N, K, net)
        except ValueError as e:
            return str(e)
    if isinstance(T, int) and isinstance(N, int) and not 1 <= T <= N:
        return f"T <= N rows, the rest of N pad (rows={T}, size={N})"
    return _refuse_row(b)


def _signature(S):
    X = _row(S)
    ports = [("settings", Array(R.switches(S.size, S.k, S.network), BIT)), ("x", Array(S.rows, X))]
    if S.rows < S.size:
        ports.append(("x_pad", Array(S.size - S.rows, X)))
    return tuple(ports), Array(S.k, X)


def _body(B, S, settings, rows, pad=None):
    X = _row(S)
    if pad is not None:
        rows = Coll(Array(S.size, X), concat([rows.refs, pad.refs]))
        return B.call(bind(GatherRows, rows=S.size, size=S.size, k=S.k, width=S.width, word_bits=S.word_bits, network=S.network), settings, rows)

    def switch(two: bool):
        return bind(GatherSwitch, width=S.width, word_bits=S.word_bits, swap=two)

    if S.network == "waksman":
        return waksman(B, S.size, S.k, X, settings, rows, switch,
                       lambda n, k: bind(GatherRows, rows=n, size=n, k=k, width=S.width, word_bits=S.word_bits, network="waksman"))

    def stage(t, i, n, two, lo, hi):
        out = B.batch(switch(two), settings[i:i + n], lo, hi, axes=(0, 0, 0))
        return out, (2 if two else 1) * X.leaves, 0, X.leaves if two else None

    return butterfly(S.size, S.k, X, rows, B.call(BL.constant(0)), stage)


GatherRows = CompositeDefinition("GatherRows", 1, ("rows", "size", "k", "width", "word_bits", "network"), _signature, _body, refuse=_refuse,
                                 doc="The k rows the network routes to its outputs at ``settings``, of the given rows then the pad.")


# --- GatherSettings ------------------------------------------------------------------------------------------------------------

def prefix_counts(C, bits: list, width: int) -> list:
    """The exclusive prefix counts of ``bits`` mod 2^width, LSB first: Brent-Kung's up and down sweeps."""
    n = len(bits)
    L = 1 << max(0, (n - 1).bit_length())
    v = [[b] for b in bits] + [[ZERO]] * (L - n)
    d = 1
    while d < L:
        for i in range(2 * d - 1, L, 2 * d):
            v[i] = add(C, v[i - d], v[i], width=min(width, max(len(v[i - d]), len(v[i])) + 1))
        d *= 2
    v[L - 1] = [ZERO] * width
    d = L // 2
    while d >= 1:
        for i in range(2 * d - 1, L, 2 * d):
            left = v[i - d]
            v[i - d] = v[i]
            v[i] = add(C, v[i], left, width=width)
        d //= 2
    return [(x + [ZERO] * width)[:width] for x in v[:n]]


def _tag(K: int):
    return Array(1 + R.rank_bits(K), BIT)


def _tags(S):
    return lambda C, mask: [[m, *c] for m, c in zip(mask, prefix_counts(C, list(mask), R.rank_bits(S.k)))]


#: traced whole, with no builder of its own: Flock's lowering then reads its traced gates, as the replaced Definition's did
GatherTags = EW.specialized("GatherTags", 1, ["size", "k"], _tags,
                            lambda S: ((("mask", Array(S.size, BIT)),), Array(S.size, _tag(S.k))),
                            doc="Each key's tag: its mask bit and the members before it mod 2^kb.")


def _route_signature(S):
    X = Array(1 + S.rank_bits, BIT)
    return (("lo", X), ("hi", X)), Tuple(BIT, X, X) if S.swap else Tuple(BIT, X)


def _route(C, S, lo, hi):
    s = mux(C, lo[0], [lo[1 + S.stage]], [C.AND(hi[0], NOT(hi[1 + S.stage]))])[0] if S.stage < S.rank_bits else hi[0]
    low, high = [ZERO] * (1 + S.rank_bits), [ZERO] * (1 + S.rank_bits)
    for i in [0, *range(2 + S.stage, 1 + S.rank_bits)]:
        low[i] = mux(C, s, [hi[i]], [lo[i]])[0]
        high[i] = lo[i] ^ hi[i] ^ low[i]
    return [[s], low, high] if S.swap else [[s], low]


GatherRoute = part("GatherRoute", ("stage", "rank_bits", "swap"), _route_signature, _route,
                   "A switch of stage ``stage`` over two tags: its setting, and the tags routed through it (the valid bit and the rank "
                   "bits past the stage, the rest 0).")


def _settings_signature(S):
    return (("mask", Array(S.size, BIT)),), Array(R.switches(S.size, S.k, "butterfly"), BIT)


def _settings(B, S, mask):
    kb = R.rank_bits(S.k)
    tags = B.call(bind(GatherTags, size=S.size, k=S.k), mask)
    X, sw = _tag(S.k), []

    def stage(t, i, n, two, lo, hi):
        out = B.batch(bind(GatherRoute, stage=t, rank_bits=kb, swap=two), lo, hi, axes=(0, 0))
        m = 1 + (2 if two else 1) * X.leaves
        sw.append(strided_view(out, 0, 1, m, 1, n))
        return out, m, 1, 1 + X.leaves if two else None

    butterfly(S.size, S.k, X, tags, B.call(BL.constant(0)), stage)
    return Coll(Array(R.switches(S.size, S.k, "butterfly"), BIT), concat(sw))


def _refuse_settings(b: dict) -> str | None:
    if b.get("size") is not None and b.get("k") is not None:
        try:
            R.check(b["size"], b["k"], "butterfly")
        except ValueError as e:
            return str(e)
    return None


GatherSettings = CompositeDefinition("GatherSettings", 1, ("size", "k"), _settings_signature, _settings, refuse=_refuse_settings,
                                     doc="The butterfly's settings that list a mask's members in index order.")


# --- the launch rule -----------------------------------------------------------------------------------------------------------

def launch(keys: int, topk: int, width: int, bits: int) -> tuple[dict, dict]:
    """The statics a row of ``keys`` keys gathers its ``topk`` selected rows of ``width`` words of ``bits`` bits with, past
    ``topk`` keys: (`GatherSettings_v1`'s from its mask, `GatherRows_v1`'s), at its size class, its keys rounded up to a
    multiple of ``topk``."""
    if keys <= topk:
        raise ValueError(f"a row of {keys} keys reads its {topk} slots directly, with no network")
    size = -(-keys // topk) * topk
    return dict(size=size, k=topk), dict(rows=keys, size=size, k=topk, width=width, word_bits=bits, network="butterfly")
