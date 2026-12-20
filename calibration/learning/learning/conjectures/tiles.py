"""Extract rectangular SGD witnesses from compact, untied Transformer programs."""

import json
from collections import defaultdict
from functools import lru_cache
from itertools import product

from .. import compiler, corpus, require

BUDGETS = (1_000_000, 4_000_000, 16_000_000, 64_000_000, 256_000_000)


def extract(raw, depth, width, t, *, joint=False, replay=False):
    """Verify updated projection use and the two shared factors of every gradient."""
    joint = joint or replay
    compiler.imports()
    from verity.circuits import codec, count
    from verity.circuits.boundary import gate_prim
    from verity.circuits.defs import PrimitiveDefinition
    from verity.circuits.layout import FunctionCall, resolve
    from verity.circuits.parts import n_members
    from verity.circuits.program import is_input
    from verity.circuits.restrict import program

    p = program(raw)
    circ = p.circuit
    costs = count.count(p)

    @lru_cache(None)
    def fmas(fn):
        if isinstance(fn, PrimitiveDefinition):
            return int(fn.id == "F32Fma_v1")
        return sum(n_members(n) * fmas(n.fn) for n in fn.body.nodes)

    prices = {}

    def operands(i, op):
        g = circ.gate(i)
        require(g.prim.id == op, f"unexpected {op} wiring")
        if op not in prices:
            prices[op] = costs[codec.descriptor_id(g.prim)].gates
        return g.operands

    def free(i):
        prim = gate_prim(p, i)
        return is_input(prim) or prim.id.startswith("Const32[")

    # The update returns its matrices in parameter order before loss and logits.
    offset = (256 + t) * width
    matrices = [(width, width)] * 4 + [(width, 2 * width), (2 * width, width)]
    shapes = matrices * depth + [(width, 256)]
    readout = [
        j for j, n in enumerate(p.root.body.nodes) if n.fn.id.startswith("LinearRef_v1")
    ][-(depth * 8 + 1) :]
    require(len(readout) == depth * 8 + 1, "incomplete readout")
    indices = [j for i, j in enumerate(readout) if i % 8 not in (3, 4)]
    # Count free right operands of initial/transpose projections conservatively.
    # LinearRef broadcasts its entire second input across all t member calls.
    free_uses = 0
    for j, n in enumerate(p.root.body.nodes[: readout[0]]):
        if n.fn.id.startswith("LinearRef_v1") and n.axes == (0, None):
            f = FunctionCall(circ, circ.root_scope, j)
            k = f.fn.body.params[0][1].leaves
            if fmas(f.fn) == k * len(f.returns) and all(free(w) for w in f.args[k:]):
                # Verify operand orientation on the broadcast member.
                for cursor in f.returns:
                    for _ in range(k):
                        _, w, cursor = operands(cursor, "F32Fma_v1")
                        require(free(w), "expected a free right operand")
                free_uses += fmas(f.fn) * n_members(n)
    # Group projections which actually share the same left gradient factor.
    groups = defaultdict(list)
    activations = {}
    readout_start = FunctionCall(circ, circ.root_scope, indices[0]).lo
    weights = set()
    for node, (r, s) in zip(indices, shapes, strict=True):
        call = FunctionCall(circ, circ.root_scope, node)
        require(
            call.node.axes == (0, None)
            and n_members(call.node) == t
            and len(call.returns) == s
            and fmas(call.fn) == r * s,
            "expected repeated linear map",
        )
        broadcast = call.args[r:]
        left = [None] * r
        right = [None] * s
        for j, cursor in enumerate(call.returns):
            for i in reversed(range(r)):
                _, w, cursor = operands(cursor, "F32Fma_v1")
                expected = resolve(circ.root_scope, p.root.body.ret[offset + i * s + j])
                require(
                    w == expected == broadcast[j * r + i] and w not in weights,
                    "weight identity mismatch",
                )
                weights.add(w)
                start, mul = operands(w, "F32Sub_v1")
                dot, rate = operands(mul, "F32Mul_v1")
                require(free(start) and free(rate), "nonfree initial state")
                a, b = [], []
                for _ in range(t):
                    x, y, dot = operands(dot, "F32Fma_v1")
                    require(
                        gate_prim(p, x).ret.w == gate_prim(p, y).ret.w == 32,
                        "expected FP32 factors",
                    )
                    a.append(x)
                    b.append(y)
                require(free(dot), "nonfree accumulator")
                require(
                    left[i] in (None, a) and right[j] in (None, b),
                    "gradient does not factor",
                )
                left[i], right[j] = a, b
        key = tuple(map(tuple, left))
        if joint:
            # Every member has its own activation vector. The batch broadcasts
            # the same weights. Verify accumulator chains without expanding gates.
            require(
                all(w < readout_start for w in broadcast), "weight depends on readout"
            )
            signals = []
            for member in range(t):
                f = FunctionCall(circ, circ.root_scope, node, member)
                vector = f.args[:r]
                require(
                    all(not free(w) and gate_prim(p, w).ret.w == 32 for w in vector),
                    "invalid activation",
                )
                for j, cursor in enumerate(f.returns):
                    for i in reversed(range(r)):
                        a, w, prev = operands(cursor, "F32Fma_v1")
                        require(
                            a == vector[i]
                            and w == broadcast[j * r + i]
                            and cursor == f.lo + j * (r + 1) + 1 + i,
                            "unexpected dot",
                        )
                        if i:
                            require(f.lo <= prev < cursor, "invalid accumulator")
                        cursor = prev
                    require(
                        gate_prim(p, cursor).id == "Const32[0x00000000]_v1",
                        "expected zero initial accumulator",
                    )
                # Distinct internal chains follow from disjoint dot intervals.
                require(
                    f.size == s * (r + 1) and all(w < f.lo for w in vector + broadcast),
                    "unexpected input layout",
                )
                signals.extend(vector)
            require(
                len(set(signals)) == t * r and set(signals).isdisjoint(weights),
                "overlapping operand roles",
            )
            require(
                activations.setdefault(key, signals) == signals,
                "different activations in merged group",
            )
        groups[key].append((node, s))
        offset += r * s
    require(offset + 1 + t * 256 == len(p.root.body.ret), "unexpected outputs")
    price = prices["F32Sub_v1"] + prices["F32Mul_v1"] + t * prices["F32Fma_v1"]
    require(free_uses + len(weights) * t <= fmas(p.root), "inconsistent MAC count")
    measurement = dict(
        context=t,
        words=len(weights),
        uses=len(weights) * t,
        free_uses=free_uses,
        all_fmas=fmas(p.root),
        boolean=costs[codec.descriptor_id(p.root)].gates,
        per_weight=price,
        **(dict(fma=prices["F32Fma_v1"]) if joint else {}),
        groups=[
            dict(rows=len(left), cols=sum(s for _, s in nodes), nodes=nodes)
            for left, nodes in groups.items()
        ],
    )
    if replay:
        require(
            all(
                resolve(circ.root_scope, p.root.body.ret[i]) < readout_start
                for i in range((256 + t) * width)
            ),
            "embedding depends on projections",
        )
        _check_feedforward(circ, indices, t, width, operands)
        measurement["replay"] = dict(
            depth=depth,
            width=width,
            context=t,
            fma=prices["F32Fma_v1"],
            mul=prices["F32Mul_v1"],
        )
    return measurement


def _check_feedforward(circ, indices, t, width, operands):
    """Use the projection identities and dot chains already checked by tiles.extract."""
    from verity.circuits.layout import FunctionCall

    require(t <= width, "need one distinct attention output weight per position")

    def call(node, j):
        return FunctionCall(circ, circ.root_scope, node, j)

    for i in range(0, len(indices) - 1, 6):
        o, up, down = indices[i + 3 : i + 6]
        residual_lo, residual_hi = call(o, t - 1).hi, call(up, 0).lo
        square_lo, square_hi = call(up, t - 1).hi, call(down, 0).lo
        # Distinct paths from each input of the first projection to a
        # different updated attention output weight force one word per path.
        # Position j follows its own dot back to row j of the output
        # projection. Distinct columns have disjoint dots and weight columns.
        inputs = set()
        for j in range(t):
            out = call(o, j)
            first = call(up, j)
            second = call(down, j)
            for x, y in zip(first.args[:width], out.returns, strict=True):
                residual, _ = operands(x, "F32Mul_v1")
                _, src = operands(residual, "F32Add_v1")
                require(
                    src == y and residual_lo <= residual < x < residual_hi,
                    "unexpected residual path",
                )
                inputs.update((x, residual))
            # The last FMA of each first dot is outside the requested
            # accumulator set. Saving its squared output needs both operations.
            for x, y in zip(second.args[: 2 * width], first.returns, strict=True):
                require(
                    square_lo <= x < square_hi
                    and tuple(operands(x, "F32Mul_v1")) == (y, y),
                    "unexpected square",
                )
        require(len(inputs) == 2 * t * width, "overlapping residual paths")


def divisors(n):
    return [k for k in range(1, n + 1) if n % k == 0]


def search(measurement, c, beta):
    """Minimize the certified hard count across equal rectangular partitions."""
    require(
        type(beta) is int and 1 <= beta <= 32 and type(c) is int and c >= 0,
        "invalid budget",
    )
    t = measurement["context"]
    total = 0
    certificates = []
    for group in measurement["groups"]:
        r, s = group["rows"], group["cols"]
        best = (r * s, 0, 0)
        for a, b in product(divisors(r), divisors(s)):
            if a * b * measurement["per_weight"] > c:
                continue
            # A tile requires at most t(a+b) external FP32 signals.
            limit = 32 * t * (a + b) // beta
            best = min(best, ((r // a) * (s // b) * limit, a, b))
        bound, a, b = best
        certificates.append([a, b])
        total += bound
    return total, certificates


def frontier(m):
    out = []
    for c in BUDGETS:
        for beta in range(1, 33):
            hard, tiles = search(m, c, beta)
            out.append(
                dict(
                    c=c,
                    beta=beta,
                    max_hard_words=hard,
                    p_upper=hard / m["words"],
                    all_fma_upper=(
                        m["all_fmas"]
                        - m["free_uses"]
                        - (m["words"] - hard) * m["context"]
                    )
                    / m["all_fmas"],
                    tiles=tiles,
                )
            )
    return out


def measurements(root, *, joint=False, replay=False):
    records = defaultdict(list)
    for line in (root / "evaluations.jsonl").read_text().splitlines():
        row = json.loads(line)
        require(
            row["experiment"] == "transformer-update" and row["ok"],
            "expected complete Transformer runs",
        )
        records[row["circuit"]].append(row)
    for key, rows in records.items():
        first = rows[0]
        m = extract(
            corpus.read_bytes(root, "circuits", key),
            first["depth"],
            first["width"],
            first["context"],
            joint=joint,
            replay=replay,
        )
        require(all(r["boolean"] == m["boolean"] for r in rows), "gate count mismatch")
        yield key, rows, m


def analyze(root):
    for key, rows, m in measurements(root):
        table = frontier(m)
        artifact = corpus.store(
            root, "witnesses", dict(circuit=key, measurement=m, frontier=table)
        )
        for c in BUDGETS:
            limits = [r for r in table if r["c"] == c]
            print(
                json.dumps(
                    dict(
                        circuit=key,
                        witness=artifact,
                        context=m["context"],
                        passes=sum(r["success"] for r in rows),
                        runs=len(rows),
                        c=c,
                        p_upper_at_32=limits[-1]["p_upper"],
                        all_fma_upper_at_32=limits[-1]["all_fma_upper"],
                        first_excluded_all_beta_at_half=next(
                            (r["beta"] for r in limits if r["all_fma_upper"] < 0.5),
                            None,
                        ),
                        first_excluded_beta_at_half=next(
                            (r["beta"] for r in limits if r["p_upper"] < 0.5), None
                        ),
                    )
                )
            )
