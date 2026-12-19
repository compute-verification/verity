"""What an honest workload looks like to Verity, read off the Program a planned epoch registers and its advice: each
block's unregistered input is in(I) ∖ θ, the width of the gates outside the block and outside the registered inputs
that its gates read (GLOSSARY.md, inference block; `InferenceOnlyVerifier.Desc`'s `freshWidth`)."""

from __future__ import annotations

import json
import statistics
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

from ..bench import Benchmark, Guard, Measured, Number, Parameter, Refused

PARAMETERS: dict[str, Parameter] = {
    "checkpoint": "", "requests": 1, "prompt_tokens": 4, "steps": 2, "accepted": 3, "every_steps": 1,
    "division": "replay-block",
}

#: how each division names an application's block
DIVISIONS = {"replay-block": lambda a: a.replay_block, "step": lambda a: a.call.step}

#: the kind of a value read from another block, beside each run input's (its parameter's name up to the first ``/``)
BLOCKS = "blocks"


def records(c: Any, requests: int, prompt_tokens: int, steps: int, accepted: int, every_steps: int) -> list[Any]:
    """The advice of an epoch serving ``requests`` requests that arrive in it: step 0 prefills every prompt, each later
    step verifies one token and the configuration's drafts a request, accepting ``accepted`` of them, and a boundary
    opens a replay block every ``every_steps`` steps."""
    from verity_vllm import advice as A

    header = A.Header(configuration=c.name, vllm=c.build.vllm, libraries=dict(c.build.libraries),
                      devices=tuple(A.Device(name=c.card.drivers[0], capability=c.card.capability, sms=c.card.sms)
                                    for _ in range(c.world)),
                      mode=c.mode, kv_cache_dtype=c.kv_cache_dtype, drafting=c.drafting, capture_sizes=c.capture_sizes,
                      engine=dict(c.engine), environment=dict(c.environment), pins=())
    drafts = c.drafting.tokens if c.drafting is not None else 0
    out: list[Any] = [header]
    start = dict.fromkeys(range(requests), 0)
    for s in range(steps):
        if s % every_steps == 0:
            out.append(A.Boundary(boundary=s // every_steps, before_step=s))
        if s == 0:
            out += [A.Arrive(request=r, before_step=0, prompt_tokens=prompt_tokens, sampling=A.Sampling.GREEDY,
                             seed=None) for r in start]
        length = prompt_tokens if s == 0 else 1 + drafts
        spans = tuple(A.Span(request=r, start=p, length=length) for r, p in start.items())
        tokens = len(spans) * length
        launch = min((n for n in c.capture_sizes if n >= tokens), default=tokens)
        out.append(A.Step(step=s, spans=spans, cached={}, preempted=(), launch_tokens=launch,
                          accepted={r: accepted for r in start} if s and drafts else {}))
        start = {r: p + (length if s == 0 else 1 + (accepted if drafts else 0)) for r, p in start.items()}
    out.append(A.Close(before_step=steps))
    return out


def served(records: Sequence[Any]) -> int:
    """The tokens ``records`` serve: one a span that reaches its prompt's end, and the drafts it accepts."""
    from verity_vllm import advice as A

    prompts: dict[int, int] = {}
    tokens = 0
    for r in records:
        if isinstance(r, A.Arrive):
            prompts[r.request] = r.prompt_tokens
        elif isinstance(r, A.Step):
            tokens += sum(1 + r.accepted.get(s.request, 0) for s in r.spans if s.start + s.length >= prompts[s.request])
    return tokens


def advice_bits(records: Sequence[Any]) -> int:
    """The advice's length as the compiler charges it: every record after the header."""
    from verity_vllm import advice as A

    return 8 * sum(len(A.write(r)) for r in records if not isinstance(r, A.Header))


def owners(emitted: Any, inputs: int, nodes: Sequence[Any], division: str) -> list[int | None]:
    """Each root node's block (None for an input node): the one block its applications are in; a node with none (a
    constant) is placed for its first reader, and takes that reader's. Refused ``division-inexpressible`` for a node
    whose applications are in several blocks: the policy's check takes blocks that are unions of root nodes."""
    key = DIVISIONS[division]
    held: dict[int, set[int]] = defaultdict(set)
    for a in emitted.applications:
        held[a.path[0][0]].add(key(a))
    owner: list[int | None] = [None] * len(nodes)
    after = None
    for k in range(len(nodes) - 1, inputs - 1, -1):
        if len(held[k]) > 1:
            nd = nodes[k]
            raise Refused(f"division-inexpressible: root node {k}, a {nd.form} of {getattr(nd, 'n', 1)} over "
                          f"{nd.fn.id}, holds the applications of {division}s {sorted(held[k])}; the policy's check "
                          "takes blocks that are unions of root nodes, so it would need a block inside a batch or scan")
        if held[k]:
            (after,) = held[k]
        owner[k] = after
    if None in owner[inputs:]:
        raise Refused(f"division-inexpressible: root nodes after the last application, {owner[inputs:].count(None)}, "
                      "belong to no block")
    blocks = {b: i for i, b in enumerate(sorted(set(owner[inputs:])))}
    return [None if b is None else blocks[b] for b in owner]


def kinds(program: Any) -> list[str | None]:
    """Each input node's kind: None for a registered one (θ), else its parameter's name up to the first ``/``. The
    root lowers each parameter, of one leaf width, to one input node (PROTOCOL.md §5.1)."""
    from verity.circuits.program import is_input, is_registered

    params = [name for name, ty in program.fn.signature()[0] if ty.leaves]
    nodes = [nd for nd in program.root.body.nodes if is_input(nd.fn)]
    if len(params) != len(nodes):
        raise ValueError(f"{len(params)} parameters with leaves lower to {len(nodes)} input nodes, not one each")
    return [None if is_registered(nd.fn) else name.split("/")[0] for name, nd in zip(params, nodes)]


def profile(program: Any, owner: Sequence[int | None], census: Mapping[str, Any]) -> dict[str, Any]:
    """Per block of ``owner``'s division: its root nodes, gates and unregistered input bits by kind; the worst block;
    the tightest (Γ, α) the division passes at; and the unregistered bits that cross a block boundary, each once.
    Reads are the census's (`verity.circuits.census`): every value a root node reads, a gather's candidates among
    them."""
    nodes = program.root.body.nodes
    kind = kinds(program)
    inputs = len(kind)
    values = census["values"]
    pooled: dict[int, set[int]] = defaultdict(set)
    for k, vs in zip(census["selects"]["call"], census["selects"]["values"]):
        for v in vs:
            pooled[v].add(k)
    count = max((b for b in owner if b is not None), default=-1) + 1
    unregistered: list[Counter[str]] = [Counter() for _ in range(count)]
    crossing: Counter[str] = Counter()
    for v, (p, bits, reads) in enumerate(zip(values["producer"], values["bits"], values["reads"])):
        what = kind[p] if p < inputs else BLOCKS
        if what is None:
            continue
        readers = {owner[k] for k in (*reads, *pooled[v])} - {owner[p]}
        for b in readers:
            unregistered[b][what] += bits
        if readers:
            crossing[what] += bits
    gates = [0] * count
    held = [0] * count
    for k in range(inputs, len(nodes)):
        gates[owner[k]] += nodes[k].gates
        held[owner[k]] += 1
    totals = [sum(f.values()) for f in unregistered]
    worst = max(range(count), key=totals.__getitem__)
    alpha = max((Fraction(t, g) for t, g in zip(totals, gates) if g), default=Fraction(0))
    return {
        "blocks": [{"nodes": n, "gates": g, "unregistered_bits": dict(sorted(f.items()))}
                   for n, g, f in zip(held, gates, unregistered)],
        "worst": {"block": worst, "unregistered_bits": dict(sorted(unregistered[worst].items())),
                  "total": totals[worst]},
        "unregistered_bits": {"min": min(totals), "median": statistics.median(totals), "max": max(totals)},
        "gamma": max(gates), "alpha": [alpha.numerator, alpha.denominator],
        "crossing_bits": dict(sorted(crossing.items())),
    }


def families(emitted: Any, census: Mapping[str, Any]) -> dict[str, dict[str, int]]:
    """Each Definition family's applications, their word gates (PROTOCOL.md §6) and served MACs (the census's, read
    from word shapes)."""
    classes = census["classes"]
    out: dict[str, Counter[str]] = defaultdict(Counter)
    for d, n in Counter(a.definition for a in emitted.applications).items():
        c = classes[d]
        out[c["family"]].update({"applications": n, "gates": n * c["gates"], "served_macs": n * c["served_macs"]})
    return {f: dict(c) for f, c in sorted(out.items())}


def instance(descriptor: bytes, owner: Sequence[int | None], theta: Sequence[int], gamma: int,
             alpha: Sequence[int]) -> bytes:
    """The policy check's instance (`InferenceOnlyVerifier.Desc`: θ and an owner per root node) of the Program whose
    canonical descriptor is ``descriptor``."""
    return json.dumps({"program": descriptor.decode(), "theta": list(theta),
                       "owner": ["input" if b is None else b for b in owner], "gamma": gamma, "alpha": list(alpha)},
                      separators=(",", ":")).encode()


def emit(configuration: Any, config_json: bytes, advice: Sequence[Any]) -> tuple[Any, Any]:
    """The epoch ``advice`` plans: its program function and the plans' precheck."""
    from verity_vllm.compiler.epoch import Compiler
    from verity_vllm.extensions import DEFAULT

    compiler = Compiler(DEFAULT.resolve(configuration, config_json), (), advice_bits(advice))
    for r in advice:
        compiler.feed(r)
    return compiler.emitted(), compiler.prechecked()


def description(emitted: Any) -> dict[str, int]:
    from verity_vllm.compiler.circuit import size

    nodes, size_bytes = size(emitted)
    return {"nodes": nodes, "bytes": size_bytes, "applications": len(emitted.applications)}


def measure(configuration: str, p: Mapping[str, Parameter], out: Path) -> Measured:
    from verity.circuits import codec
    from verity.circuits.census import census as take_census
    from verity.circuits.program import is_registered
    from verity_vllm.configuration import load
    from verity_vllm.errors import Refused as AdapterRefused

    if not p["checkpoint"]:
        raise Refused("--checkpoint: the directory whose config.json the configuration serves")
    if p["division"] not in DIVISIONS:
        raise Refused(f"--division {p['division']}: one of {', '.join(DIVISIONS)}; a session's rows share every "
                      "step's batch and scan nodes with the other sessions', so a per-session division is "
                      "division-inexpressible until the policy's check takes blocks inside a node")
    for k in ("requests", "prompt_tokens", "steps", "every_steps"):
        if int(p[k]) < 1:
            raise Refused(f"--{k.replace('_', '-')}: a positive integer")
    try:
        c = load(configuration)
    except AdapterRefused as e:
        raise Refused(str(e)) from e
    config_json = (Path(str(p["checkpoint"])) / "config.json").read_bytes()
    shape = {k: int(p[k]) for k in ("requests", "prompt_tokens", "steps", "accepted", "every_steps")}
    advice = records(c, **shape)
    parts: dict[str, Any] = {"layers": json.loads(config_json).get("num_hidden_layers"), "ranks": c.world}
    try:
        emitted, prechecked = emit(c, config_json, advice)
        program = emitted.program
    except (AdapterRefused, TypeError, ValueError) as e:
        (out / "parts.json").write_text(json.dumps({**parts, "refused": str(e)}, indent=1, sort_keys=True) + "\n")
        return Measured({"unregistered_input_bits": [], "description_bytes_per_token": []},
                        Guard(False, f"the planned epoch's Program did not build: {e}"), {})
    tokens = served(advice)
    census = take_census(program)
    owner = owners(emitted, len(kinds(program)), program.root.body.nodes, str(p["division"]))
    shown = profile(program, owner, census)
    size = description(emitted)
    grown = {}
    for axis, k in (("rows", "requests"), ("steps", "steps")):
        doubled = description(emit(c, config_json, records(c, **{**shape, k: 2 * shape[k]}))[0])
        grown[axis] = {"at": [shape[k], 2 * shape[k]], **{q: [size[q], doubled[q], doubled[q] / size[q]] for q in size}}
    parts.update({
        "division": p["division"], "served_tokens": tokens, "approximate": census["approximate"], **shown,
        "description": {**size, "growth": grown},
        "advice_bits_per_token": advice_bits(advice) / tokens,
        "crossing_bits_per_token": sum(shown["crossing_bits"].values()) / tokens,
        "families": families(emitted, census),
        "prechecked": {"calls": prechecked.calls, "accepted": prechecked.accepted, "refused": dict(prechecked.refused)},
    })
    theta = [k for k, nd in enumerate(program.root.body.nodes) if is_registered(nd.fn)]
    (out / "instance.json").write_bytes(instance(codec.canonical_json(codec.encode_program(program)), owner, theta,
                                                 shown["gamma"], shown["alpha"]))
    (out / "parts.json").write_text(json.dumps(parts, indent=1, sort_keys=True) + "\n")
    a, b = shown["alpha"]
    return Measured({"unregistered_input_bits": [shown["worst"]["total"]],
                     "description_bytes_per_token": [size["bytes"] / tokens]},
                    Guard(True, f"the Program builds and every body passes the circuit language's check; "
                                f"OUT/instance.json is the policy's at (Γ, α) = ({shown['gamma']}, {a}/{b})"), {})


BENCHMARK = Benchmark(
    question="What does an honest workload's registered Program look like to Verity: each block's unregistered input, "
             "the description's size, and what crosses its blocks?",
    numbers=(Number("unregistered_input_bits", "the worst block's unregistered input bits at the division (the "
                    "policy's k)", "lower"),
             Number("description_bytes_per_token", "bytes of the Program's description per served token", "lower")),
    baseline="none: what the adapter registers for an honest epoch, read off its Program; nothing is served",
    guard="the planned epoch's Program builds and every body passes the circuit language's check; the guard of record "
          "is the policy's Lean check, `inference-only-verifier --policy OUT/instance.json` "
          "(InferenceOnlyVerifier.Desc), at the reported (Γ, α), run where Lean is installed",
    parameters=PARAMETERS,
    measure=measure,
)
