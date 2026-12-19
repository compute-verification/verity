"""What Verity's matmul path does to a model's quality: one checkpoint's perplexity on windows of an input dataset (a
text dataset's records tokenized as one stream, or records of token ids) with every decoder linear computed by the path,
over its perplexity with every linear computed as shipped."""

from __future__ import annotations

import contextlib
from collections import defaultdict
import json
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from ..bench import Benchmark, Guard, Measured, Number, Parameter, Refused, digests

CONFIGURATIONS = ("pearl-c",)
"""The matmul paths: `pearl-c` is PoUW's served Pearl-C kernel on sm_90a, x and W in BF16, y in BF16."""

PARAMETERS: dict[str, Parameter] = {
    "checkpoint": "", "dataset": "wikitext2_test", "split": "", "windows": 16, "context": 2048, "repetitions": 3,
    "tolerance": 1e-3, "kernel": "", "cubin": ""}


def tokens(record: Any) -> list[int]:
    """A record's token ids: the record itself, a list of ints, or a completion request's ``prompt`` of token ids."""
    ids = record.get("prompt") if isinstance(record, Mapping) else record
    if not isinstance(ids, list) or not all(isinstance(t, int) and not isinstance(t, bool) for t in ids):
        raise Refused("--dataset: its records are not token ids (a list of ints, or a completion request whose prompt "
                      "is one); perplexity reads a dataset of tokenized windows or of text")
    return ids


def windows(records: Sequence[Any], n: int, context: int) -> list[list[int]]:
    """The first ``n`` records' token ids, each cut to ``context`` tokens; each must score at least one token."""
    if len(records) < n:
        raise Refused(f"--windows {n}: the dataset holds {len(records)} records")
    out = [tokens(r)[:context] for r in records[:n]]
    if short := [i for i, w in enumerate(out) if len(w) < 2]:
        raise Refused(f"--dataset: records {short} hold fewer than two tokens, so score none")
    return out


def text(record: Any) -> str:
    """A text dataset's record: the text itself, or an object holding it under ``text``."""
    t = record.get("text") if isinstance(record, Mapping) else record
    if not isinstance(t, str):
        raise Refused("--dataset: a text dataset's record is a string or an object with a string under \"text\"")
    return t


def cut(records: Sequence[Any], n: int, context: int, encode: Callable[[str], list[int]], bos: int | None,
        ) -> list[list[int]]:
    """A text dataset's first ``n`` windows: its records joined by blank lines, encoded without special tokens, cut into
    consecutive windows of ``context`` tokens, each led by ``bos`` where the tokenizer has one."""
    lead = [] if bos is None else [bos]
    body = context - len(lead)
    if body < 1:
        raise Refused(f"--context {context}: a window holds the tokenizer's BOS and at least one token")
    ids = encode("\n\n".join(text(r) for r in records))
    if n * body > len(ids):
        raise Refused(f"--windows {n}: the dataset's text holds {len(ids) // body} windows of {context} tokens")
    return [lead + ids[i * body:(i + 1) * body] for i in range(n)]


def nll(logits: Any, ids: Any) -> tuple[float, int]:
    """The summed negative log-likelihood of tokens 1.. of ``ids`` under ``logits`` (one row a position), in FP32,
    and how many tokens it scores."""
    import torch

    logp = torch.log_softmax(logits[:-1].float(), dim=-1)
    return float(-logp.gather(1, ids[1:, None]).sum()), int(ids.numel() - 1)


def perplexity(model: Any, ws: Sequence[Sequence[int]]) -> float:
    """exp of the mean negative log-likelihood over every scored token of every window, one forward a window."""
    import torch

    total, count = 0.0, 0
    with torch.no_grad():
        for w in ws:
            ids = torch.tensor(w, dtype=torch.long, device=model.device)
            s, n = nll(model(input_ids=ids[None]).logits[0], ids)
            total, count = total + s, count + n
    return math.exp(total / count)


def reference(model: Any, ws: Sequence[Sequence[int]]) -> float:
    """The same perplexity as the model's own loss (``labels``) states it, with no linear replaced."""
    import torch

    total, count = 0.0, 0
    with torch.no_grad():
        for w in ws:
            ids = torch.tensor(w, dtype=torch.long, device=model.device)[None]
            total, count = total + float(model(input_ids=ids, labels=ids).loss) * (len(w) - 1), count + len(w) - 1
    return math.exp(total / count)


def linears(model: Any) -> list[Any]:
    """Every linear but the output embedding, which serving leaves as shipped."""
    import torch

    head = model.get_output_embeddings()
    return [m for m in model.modules() if isinstance(m, torch.nn.Linear) and m is not head]


Product = Callable[[Any], Any]
"""One linear's product: x, its rows the leading dimensions flattened, to y in x's dtype."""


@contextlib.contextmanager
def replaced(model: Any, make: Callable[[Any], Product]) -> Iterator[dict[str, int]]:
    """Each of ``model``'s `linears` computed by the product ``make`` gives for it, made at its first call; yields the
    calls and those whose y was not finite, and restores the model on leaving."""
    import torch

    state = {"calls": 0, "not_finite": 0}
    made: dict[int, Product] = {}

    def forward(m: Any, x: Any) -> Any:
        if id(m) not in made:
            made[id(m)] = make(m)
        y = made[id(m)](x.reshape(-1, x.shape[-1])).reshape(*x.shape[:-1], m.out_features)
        state["calls"] += 1
        state["not_finite"] += not bool(torch.isfinite(y).all())
        return y if m.bias is None else y + m.bias

    mods = linears(model)
    for m in mods:
        m.forward = lambda x, m=m: forward(m, x)
    try:
        yield state
    finally:
        for m in mods:
            del m.forward


def shipped(m: Any) -> Product:
    """The linear as the checkpoint ships it."""
    import torch

    return lambda x: torch.nn.functional.linear(x, m.weight)


class _Exchange:
    """A benchmark's exchange with no engine: each hook's subscribers in order, and the requests filed."""

    def __init__(self) -> None:
        self.subscribers: dict[str, list[Callable[[Any], None]]] = defaultdict(list)
        self.requests: list[tuple[str, Any]] = []

    def subscribe(self, name: str, hook: str, fn: Callable[[Any], None], takes: object = None) -> None:
        self.subscribers[hook].append(fn)

    def request(self, name: str, request: Any) -> None:
        self.requests.append((name, request))

    def emit(self, event: Any) -> None:
        for fn in tuple(self.subscribers[event.hook]):
            fn(event)


def attached(name: str, weights: dict, given: dict) -> Any:
    """What scheme ``name``'s ``attach`` returned on an exchange with no engine: ``weights`` registered by key, phase 0 open."""
    from verity import hooks as H
    from verity.protocols.accounting import scheme as registry
    from verity.protocols.run import schemes as declarations

    scheme = declarations.get(name)
    exchange = _Exchange()
    ctx = {"settings": registry.settings(scheme, given), "gate": None, "private": None}
    on = scheme.attach(exchange, ctx)
    for r in scheme.requests(ctx):
        if (scheme.name, r) not in exchange.requests:
            exchange.request(scheme.name, r)
    exchange.emit(H.RegisteredValues(tuple((str(k), w) for k, w in weights.items()), operands={str(k): k for k in weights}))
    exchange.emit(H.PhaseOpened(0, 0))
    return on


def pearl_c(m: Any, p: Mapping[str, Parameter]) -> Product:
    """The linear as PoUW's served engine computes it: one Pearl-C run on the sm_90a kernel, its salt an in-process
    challenger's coin, each call its own pass."""
    import torch

    kernel = str(p["kernel"]) or str(Path(__file__).resolve().parents[2]
                                     / "verity/protocols/accounting/compute/pouw/prover/kernels/pearl_c_sm90")
    w = m.weight.to(torch.bfloat16).contiguous()
    run = attached("pearl-plus", {0: w}, {"kernel": kernel, "cubin": str(p["cubin"]), "coins": "in-process"}).run

    def product(x: Any) -> Any:
        y = run.gemm(0, x.to(torch.bfloat16).contiguous(), w, None)
        run.end_pass()
        return y.to(x.dtype)
    return product


def tokenizer(checkpoint: str) -> tuple[Callable[[str], list[int]], int | None]:
    """The checkpoint's tokenizer's encoding without special tokens, and its BOS (None where it has none)."""
    from transformers import AutoTokenizer

    t = AutoTokenizer.from_pretrained(checkpoint)
    return (lambda s: t(s, add_special_tokens=False)["input_ids"]), t.bos_token_id


def load(checkpoint: str) -> Any:
    """The checkpoint in BF16 on the GPU."""
    import torch

    if not torch.cuda.is_available():
        raise Refused("quality runs Pearl-C's sm_90a kernel: an H100 or H200 with CUDA")
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(checkpoint, torch_dtype=torch.bfloat16).to("cuda").eval()


def guard(stock: float, ref: float, tolerance: float, states: Sequence[Mapping[str, int]], expected: int) -> Guard:
    """Held where the stock arm, through the same replacement as the path, reproduces the model's own loss within
    ``tolerance`` (relative), and every repetition of the path computed every linear of every window finitely."""
    if abs(stock / ref - 1) > tolerance:
        return Guard(False, f"the stock arm's perplexity {stock:.6g} is not the model's own {ref:.6g} within {tolerance:g}")
    if bad := [i for i, s in enumerate(states) if s["calls"] != expected or s["not_finite"]]:
        s = states[bad[0]]
        return Guard(False, f"repetition {bad[0]} of the path computed {s['calls']} of {expected} linears, "
                            f"{s['not_finite']} not finite")
    return Guard(True, f"the stock arm's perplexity {stock:.6g} is the model's own {ref:.6g} within {tolerance:g}, and "
                       f"each of {len(states)} repetitions of the path computed all {expected} linears finitely")


def measure(configuration: str, p: Mapping[str, Parameter], out: Path) -> Measured:
    """The stock arm once (the shipped model is deterministic) and the path ``repetitions`` times, each with fresh
    coins; the arms' perplexities in ``out``/parts.json."""
    if configuration not in CONFIGURATIONS:
        raise Refused(f"--configuration {configuration}: one of {', '.join(CONFIGURATIONS)}")
    for key in ("checkpoint", "dataset", "cubin"):
        if not p[key]:
            raise Refused({"checkpoint": "--checkpoint: the model's checkpoint directory",
                           "dataset": "--dataset: an input dataset of text or of tokenized windows (library/datasets)",
                           "cubin": "--cubin: Pearl-C's sm_90a cubin, which "
                                    "its kernel's build.sh builds (verity/protocols/accounting/compute/pouw/prover/kernels/pearl_c_sm90)"}[key])
    if bad := [k for k in ("windows", "context", "repetitions") if int(p[k]) < 1]:
        raise Refused(f"{', '.join('--' + k for k in bad)}: a positive integer")
    import input_datasets

    try:
        dataset = input_datasets.open(str(p["dataset"]), str(p["split"]) or None)
        records = list(dataset)
    except input_datasets.Refused as e:
        raise Refused(f"--dataset {p['dataset']}: {e}") from e
    ws = cut(records, int(p["windows"]), int(p["context"]), *tokenizer(str(p["checkpoint"]))) \
        if dataset.kind == "text" else windows(records, int(p["windows"]), int(p["context"]))
    model = load(str(p["checkpoint"]))
    with replaced(model, shipped):
        stock = perplexity(model, ws)
    ref = reference(model, ws)
    arms, states = [], []
    for _ in range(int(p["repetitions"])):
        with replaced(model, lambda m: pearl_c(m, p)) as state:
            arms.append(perplexity(model, ws))
        states.append(dict(state))
    expected = len(linears(model)) * len(ws)
    (out / "parts.json").write_text(json.dumps(
        {"dataset": dataset.identity, "windows": len(ws), "tokens": sum(len(w) - 1 for w in ws), "stock": stock,
         "reference": ref, "path": arms, "states": states}, indent=1, sort_keys=True) + "\n")
    return Measured({"perplexity_ratio": [a / stock for a in arms]},
                    guard(stock, ref, float(p["tolerance"]), states, expected),
                    digests([Path(str(p["cubin"]))]) if Path(str(p["cubin"])).is_file() else {}, dataset.identity)


BENCHMARK = Benchmark(
    question="What does serving with Verity's matmul path do to the model's quality, against the stock model?",
    numbers=(Number("perplexity_ratio", "perplexity on the dataset's windows, the path's over the stock model's",
                    "lower"),),
    baseline="the same checkpoint in BF16 with every linear as shipped, on the same windows",
    guard="the stock arm, through the same linear replacement as the path, reproduces the model's own loss within "
          "--tolerance, and the path computes every decoder linear of every window, each product finite",
    parameters=PARAMETERS,
    measure=measure,
)
