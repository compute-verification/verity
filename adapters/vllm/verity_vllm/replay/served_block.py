"""A replay of a stage-one block held to the served block: the requests it is given (`before`, `params`), where it
first leaves the served steps (`first`), what of it differs (`differs`), and a step of its digests (`step_of`)."""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

__all__ = ["STEP_FIELDS", "UNAPPLIED", "before", "differs", "first", "params", "sampled", "step_of"]

#: the fields of a step's record a replay is read against, beside its tokens (`recorder.step_trace`): the requests it
#: ran, each from which position and for how many tokens, those new, resumed, served from the cache and preempted in
#: it, what each emitted, and those it finished
STEP_FIELDS = ("rows", "new", "resumed", "cache_hit", "preempted", "emitted", "finished")

#: the sampling fields of an arrival that a replay does not give its engine, each with the values at which vLLM's
#: sampler does nothing for it: a request served at another is refused
UNAPPLIED = {"min_p": (0, 0.0), "presence_penalty": (0, 0.0), "frequency_penalty": (0, 0.0), "repetition_penalty": (1, 1.0),
             "min_tokens": (0,), "logit_bias": ({},), "n": (1,), "stop": ([], ""), "stop_token_ids": ([],)}


def step_of(index: Mapping[str, Any], step: int) -> Mapping[str, Any]:
    """Step ``step`` of a replay's digests, which hashed it."""
    at = next((x for x in index["steps"] if x["step"] == step), None)
    if at is None:
        raise RuntimeError(f"a replay that was to hash step {step} of its block hashed {[x['step'] for x in index['steps']]}")
    return at


def before(w: Mapping[str, Any], step: int) -> list[dict[str, Any]]:
    """Each request of the stage-one block ``w`` with the token ids it had before step ``step``: its prompt and the
    tokens it had emitted, under the id a recording names it by (`engine_driver.external_id`), with its seed, how
    it samples (`sampled`) and how many tokens it had emitted (`emitted`)."""
    from verity_vllm.recorder.engine_driver import external_id

    had = {h["id"]: (h, [*h["prompt"], *h["tokens"]]) for h in (*w["held"], *w["arrivals"])}
    for s in sorted(w["steps"]):
        if s >= step:
            break
        for rid, ids in w["steps"][s]["tokens"].items():
            had[rid][1].extend(ids)
    return [{"request_id": external_id(rid), "prompt_token_ids": ids, "seed": r["sampling"].get("seed"), **sampled(r["sampling"]),
             "emitted": len(ids) - len(r["prompt"])} for rid, (r, ids) in had.items()]


def sampled(s: Mapping[str, Any]) -> dict[str, Any]:
    """How a request of the advice samples, as a run header's request record states it: what `params` gives the
    replay's engine."""
    return {"temperature": float(s.get("temperature", 0.0)), "top_p": float(s.get("top_p", 1.0)), "top_k": int(s.get("top_k", 0) or 0)}


def params(r: Mapping[str, Any]) -> Any:
    """vLLM's sampling parameters of a request of the advice, as a replay gives them to its engine."""
    from vllm import SamplingParams

    s = r["sampling"]
    off = {k: s[k] for k, neutral in UNAPPLIED.items() if s.get(k) is not None and s[k] not in neutral
           and (k != "stop_token_ids" or s.get("ignore_eos"))}
    if off:
        raise RuntimeError(f"{r['id']} was served with {off}, which a replay does not give its engine")
    return SamplingParams(n=1, temperature=s.get("temperature", 0.0), top_p=s.get("top_p", 1.0), top_k=s.get("top_k", 0),
                          seed=s.get("seed"), max_tokens=s.get("max_tokens"), ignore_eos=bool(s.get("ignore_eos")),
                          detokenize=False)


def first(w: Mapping[str, Any], got: Mapping[str, Any]) -> dict[str, Any]:
    """Where a replay first leaves the served block ``w`` (``first``), and nothing where its steps are the served
    ones: the step, counted from the block's first, how many tokens the served step ran of each of its requests
    (``scheduled``), each field of its record that differs (`STEP_FIELDS`), served and replayed, and whether the
    tokens it emitted do, which are named and never given."""
    for s in sorted({*w["steps"], *got["steps"]}):
        a, b = w["steps"].get(s, {}), got["steps"].get(s, {})
        fields = {f: {"served": a.get(f), "replayed": b.get(f)} for f in STEP_FIELDS if a.get(f) != b.get(f)}
        tokens = "tokens" in b and a.get("tokens") != b["tokens"]
        if fields or tokens:
            return {"first": {"step": s - w["lo"], "scheduled": [int(r[2]) for r in a.get("rows", ())],
                              "fields": fields, "tokens": tokens}}
    return {}


def differs(w: Mapping[str, Any], got: Mapping[str, Any]) -> list[str]:
    """Where a replay (`window_rerun.Rerun.window`'s result) is not the served block ``w``: of its steps' rows, its
    tokens, and its closing boundary (the step it falls before, the requests open there, their generators, the cache's
    index, which boundary holds each cached block's pages, and on every rank the K/V rows), those that differ."""
    served, closing = w["closing"], json.loads((Path(got["closing_dir"]) / "index.json").read_text())
    out = []
    if {s: r["rows"] for s, r in w["steps"].items()} != {s: r["rows"] for s, r in got["steps"].items()}:
        out.append("steps")
    if {rid: t for rid, t in w["tokens"].items() if t} != {rid: t for rid, t in got["tokens"].items() if t}:
        out.append("tokens")
    for name in ("held", "generators", "from", "pool"):
        if served[name] != closing[name]:
            out.append(f"closing {name}")
    if served["at"]["before_step"] != closing["at"]["before_step"]:
        out.append("closing step")
    ranks = (got["closing"]["against"] or {}).get("ranks")
    if not ranks or any(r["differing"] for r in ranks):
        out.append("closing K/V")
    return out
