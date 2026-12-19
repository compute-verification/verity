"""The generators: each a pure function of (seed, parameters) to records, by name and version in `GENERATORS`."""
from __future__ import annotations

import random
from collections.abc import Callable, Mapping
from typing import Any


def fixed_window_completions(seed: int, p: Mapping[str, Any]) -> list[dict[str, Any]]:
    """``count`` `/v1/completions` bodies of one window of ``window_steps`` steps: each prompt a chat head of ``heads``
    (in the endpoint's tokens, BOS first), then ``filler``, cut so that ``tail`` ends it, to a length log-uniform in
    ``prompt_tokens`` (LO, HI); greedy, ``ignore_eos``, ``max_tokens`` ``window_steps``, streamed, a seed of its own."""
    lo, hi = p["prompt_tokens"]
    heads, tail, filler = p["heads"], p["tail"], p["filler"]
    rng, seeds, out = random.Random(seed), random.Random(f"{seed}/seeds"), []
    for j in range(p["count"]):
        rng.expovariate(1.0)  # the draws are those of the varied load, whose arrival times a fixed window drops
        length = round(lo * (hi / lo) ** rng.random())
        prompt = ((heads[rng.randrange(len(heads))] + filler)[:max(0, length - len(tail))] + tail)[:length]
        rng.randint(1, p["window_steps"])
        user = f"fixed.{j:05d}"
        out.append({"model": p["model"], "user": user, "prompt": prompt, "max_tokens": p["window_steps"],
                    "temperature": 0.0, "top_p": 1.0, "seed": seeds.randrange(1 << 32), "stop": [], "stream": True,
                    "return_token_ids": True, "ignore_eos": True})
    return out


def token_requests(seed: int, p: Mapping[str, Any]) -> list[dict[str, Any]]:
    """``count`` `/v1/completions` bodies without a model: each ``prompt`` token ids drawn uniformly from
    ``token_ids`` (LO, HI: LO inclusive, HI not), of a length uniform in ``prompt_tokens`` (LO, HI, both inclusive);
    ``max_tokens`` uniform in ``output_tokens`` (likewise); ``sampling``'s members as they are; a seed of its own."""
    low, high = p["token_ids"]
    (p_lo, p_hi), (o_lo, o_hi) = p["prompt_tokens"], p["output_tokens"]
    if not (0 <= low < high and 1 <= p_lo <= p_hi and 1 <= o_lo <= o_hi):
        raise ValueError(f"token-requests: token_ids {[low, high]} is not a nonempty range of ids, or prompt_tokens "
                         f"{[p_lo, p_hi]} or output_tokens {[o_lo, o_hi]} not a range of positive lengths")
    rng, out = random.Random(seed), []
    for _ in range(p["count"]):
        n = rng.randint(p_lo, p_hi)
        out.append({**p["sampling"], "prompt": [rng.randrange(low, high) for _ in range(n)],
                    "max_tokens": rng.randint(o_lo, o_hi), "seed": rng.randrange(1 << 32)})
    return out


GENERATORS: dict[tuple[str, int], Callable[[int, Mapping[str, Any]], list[Any]]] = {
    ("fixed-window-completions", 1): fixed_window_completions,
    ("token-requests", 1): token_requests,
}
