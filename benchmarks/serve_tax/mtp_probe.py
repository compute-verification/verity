"""The speculative decoder's acceptance on a running server, greedy and sampled, on chat prompts and on random-token
prompts (as vLLM's client builds a trace's prompts from its hash ids), each arm with the target's probability of its
top token and of the token it emitted, from the logprobs it returns.

With a greedy draft (vLLM's default ``draft_sample_method``) the rejection sampler takes the draft's probability as 1,
so a sampled request accepts a draft token with the target's probability of it after temperature and top-p: where the
target's top token is unlikely, sampled acceptance is low however good the draft is.
"""
from __future__ import annotations

import json
import math
import random
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CHAT = ("Explain how a hash table resolves collisions, with a short Python example.",
        "Write a bash script that finds the ten largest files under a directory.",
        "Summarize the causes of the French Revolution in five sentences.",
        "What is the difference between a process and a thread? Answer for a beginner.",
        "Write a SQL query that returns each customer's three most recent orders.",
        "Describe how TCP's congestion control reacts to packet loss.",
        "Give a recipe for a vegetarian lasagna with quantities.",
        "Prove that the square root of two is irrational.")
GREEDY = {"temperature": 0.0}
ACCEPTED_AT = "vllm:spec_decode_num_accepted_tokens_per_pos_total"


def _post(port: int, path: str, body: dict) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:  # noqa: S310
        return json.loads(r.read())


def counters(port: int) -> dict[str, float]:
    """The draft and accepted token counters, and the accepted ones by draft position (``pos0``…)."""
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=30) as r:
        text = r.read().decode()
    out: dict[str, float] = {}
    for line in text.splitlines():
        name = line.split("{", 1)[0].split(" ", 1)[0]
        key = {"vllm:spec_decode_num_draft_tokens_total": "draft_tokens",
               "vllm:spec_decode_num_accepted_tokens_total": "accepted"}.get(name)
        if name == ACCEPTED_AT:
            key = "pos" + line.split('position="', 1)[1].split('"', 1)[0]
        if key:
            out[key] = out.get(key, 0.0) + float(line.rsplit(" ", 1)[1])
    return out


def _chat(port: int, served: str, prompt: str, sampling: dict, max_tokens: int) -> list[tuple[float, float]]:
    r = _post(port, "/v1/chat/completions", {"model": served, "messages": [{"role": "user", "content": prompt}],
                                             "max_tokens": max_tokens, "ignore_eos": True, "logprobs": True,
                                             "top_logprobs": 1, **sampling})
    return [(math.exp(t["logprob"]), math.exp(max(x["logprob"] for x in t["top_logprobs"])))
            for t in r["choices"][0]["logprobs"]["content"]]


def _tokens(port: int, served: str, prompt: list[int], sampling: dict, max_tokens: int) -> list[tuple[float, float]]:
    """Sent as the ids' text, which the server tokenizes again, as vLLM's client sends a trace's prompts."""
    text = _post(port, "/detokenize", {"model": served, "tokens": prompt})["prompt"]
    r = _post(port, "/v1/completions", {"model": served, "prompt": text, "max_tokens": max_tokens, "ignore_eos": True,
                                        "logprobs": 1, **sampling})
    lp = r["choices"][0]["logprobs"]
    return [(math.exp(t), math.exp(max(top.values()))) for t, top in zip(lp["token_logprobs"], lp["top_logprobs"])]


def probe(port: int, served: str, out: Path, sampled: dict, requests: int = 8, max_tokens: int = 256,
          prompt_len: int = 640, concurrency: int = 4) -> dict:
    """Each arm's acceptance (accepted over drafted tokens, and by position), and the target's mean probability of its top
    token (``p_top``) and of the emitted one (``p_emitted``), written to ``out``/probe.json and returned."""
    rng = random.Random(0)
    randoms = [[rng.randrange(1000, 100000) for _ in range(prompt_len)] for _ in range(requests)]
    arms = {"chat-greedy": (_chat, CHAT, GREEDY), "chat-sampled": (_chat, CHAT, sampled),
            "random-greedy": (_tokens, randoms, GREEDY), "random-sampled": (_tokens, randoms, sampled)}
    res = {}
    out.mkdir(parents=True, exist_ok=True)
    for name, (send, prompts, sampling) in arms.items():
        before, t = counters(port), time.monotonic()
        try:
            with ThreadPoolExecutor(concurrency) as pool:
                got = list(pool.map(lambda p: send(port, served, p, sampling, max_tokens), prompts[:requests]))
        except urllib.error.HTTPError as e:
            res[name] = {"refused": f"HTTP {e.code}: {e.read().decode(errors='replace')[:2000]}", "sampling": sampling}
            (out / "probe.json").write_text(json.dumps(res, indent=1))
            continue
        after = counters(port)
        d = {k: after.get(k, 0.0) - before.get(k, 0.0) for k in after}
        probs = [x for g in got for x in g]
        res[name] = {"requests": len(got), "tokens": len(probs), "wall_s": round(time.monotonic() - t, 2),
                     "acceptance": d.get("accepted", 0) / d["draft_tokens"] if d.get("draft_tokens") else None,
                     "per_position": [d[k] / (d["draft_tokens"] / len([p for p in d if p.startswith("pos")]))
                                      for k in sorted((k for k in d if k.startswith("pos")), key=lambda k: int(k[3:]))]
                     if d.get("draft_tokens") else None,
                     "p_top": sum(p for _, p in probs) / len(probs), "p_emitted": sum(p for p, _ in probs) / len(probs),
                     "sampling": sampling}
        (out / "probe.json").write_text(json.dumps(res, indent=1))
    return res
