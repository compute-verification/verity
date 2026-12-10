"""GLM-5.3's V1-runner token path on one card against `token_select_nan_first.TokenSelectNanFirst_v1`'s rule and `spec.Accept_v1`,
with two per-step kernels beside it, `act.SiluMul_v2` and `b1_tp2.EmbeddingShard_v1`.  The target's greedy select (`Sampler.greedy_sample`, `torch.argmax` over the gathered logits widened to f32), the MTP draft's (`argmax` over its
bf16 logits) and the greedy verify (`rejection_sample`'s `target_logits.argmax` and `rejection_greedy_sample_kernel`), at GLM-5.3's
vocabulary (V = 154,880, eight shards of 19,360) and five draft tokens.

No model is loaded.  The rows are `rows(seed)`: random logits and crafted ones (ties inside a tile, across tiles and across the
shard boundaries, +0 against -0, all -inf, +inf ties, subnormals, one or several NaNs, a NaN at lane 0), each at the decode
batch sizes in `BATCHES` so the reduction runs at the launch shapes the serve uses.  Each launch runs twice and the two words
must agree; every word is compared with `torch_argmax_rule` and the verify's every output with `accept_rule`.

`silu_and_mul` (`torch.ops._C.silu_and_mul`, the dense and shared-expert MLPs' `SiluAndMul`) runs at one rank's intermediate
widths `SILU_WIDTHS` over every bf16 gate word, each against an up row of ones (its rounded silu), of edge words and of random
words, every output word against `act_rows.silu_mul_expf_rows`.  `vocab_parallel_embedding` (the fused `VocabParallelEmbedding`
gather) runs at rank `EMBED_RANK`'s shard of 19,360 rows of 6,144 bf16 words on ids at and around both ends of the shard, the
vocabulary's ends and random ids: each output row is the shard's row for an id in the shard and zeros otherwise.

GO = the card's compute capability is `--want-cc`, every launch deterministic, and every word equal to its rule.  It writes
`<out>/glm53_v1_token_path_capture.json` and prints `GLM53-V1-TOKEN-PATH GO` or `NO-GO` last.

    python tests/adapters/vllm/tests/properties/glm53_v1_token_path_capture_gpu.py --out DIR --want-cc 10.3
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

RECORD = "glm53_v1_token_path_capture.json"
SCHEMA = "verity-vllm/glm53-v1-token-path-capture/v1"
V = 154_880
SHARD = V // 8
K = 5
BATCHES = (1, 6, 48, 384)
#: one TP8 rank's `silu_and_mul` widths: the shared expert's (2,048 / 8) and the dense layers' (12,288 / 8)
SILU_WIDTHS = (256, 1536)
HIDDEN = 6144
EMBED_RANK = 3
NAN, POS_INF, NEG_INF, NEG_ZERO = 0x7FC0, 0x7F80, 0xFF80, 0x8000


def _bf16_of(x: np.ndarray) -> np.ndarray:
    """bf16 words of f32 values, round to nearest even (no NaN among them)."""
    u = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def is_nan(w: np.ndarray) -> np.ndarray:
    return (np.asarray(w, np.uint16) & 0x7FFF) > 0x7F80


def torch_argmax_rule(words: np.ndarray) -> np.ndarray:
    """Each row's `torch.argmax` by ATen's `greater_or_nan`: the lowest index of a NaN when the row has one, else the lowest
    index of the largest value, +0 equal to -0."""
    w = np.asarray(words, np.uint16)
    f = (w.astype(np.uint32) << 16).view(np.float32)
    nan = is_nan(w)
    out = np.empty(w.shape[0], np.int64)
    for r in range(w.shape[0]):
        if nan[r].any():
            out[r] = int(np.argmax(nan[r]))
        else:
            out[r] = int(np.flatnonzero(f[r] == f[r].max())[0])
    return out


def accept_rule(draft: np.ndarray, target: np.ndarray, bonus: int) -> list[int]:
    """`rejection_greedy_sample_kernel` for one request: the target's argmax at each position up to and including the first
    that differs from the draft, the bonus token after K agreements, -1 in every slot after."""
    out = [-1] * (len(draft) + 1)
    for p, (d, t) in enumerate(zip(draft, target)):
        out[p] = int(t)
        if int(d) != int(t):
            return out
    out[len(draft)] = int(bonus)
    return out


def rows(seed: int) -> dict[str, np.ndarray]:
    """The named crafted rows (each [n, V] bf16 words) and a random set; every row is finite unless its name says otherwise."""
    g = np.random.default_rng(seed)

    def base(n: int, scale: float = 4.0) -> np.ndarray:
        return _bf16_of(g.standard_normal((n, V)).astype(np.float32) * scale)

    out: dict[str, np.ndarray] = {"random": base(64)}
    top = 0x4300  # 128.0, above every random logit
    ties = base(16)
    spots = [(0, 1), (8191, 8192), (1023, 1024), (SHARD - 1, SHARD), (3 * SHARD + 5, 2 * SHARD + 7), (V - 1, V - 2),
             (V - 2, V - 1), (12_345, 120_000), (7 * SHARD, 7 * SHARD - 1), (100, 101)]
    for r, (a, b) in enumerate(spots):
        ties[r, [a, b]] = top
    for r in range(len(spots), 16):
        ties[r, g.choice(V, size=int(g.integers(3, 40)), replace=False)] = top
    out["ties"] = ties
    zeros = (base(8) | 0x8000).astype(np.uint16)  # every lane negative
    for r in range(8):
        a, b = sorted(g.choice(V, size=2, replace=False))
        zeros[r, a], zeros[r, b] = (NEG_ZERO, 0) if r % 2 == 0 else (0, NEG_ZERO)
    out["signed_zero"] = zeros
    out["all_neg_inf"] = np.full((2, V), NEG_INF, np.uint16)
    inf = base(4)
    for r in range(4):
        inf[r, sorted(g.choice(V, size=r + 1, replace=False))] = POS_INF
    out["pos_inf"] = inf
    sub = np.full((4, V), NEG_INF, np.uint16)
    for r in range(4):
        a, b = sorted(g.choice(V, size=2, replace=False))
        sub[r, a], sub[r, b] = 0x0001, 0x0002 if r % 2 else 0x0001
    out["subnormal"] = sub
    nan = base(12)
    nan[0, 77_777] = NAN
    nan[1, [5, 150_000]] = NAN
    nan[2, 0] = NAN
    nan[3, [SHARD, 3]] = (NAN, POS_INF)
    nan[4, V - 1] = 0xFFC1
    nan[5, :] = NAN
    for r in range(6, 12):
        nan[r, g.choice(V, size=int(g.integers(1, 9)), replace=False)] = 0x7F81 + int(g.integers(0, 0x7E))
    out["nan"] = nan
    return out


def _digest(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def _twice(fn) -> tuple[np.ndarray, bool]:
    a, b = fn(), fn()
    return a, bool(np.array_equal(a, b))


def argmax_cases(torch: Any, named: dict[str, np.ndarray]) -> dict[str, Any]:
    """Every named set at every batch size in `BATCHES`, the rows tiled to fill it: f32 (the target's) and bf16 (the draft's)."""
    dev = torch.device("cuda")
    res: dict[str, Any] = {}
    for name, w in named.items():
        want_all = torch_argmax_rule(w)
        for n in BATCHES:
            pick = np.arange(n) % w.shape[0]
            x = torch.from_numpy(w[pick].view(np.int16)).to(dev).view(torch.bfloat16)
            for dt, src in (("f32", lambda x=x: x.to(torch.float32)), ("bf16", lambda x=x: x)):
                got, det = _twice(lambda: src().argmax(dim=-1).cpu().numpy())
                bad = np.flatnonzero(got != want_all[pick])
                res[f"{name}/{dt}/{n}"] = {"rows": n, "deterministic": det, "mismatch": int(bad.size),
                                           "first_bad": [[int(i), int(got[i]), int(want_all[pick][i])] for i in bad[:4]]}
    return res


def verify_cases(torch: Any, named: dict[str, np.ndarray], seed: int) -> dict[str, Any]:
    """`rejection_sample` for all-greedy requests of K drafts each: drafts that agree with the target's argmax for a prefix
    of every length 0 .. K, the target rows picked from the named sets, against `accept_rule`."""
    from vllm.v1.sample import rejection_sampler as RS
    from vllm.v1.sample.metadata import SamplingMetadata
    g = np.random.default_rng(seed + 1)
    pool = np.concatenate(list(named.values()))
    want_rows = torch_argmax_rule(pool)
    B = 48
    pick = g.integers(0, pool.shape[0], size=B * K)
    target = want_rows[pick].reshape(B, K)
    agree = np.arange(B) % (K + 1)
    draft = target.copy()
    for b in range(B):
        if agree[b] < K:
            draft[b, agree[b]] = (target[b, agree[b]] + 1 + int(g.integers(0, V - 1))) % V
    bonus = g.integers(0, V, size=B)
    dev = torch.device("cuda")
    logits = torch.from_numpy(pool[pick].view(np.int16)).to(dev).view(torch.bfloat16).to(torch.float32)
    meta = SamplingMetadata(temperature=None, all_greedy=True, all_random=False, top_p=None, top_k=None, generators={},
                            max_num_logprobs=None, no_penalties=True, prompt_token_ids=None, frequency_penalties=None,
                            presence_penalties=None, repetition_penalties=None, output_token_ids=[[] for _ in range(B)],
                            allowed_token_ids_mask=None, bad_words_token_ids={}, logitsprocs=None)
    cu = torch.tensor(np.cumsum([K] * B), dtype=torch.int32, device=dev)

    def run() -> np.ndarray:
        return RS.rejection_sample(torch.tensor(draft.reshape(-1), dtype=torch.int32, device=dev), [K] * B, K, cu, None,
                                   logits.clone(), torch.tensor(bonus.reshape(B, 1), dtype=torch.int32, device=dev),
                                   meta).cpu().numpy()

    got, det = _twice(run)
    want = np.array([accept_rule(draft[b], target[b], int(bonus[b])) for b in range(B)])
    bad = np.flatnonzero((got != want).any(axis=1))
    return {"requests": B, "deterministic": det, "mismatch": int(bad.size), "words": int(want.size),
            "first_bad": [[int(b), got[b].tolist(), want[b].tolist()] for b in bad[:4]]}


def silu_cases(torch: Any, seed: int) -> dict[str, Any]:
    """Every bf16 gate word at each width in `SILU_WIDTHS`, against ups of ones, edge words and random words."""
    from verity_vllm.definitions.numerics.act_rows import silu_mul_expf_rows
    g = np.random.default_rng(seed + 2)
    edges = np.array([0x0000, 0x8000, 0x7F80, 0xFF80, NAN, 0x7F7F, 0xFF7F, 0x0001, 0x8001, 0x3F80, 0xBF80], np.uint16)
    gates = np.arange(1 << 16, dtype=np.uint32).astype(np.uint16)
    ups = {"ones": np.full(gates.size, 0x3F80, np.uint16), "edges": edges[np.arange(gates.size) % edges.size],
           "random": g.integers(0, 1 << 16, gates.size).astype(np.uint16)}
    dev = torch.device("cuda")
    res: dict[str, Any] = {}
    for I in SILU_WIDTHS:
        R = -(-gates.size // I)
        for name, up in ups.items():
            gu = np.zeros((R, 2 * I), np.uint16)
            gu[:, :I].reshape(-1)[:gates.size] = gates
            gu[:, I:].reshape(-1)[:gates.size] = up
            x = torch.from_numpy(gu.view(np.int16)).to(dev).view(torch.bfloat16)

            def run(x=x, R=R, I=I) -> np.ndarray:
                out = torch.empty((R, I), dtype=torch.bfloat16, device=dev)
                torch.ops._C.silu_and_mul(out, x)
                return out.view(torch.int16).cpu().numpy().view(np.uint16)

            got, det = _twice(run)
            want = silu_mul_expf_rows(gu)["out"]
            bad = np.argwhere(got != want)
            res[f"{I}/{name}"] = {"words": int(want.size), "deterministic": det, "mismatch": int(bad.shape[0]),
                                  "first_bad": [[int(r), int(c), int(got[r, c]), int(want[r, c]), int(gu[r, c]), int(gu[r, I + c])]
                                                for r, c in bad[:4]]}
    return res


def embedding_cases(torch: Any, seed: int) -> dict[str, Any]:
    """The fused vocabulary-parallel gather at rank `EMBED_RANK`'s shard (no padding or added ids, as GLM-5.3's vocabulary
    splits), on edge and random ids."""
    from vllm import _custom_ops as ops
    g = np.random.default_rng(seed + 3)
    lo, hi = EMBED_RANK * SHARD, (EMBED_RANK + 1) * SHARD
    ids = np.array([0, 1, lo - 2, lo - 1, lo, lo + 1, hi - 2, hi - 1, hi, hi + 1, V - 1, *g.integers(0, V, 245),
                    *g.integers(lo, hi, 256)], np.int64)
    weight = g.integers(0, 1 << 16, (SHARD, HIDDEN)).astype(np.uint16)
    dev = torch.device("cuda")
    w = torch.from_numpy(weight.view(np.int16)).to(dev).view(torch.bfloat16)
    res: dict[str, Any] = {}
    for dt in (torch.int32, torch.int64):
        t = torch.from_numpy(ids).to(dev).to(dt)
        got, det = _twice(lambda t=t: ops.vocab_parallel_embedding(t, w, lo, hi, 0, V, V).view(torch.int16).cpu().numpy()
                          .view(np.uint16))
        inside = (ids >= lo) & (ids < hi)
        want = np.zeros((ids.size, HIDDEN), np.uint16)
        want[inside] = weight[ids[inside] - lo]
        bad = np.flatnonzero((got != want).any(axis=1))
        res[str(dt).removeprefix("torch.")] = {"words": int(want.size), "deterministic": det, "mismatch": int(bad.size),
                                               "first_bad": [int(ids[i]) for i in bad[:4]]}
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--want-cc", default="10.3")
    ap.add_argument("--seed", type=int, default=20261209)
    a = ap.parse_args(argv)
    import torch
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cc = ".".join(map(str, torch.cuda.get_device_capability(0)))
    rec: dict[str, Any] = {"schema": SCHEMA, "device": torch.cuda.get_device_name(0), "cc": cc,
                           "sms": torch.cuda.get_device_properties(0).multi_processor_count, "torch": torch.__version__}
    if cc != a.want_cc:
        rec["ok"] = False
        (out / RECORD).write_text(json.dumps(rec, indent=1))
        print(f"device gate: cc {cc}, want {a.want_cc}")
        return 3
    import vllm
    rec["vllm"] = vllm.__version__
    named = rows(a.seed)
    rec["rows"] = {k: {"n": int(v.shape[0]), "sha256": _digest(v)} for k, v in named.items()}
    rec["argmax"] = argmax_cases(torch, named)
    rec["verify"] = verify_cases(torch, named, a.seed)
    rec["errors"] = {}
    for key, fn in (("silu", silu_cases), ("embedding", embedding_cases)):
        try:
            rec[key] = fn(torch, a.seed)
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as e:
            rec["errors"][key] = f"{type(e).__name__}: {str(e)[:400]}"
            rec[key] = {}
    cases = [*rec["argmax"].values(), rec["verify"], *rec["silu"].values(), *rec["embedding"].values()]
    rec["words"] = {"argmax": sum(c["rows"] for c in rec["argmax"].values()), "verify": rec["verify"]["words"],
                    "silu": sum(c["words"] for c in rec["silu"].values()),
                    "embedding": sum(c["words"] for c in rec["embedding"].values())}
    rec["mismatch"] = sum(c["mismatch"] for c in cases)
    rec["ok"] = not rec["errors"] and all(c["deterministic"] for c in cases) and rec["mismatch"] == 0
    (out / RECORD).write_text(json.dumps(rec, indent=1, sort_keys=True))
    for section in ("argmax", "silu", "embedding"):
        for k, c in rec[section].items():
            if c["mismatch"] or not c["deterministic"]:
                print(section, k, c)
    print("verify", {k: rec["verify"][k] for k in ("requests", "deterministic", "mismatch", "words")}, "errors", rec["errors"])
    print(f"GLM53-V1-TOKEN-PATH {'GO' if rec['ok'] else 'NO-GO'} words={json.dumps(rec['words'])} mismatch={rec['mismatch']}")
    return 0 if rec["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
