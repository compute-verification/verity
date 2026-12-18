"""Whether a served engine writes a request's KV in the step that computes it: each variant (`VARIANTS`) is an engine built
as a replay's (`replay.engine`, in a process of its own) from an arm's server line, and serves synthetic prompts under
its cases (`case_prefill`, `case_warm`, `case_marked`, `case_wide`, `case_mixed`), digesting the request's cache rows after the step.

    kv_writes.py --checkpoint DIR [--tp 8] [--variants NAME,...] --private DIR --out DIR

A row is unwritten when every byte of it is still what the block held before the step: zero on a fresh engine, `MARK`
in a block filled before the case. Each variant's VARIANT.json has, per case, every KV layer's rows and unwritten rows
(MLA latent and indexer key layers, the MTP draft layer among them) with the SHA-512 of the rows before and after, the
tokens and their text, and each request's emitted count a step; kv_writes.json has the summary. The prompts are
synthetic (`prompt`), so the texts are no request's values.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import history as H  # noqa: E402 (beside this file)
import replay as R  # noqa: E402
import serve_tax as S  # noqa: E402
import tp_state as T  # noqa: E402

#: the byte a case fills blocks with before its step: NaN in bf16 and in e4m3
MARK = T.FILL
#: the pool every variant's engine is built with, in blocks (64 tokens a block on GLM-5.3: past its context limit)
BLOCKS = 8192
#: prompt tokens: a prefill of at most 1,024 tokens alone (`SHORT`), one beside a decode (`MIXED`), one over 1,024 (`LONG`)
SHORT, MIXED, LONG = 640, 300, 3000
OUT_TOKENS = 32


@dataclass(frozen=True)
class Variant:
    arm: str
    what: str
    fix: bool = False
    args: tuple[str, ...] = ()
    env: dict = field(default_factory=dict)
    drop: tuple = ()


VARIANTS = {
    "stock": Variant("prod", "the pin as it ships for the model at the recipe's line (MTP on), V1 runner, nothing of ours"),
    "topk-only": Variant("prod-steps", "the recipe's line with the canonical top-k alone, which a B300 needs: no record, "
                         "no route capture, no fix", drop=S.ROUTES),
    "served": Variant("prod-record-routes", "the served line's engine and plugins (canonical top-k, route capture), no fix"),
    "fixed": Variant("prod-record-routes", "the served line with the captured KV writes fixed (`captured_kv_writes`)",
                     fix=True),
    "full-decode-only": Variant("prod-record-routes", "the served line, no fix, CUDA graphs for uniform decodes only",
                                args=S.FULL_DECODE_ONLY),
    "no-breakable": Variant("prod-record-routes", "the served line, no fix, vLLM's breakable CUDA graphs off",
                            env={"VLLM_USE_BREAKABLE_CUDAGRAPH": "0"}),
}


def arm_of(v: Variant) -> S.Arm:
    """The variant's arm: the arm's general plugins with the fix's entry (`serve_tax.KV_WRITES`) where ``v.fix``, else without."""
    arm = S.ARMS[v.arm]
    general = tuple(g for g in arm.general if g not in (*S.KV_WRITES, *v.drop)) + (S.KV_WRITES if v.fix else ())
    return replace(arm, general=general, args=(*arm.args, *v.args), env={**arm.env, **v.env})


def prompt(tok: Any, n: int, salt: int) -> list[int]:
    """A prompt of at least ``n`` tokens, plain text (the checkpoint's tokenizer holds no chat template): numbered
    facts and a question about one of them."""
    cities = ("Lisbon", "Oslo", "Lima", "Hanoi", "Accra", "Quito", "Perth", "Tunis", "Riga", "Cusco", "Dakar", "Lhasa")
    facts, ids = [], []
    while len(ids) < n:
        i = len(facts)
        facts.append(f"Fact {i + 1}: {cities[(i * 5 + salt) % len(cities)]} is {(i * 37 + salt * 11) % 900 + 40} km "
                     f"from the nearest port and was founded {(i * 53 + salt) % 700 + 300} years ago.")
        text = ("Read these facts.\n" + "\n".join(facts) +
                "\nQuestion: Which city does fact 3 name, and how far is it from a port?\nAnswer:")
        ids = [int(t) for t in tok.encode(text)]
    return ids


def rows(worker: Any, ids: list[list[int]], lo: int, hi: int, block_size: int, byte: int) -> dict[str, Any]:
    """This rank's KV rows ``lo`` … ``hi`` - 1 of a request (``ids``: its blocks, one list a KV cache group): per layer the
    rows, the rows whose every byte is ``byte``, the rows' SHA-512 before the step (every byte ``byte``) and now. A
    layer whose block is not slot-major (``slot_major`` false) is read as its block's bytes in ``block_size`` equal
    rows, which tell a layer written from one left whole but not which token's row is which."""
    import torch

    runner = T.runner_of(worker)
    T._sync()
    out = []
    for name, t in T.kv_layers(runner):
        if (t[0].numel() * t.element_size()) % block_size:
            out.append({"name": name, "skipped": list(t.shape)})
            continue
        mine = list(ids[H._group_of(runner, name)])
        sel = mine[lo // block_size:-(-hi // block_size)]
        u8 = t.index_select(0, torch.as_tensor(sel, dtype=torch.long, device=t.device)).contiguous().view(torch.uint8)
        r = u8.reshape(len(sel) * block_size, -1)[lo % block_size:lo % block_size + hi - lo]
        out.append({"name": name, "slot_major": t.ndim >= 2 and t.shape[1] == block_size, "rows": int(r.shape[0]),
                    "unwritten": int((r == byte).all(dim=1).sum()),
                    "before_sha512": hashlib.sha512(bytes([byte]) * r.numel()).hexdigest(),
                    "sha512": hashlib.sha512(r.cpu().numpy().tobytes()).hexdigest()})
    return {"rank": T.rank_record(worker)["rank"], "layers": out}


def fill_except(worker: Any, keep: list[int], byte: int) -> int:
    """Every block but the null block and ``keep`` set to ``byte``."""
    n = T.runner_of(worker).kv_cache_config.num_blocks
    return T.fill_blocks(worker, sorted(set(range(1, n)) - set(keep)), byte)


def fix_state(worker: Any) -> dict[str, Any]:
    """Whether this rank's process holds the fix, and what wraps its model and its drafter's (a breakable CUDA graph's
    wrapper where vLLM turned those graphs on)."""
    runner = T.runner_of(worker)
    m = sys.modules.get("verity_vllm.recorder.captured_kv_writes")
    drafter = getattr(getattr(runner, "drafter", None), "model", None)
    return {"fix": bool(m and m.installed()), "model": type(runner.model).__name__,
            "drafter": drafter and type(drafter).__name__}


def kinds(layers: list[dict[str, Any]], draft: int | None) -> dict[str, list[dict[str, Any]]]:
    """The layers by kind: the MLA latent and the indexer keys of the model's layers, and the MTP draft layer's
    (index ``draft`` and above)."""
    out: dict[str, list[dict[str, Any]]] = {}
    for x in layers:
        index = next((int(t) for t in x["name"].split(".") if t.isdigit()), -1)
        kind = "draft" if draft is not None and index >= draft else ("indexer" if "indexer" in x["name"] else "mla")
        out.setdefault(kind, []).append(x)
    return out


class Engine:
    def __init__(self, eng: Any) -> None:
        self.eng, self.sched = eng, eng.engine_core.engine_core.scheduler
        self.block_size = self.sched.cache_config.block_size
        hf = eng.vllm_config.model_config.hf_text_config
        self.draft = int(hf.num_hidden_layers) if eng.vllm_config.speculative_config is not None else None

    def blocks(self, rid: str) -> list[list[int]]:
        return [list(g) for g in self.sched.kv_cache_manager.get_block_ids(rid)]

    def rows(self, rid: str, lo: int, hi: int, byte: int) -> dict[str, Any]:
        ranks = self.eng.collective_rpc(rows, args=(self.blocks(rid), lo, hi, self.block_size, byte))
        r0 = next(r for r in ranks if r["rank"] == 0)
        layers = r0["layers"]
        read = [x for x in layers if "rows" in x]
        return {"rows": [lo, hi], "ranks_equal": all(r["layers"] == layers for r in ranks), "layers": layers,
                "unwritten": {kind: f"{sum(x['unwritten'] == x['rows'] for x in ls)} of {len(ls)} layers, "
                                    f"{sum(x['unwritten'] for x in ls)} of {sum(x['rows'] for x in ls)} rows"
                              for kind, ls in kinds(read, self.draft).items()},
                "skipped": len(layers) - len(read)}

    def drain(self) -> None:
        ec = self.eng.engine_core.engine_core
        while self.eng.has_unfinished_requests() or getattr(ec, "batch_queue", None):
            self.eng.step()

    def serve(self, reqs: dict[str, list[int]], at: dict[str, int] | None = None,
              watch: tuple[str, Any] | None = None) -> dict[str, Any]:
        """``reqs`` (id -> prompt ids) greedily to `OUT_TOKENS`, each added before its step of ``at`` (default 0);
        ``watch`` (id, callback) runs the callback once, right after the step that emits that request's first token."""
        params = R.params({"sampling": {"temperature": 0.0, "ignore_eos": True}, "max_tokens": OUT_TOKENS})
        pending = sorted(reqs, key=lambda r: (at or {}).get(r, 0))
        out: dict[str, Any] = {r: {"emitted": []} for r in reqs}
        seen: dict[str, int] = {r: 0 for r in reqs}
        k, watched = 0, None
        while self.eng.has_unfinished_requests() or pending:
            while pending and (at or {}).get(pending[0], 0) <= k:
                rid = pending.pop(0)
                self.eng.add_request(rid, {"prompt_token_ids": reqs[rid]}, params)
            k += 1
            for o in self.eng.step():
                c = o.outputs[0]
                if len(c.token_ids) > seen[o.request_id]:
                    out[o.request_id]["emitted"].append([k, len(c.token_ids) - seen[o.request_id]])
                    seen[o.request_id] = len(c.token_ids)
                if o.finished:
                    out[o.request_id]["tokens"] = [int(t) for t in c.token_ids]
            if watch and watched is None and seen[watch[0]]:
                watched = watch[1]()
        self.drain()
        return {"requests": out, "watched": watched}


def case_prefill(e: Engine, tok: Any, short: list[int]) -> dict[str, Any]:
    """The short prompt alone on the fresh engine (every block zero): its rows after its prefill step."""
    got = e.serve({"short": short}, watch=("short", lambda: e.rows("short", 0, len(short), 0)))
    return {"prompt_tokens": len(short), "rows_after_prefill": got["watched"], **_texts(tok, got)}


def case_marked(e: Engine, tok: Any, short: list[int]) -> dict[str, Any]:
    """The short prompt alone, every block filled with `MARK` first: its rows after its prefill step."""
    e.sched.reset_prefix_cache()
    e.eng.collective_rpc(fill_except, args=([], MARK))
    got = e.serve({"short": short}, watch=("short", lambda: e.rows("short", 0, len(short), MARK)))
    return {"prompt_tokens": len(short), "rows_after_prefill": got["watched"], **_texts(tok, got)}


def case_wide(e: Engine, tok: Any, short: list[int], other: list[int]) -> dict[str, Any]:
    """The short prompt prefilled in one step with another, over 1,024 tokens, into blocks filled with `MARK`."""
    e.sched.reset_prefix_cache()
    e.eng.collective_rpc(fill_except, args=([], MARK))
    got = e.serve({"short": short, "other": other}, watch=("short", lambda: e.rows("short", 0, len(short), MARK)))
    return {"step_tokens": len(short) + len(other), "rows_after_prefill": got["watched"], **_texts(tok, got)}


def case_warm(e: Engine, tok: Any, short: list[int], long: list[int]) -> dict[str, Any]:
    """The long prompt served alone, the prefix cache emptied, then the short prompt alone: its tokens on a warmed
    engine."""
    e.sched.reset_prefix_cache()
    e.serve({"long": long})
    e.sched.reset_prefix_cache()
    return _texts(tok, e.serve({"short": short}))


def case_mixed(e: Engine, tok: Any, mixed: list[int], long: list[int]) -> dict[str, Any]:
    """A long request decoding, then a short prompt added: the step that prefills it beside the decode (with MTP, the
    decode's draft tokens) is at most 1,024 tokens and no uniform decode. Every block but the long request's is filled
    with `MARK` right before the short prompt is added; the short prompt's rows after that step (the draft layer's
    are the MTP drafter's, which computes them in the same step)."""
    e.sched.reset_prefix_cache()
    keep = lambda: e.eng.collective_rpc(fill_except, args=(sorted({b for g in e.blocks("long") for b in g}), MARK))  # noqa: E731
    out = _serve_with(e, {"long": long, "mixed": mixed}, {"long": 0, "mixed": 4}, keep,
                      lambda: e.rows("mixed", 0, len(mixed), MARK))
    return {"prompt_tokens": len(mixed), "rows_after_step": out["watched"], **_texts(tok, out)}


def _serve_with(e: Engine, reqs: dict[str, list[int]], at: dict[str, int], before: Any, after: Any) -> dict[str, Any]:
    """`Engine.serve` with ``before`` run right before the request added last is added and ``after`` right after the
    step that emits its first token."""
    last = max(at, key=lambda r: at[r])
    original = e.eng.add_request

    def add_request(rid: str, *args: Any, **kwargs: Any) -> Any:
        if rid == last:
            before()
        return original(rid, *args, **kwargs)

    e.eng.add_request = add_request
    try:
        return e.serve(reqs, at=at, watch=(last, after))
    finally:
        del e.eng.add_request


def _texts(tok: Any, got: dict[str, Any]) -> dict[str, Any]:
    req = got["requests"]
    return {"tokens": {r: x.get("tokens") for r, x in req.items()},
            "text": {r: tok.decode(x.get("tokens") or []) for r, x in req.items()},
            "emitted": {r: x["emitted"] for r, x in req.items()}}


def one(name: str, a: argparse.Namespace) -> dict[str, Any]:
    v = VARIANTS[name]
    arm = arm_of(v)
    model = S.MODELS["glm53"]
    argv = S.server_argv(arm, model, a.checkpoint, 0, max_model_len=model.published_context)[1:]
    site = a.out / ".site" / name
    under = R.served_under(arm, site, a.private / name)
    R.use_env(under, site)
    os.environ.update(v.env)
    t0 = time.monotonic()
    eng = R.engine(argv, a.checkpoint, {"config": {"num_gpu_blocks": BLOCKS}}, False, a.tp)
    up_s = time.monotonic() - t0
    e = Engine(eng)
    tok = eng.get_tokenizer()
    vc = eng.vllm_config
    short, mixed, long = prompt(tok, SHORT, 0), prompt(tok, MIXED, 1), prompt(tok, LONG, 2)
    out: dict[str, Any] = {
        "variant": name, "what": v.what, "arm": v.arm, "server_argv": argv, "env": v.env, "up_s": round(up_s, 1),
        "v2_model_runner": bool(vc.use_v2_model_runner), "cudagraph_mode": str(vc.compilation_config.cudagraph_mode),
        "speculative": str(getattr(vc.speculative_config, "method", None)),
        "ranks": eng.collective_rpc(fix_state), "plugins": arm.general}
    out["prefill"] = case_prefill(e, tok, short)
    out["warm"] = case_warm(e, tok, short, long)
    out["warm"]["tokens_equal_fresh"] = out["warm"]["tokens"]["short"] == out["prefill"]["tokens"]["short"]
    out["marked"] = case_marked(e, tok, short)
    out["wide"] = case_wide(e, tok, short, prompt(tok, 1100 - len(short), 3))
    out["mixed"] = case_mixed(e, tok, mixed, long)
    return out


def summary(r: dict[str, Any]) -> dict[str, Any]:
    def u(x: dict[str, Any] | None) -> dict[str, str] | None:
        return x and {**x["unwritten"], "ranks_equal": x["ranks_equal"]}

    return {"v2_model_runner": r["v2_model_runner"], "cudagraph_mode": r["cudagraph_mode"],
            "fix": sorted({x["fix"] for x in r["ranks"]}),
            "wrappers": [r["ranks"][0].get("model"), r["ranks"][0].get("drafter")],
            "short_alone_fresh": u(r["prefill"]["rows_after_prefill"]),
            "short_alone_marked": u(r["marked"]["rows_after_prefill"]),
            "short_in_step_over_1024": u(r["wide"]["rows_after_prefill"]),
            "short_in_mixed_step": u(r["mixed"]["rows_after_step"]),
            "short_fresh_equals_warm": r["warm"]["tokens_equal_fresh"],
            "short_text_fresh": r["prefill"]["text"]["short"], "short_text_warm": r["warm"]["text"]["short"]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--one", choices=sorted(VARIANTS))
    ap.add_argument("--timeout-min", type=float, default=30)
    ap.add_argument("--private", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.one:
        r = one(a.one, a)
        (a.out / f"{a.one}.json").write_text(json.dumps(r, indent=1))
        return 0
    names = [n for n in a.variants.split(",") if n]
    if bad := sorted(set(names) - set(VARIANTS)):
        raise SystemExit(f"--variants: {', '.join(bad)}: not one of {', '.join(VARIANTS)}")
    report: dict[str, Any] = {"schema": "verity-bench/serve-tax/kv-writes/v0", "variants": {}}
    for n in names:
        cmd = [sys.executable, __file__, "--one", n, "--checkpoint", str(a.checkpoint), "--tp", str(a.tp),
               "--private", str(a.private), "--out", str(a.out)]
        with open(a.out / f"{n}.log", "w") as log:
            try:
                rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=a.timeout_min * 60).returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
        f = a.out / f"{n}.json"
        report["variants"][n] = ({"rc": rc, **summary(json.loads(f.read_text()))} if f.is_file()
                                 else {"rc": rc, "error": (a.out / f"{n}.log").read_text(errors="replace")[-600:]})
        print(json.dumps({n: report["variants"][n]}), flush=True)
        (a.out / "kv_writes.json").write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
