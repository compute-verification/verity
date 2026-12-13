"""Replay one served window of a ``record`` arm (`serve_tax`) under its recorded schedule, and say how close it came.

    replay.py --arm-dir OUT/record --load NAME [--rep 1] [--from-start] [--checkpoint DIR] [--eager] [--against EARLIER_OUT] [--tp N]
              [--capture ID,... [--capture-template T]] --private DIR --out DIR [--result RUN_DIR [--minify RUN]]

The window is the load's requests: its step trace's steps from the first one's arrival to the last one's finish, all of them
the load's own (each load starts from an empty prefix cache and ends drained). A request's prompt ids are the plan's and
its served ids the ones the corpus client kept (client.jsonl); a pass sent by vLLM's client, which keeps neither, is read
from the ids the arm's own server kept (`served_ids`: ``prod-record``'s). The replay builds the served engine again
in this process (``VLLM_ENABLE_V1_MULTIPROCESSING=0``) from the served server's command line, as vLLM's OpenAI server
parses it, with the trace header's block count and batch limits (`engine_args`), compiled unless ``--eager``, and adds each request, under its served
engine id with its served prompt and sampling, right before the scheduled step it arrived before in the trace (a wrapper of
the scheduler's ``schedule``), and where it arrived after schedules that held every request back, after as many
(``after_empty``); the scheduler decides the rest as it did while serving, and a step it has in flight when the last
request finishes is taken as serving took it. Of a request's served sampling the engine is given the temperature, top-p,
top-k, seed, length and ignore-EOS (`params`); a window with a request served at another value than vLLM's own in any other
field (min-p, a penalty, a stop, a logit bias: from the request or from the checkpoint's generation config) is refused
(`unapplied`), since its replay would sample without it. Where the arm served with other vLLM general
plugins (the canonical DSA top-k: ``canonical-topk``, ``two-stage``, ``prod-record``), the replay's processes load them
too, under the arm's environment (`served_under`), and ``--private`` is where they keep what the arm keeps on the node
(the top-k's counters). Where the arm's server kept the FlashInfer autotune results it ran (`serve_tax.keep_autotune`),
every process of the replay runs them, whatever its config hash, instead of timing its own (`served_under`), unless
``--fresh-tactics``: a tactic is a kernel's own order of sums, so tactics timed afresh change the replay's numbers. An
arm that cuts at window edges (``prod-carried``) is not replayed: its cut's period counts every schedule of its engine,
those that scheduled nothing too, so a second engine cuts at other steps; `rerun` reruns a window of it from the edge
that opens it, and closes it where the served trace says. A
replay whose file is not the one the serve recorded, or whose engine holds other tactics once up, is refused
(`refuse_tactics`). Its own step trace (`StepTrace`) is
then compared with the served one, step by step: the rows (request, first position, tokens) that differ and the first step
that does, each of the first steps that differ field by field (`first_steps`), each request's sampled tokens against
the ones the client received, and the first step that emitted a differing token (`first_token_step`). replay.json has which tactics the engine ran (`tactics_ran`), the counts, the
differing requests (each one's lengths and first differing position), the replay's wall time beside the served window's
(first arrival to last step), the cards its engine held (``gpus``, the tensor-parallel width ``--tp``) and the value
settings in force in its engine's environment (``settings``, as the served
arm's meta.json has its server's: `serve_tax.value_settings`) and its ``--private`` (``private``); there
replay_tokens.jsonl.gz has every request's replayed tokens, which ``--against`` compares a later replay's with, to tell a replay that differs from serving from one that differs from itself, and replay_steps.jsonl its step records. ``--capture`` takes the
named requests' logits rows and ids at every rank's sampler (`verity_vllm.engine.sampler_capture`) into ``--private``/capture, a
token-select span each, and replay.json says whether each one's ids are the ones served.
``--result RUN_DIR`` writes the run's result.json (`KIND`), passed only where the replay is bit-exact, its fingerprint
naming under ``minify`` the minify run whose copy served the arm (the arm's meta.json's ``run_id``, else ``--minify``;
refused where neither names it, or the two differ).
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools" / "config"))
sys.path.append(str(ROOT))
from verity_config.settings import SHARED  # noqa: E402 (from the tree's tools/config, put on sys.path above)
import serve_tax as S  # noqa: E402 (beside this file)


def served_ids(arm_dir: Path, tag: str | None) -> dict[str, dict]:
    """The lines an arm's server kept (`servetax_plugin.ServedIds`: a request's engine id, prompt ids and served ids) for
    the requests whose ids hold ``tag`` (every request: None), by engine id, under its private directory
    (`serve_tax.private_of`); its files plain or gzipped, as its step traces are."""
    kept, private = {}, S.private_of(arm_dir)
    for path in sorted((private / "server").glob("ids.*.jsonl*")) if private else ():
        with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8") as f:
            for line in f:
                if tag is None or f"-{tag}-" in line.partition(",")[0]:   # a line opens with its request's id
                    r = json.loads(line)
                    kept[r["id"]] = r
    return kept


#: the sampling fields a served request's arrival holds (`verity_vllm.engine.step_trace.SAMPLING`) that the replay does
#: not give its engine (`params`), each with the values at which vLLM's sampler does nothing for it (vLLM's own
#: defaults): a request served at another is refused (`unapplied`). The server puts a field there from the request or,
#: where the request leaves it out, from the checkpoint's generation config, so a window can hold one no client sent.
UNAPPLIED = {"min_p": (0, 0.0), "presence_penalty": (0, 0.0), "frequency_penalty": (0, 0.0), "repetition_penalty": (1, 1.0),
             "min_tokens": (0,), "logit_bias": ({},), "n": (1,), "stop": ([], ""), "stop_token_ids": ([],)}


def unapplied(sampling: dict) -> dict:
    """The fields of a served request's ``sampling`` that a replay would sample it without (`UNAPPLIED`), each with its
    served value. ``stop_token_ids`` counts only for a request that decodes past its end of text (``ignore_eos``): for
    one that stops there vLLM itself adds the checkpoint's other end-of-text ids to the field, in the replay's engine
    as in the served one."""
    return {k: sampling[k] for k, neutral in UNAPPLIED.items()
            if sampling.get(k) is not None and sampling[k] not in neutral
            and (k != "stop_token_ids" or sampling.get("ignore_eos"))}


def window(arm_dir: Path, load: str, rep: int) -> dict[str, Any]:
    """The load's served window: its requests (engine id, prompt ids, served ids), arrivals by step and steps, with
    step indices from the window's first. The ids are the plan's and the corpus client's (its records kept whole on the
    node, `serve_tax.client_kept`), or, for a
    pass whose client kept none, the ones the arm's server kept (`served_ids`). A request served with a sampling field
    the replay does not apply is refused (`unapplied`)."""
    rep_dir = arm_dir / load / f"rep-{rep}"
    tag = json.loads((rep_dir / "meta.json").read_text())["tag"]
    kept = None if (rep_dir / "client.jsonl").is_file() else served_ids(arm_dir, tag)
    if kept is None:
        named = json.loads((arm_dir / "meta.json").read_text()).get("plan")
        plan_file = Path(named) if named else S.private_of(arm_dir) / "plan.jsonl"
        if not plan_file.is_file():
            raise SystemExit(f"no plan at {plan_file}, on the node that served {arm_dir}")
        plan = {r["i"]: r for r in (json.loads(x) for x in plan_file.read_text().splitlines() if x.strip())}
        client = {r["id"]: r for r in (json.loads(x) for x in S.client_kept(arm_dir, rep_dir).read_text().splitlines()
                                       if x.strip())}
    elif not kept:
        raise SystemExit(f"{rep_dir} has no client.jsonl and {arm_dir}'s server kept no ids of load {load} rep {rep} "
                         f"({tag}): a pass sent by vLLM's client is replayed from an arm whose server keeps each request's "
                         "ids (prod-record)")
    (trace,) = S.step_traces(arm_dir)
    recs = S.trace_records(trace)
    mine = lambda rid: f"-{tag}-" in rid   # noqa: E731
    arrive = [r for r in recs if r["kind"] == "arrive" and mine(r["request"])]
    if not arrive:
        raise SystemExit(f"{trace}: no arrival of load {load} rep {rep} ({tag})")
    first = arrive[0]["before_step"]
    steps = [r for r in recs if r["kind"] == "step" and r["step"] >= first and any(mine(row[0]) for row in r["rows"])]
    foreign = [r["step"] for r in steps if not all(mine(row[0]) for row in r["rows"])]
    if foreign:
        raise SystemExit(f"steps {foreign[:5]} hold rows of another load: the window is not its own")
    last = steps[-1]["step"]
    if [s["step"] for s in steps] != list(range(first, last + 1)):
        raise SystemExit(f"the window's steps {first}..{last} are not contiguous")
    reqs = []
    for a in arrive:
        rid = a["request"]
        if kept is None:
            c = client[rid.split("-", 1)[1].rsplit("-", 2)[0]]      # cmpl-{X-Request-Id}-0-{8 hex}
            prompt, served = plan[c["i"]]["prompt_ids"], c["output_ids"]
        elif rid in kept:
            prompt, served = kept[rid]["prompt_ids"], kept[rid]["output_ids"]
        else:
            raise SystemExit(f"{rid} arrived in the window and the server kept no ids for it: it did not finish there")
        if off := unapplied(a["sampling"]):
            raise SystemExit(f"{rid} was served with {off}, which the replay does not give its engine (replay.params): it "
                             f"would be sampled without and its tokens would differ. A window whose requests leave these "
                             f"at vLLM's own values replays; to replay this one, have params pass the field")
        reqs.append({"engine_id": rid, "before_step": a["before_step"] - first, "after_empty": a.get("after_empty", 0),
                     "prompt_ids": prompt, "max_tokens": a["sampling"].get("max_tokens"), "sampling": a["sampling"],
                     "served": served})
    for s in steps:
        s["step"] -= first
    return {"header": recs[0], "requests": reqs, "steps": steps, "tag": tag,
            "served_s": steps[-1]["t"] - arrive[0]["t"], "served_t0": arrive[0]["t"]}


def passes(arm_dir: Path) -> list[str]:
    """The tags of the passes the arm's server ran (its warm-up and each load's reps), in the order they were sent."""
    metas = [json.loads(p.read_text()) for p in sorted(arm_dir.glob("**/meta.json")) if p.parent != arm_dir]
    return [m["tag"] for m in sorted((m for m in metas if "tag" in m and "t0_unix" in m), key=lambda m: m["t0_unix"])]


def from_start(arm_dir: Path, load: str, rep: int) -> dict[str, Any]:
    """The load's window with everything its engine served before it: every step from the engine's first through the
    window's last, every request that arrived by then (each pass's ids as the arm's server kept them, `served_ids`), and
    the prefix cache emptied before each pass's first arrival but the first (``reset_before``), as the server's was
    between passes. A replay of it starts from the state the served engine held at the window, not a fresh engine's.
    ``target`` is the window's own tag. Refused for an arm whose server kept no ids, or a request it kept none for."""
    target = window(arm_dir, load, rep)
    kept = served_ids(arm_dir, None)
    if not kept:
        raise SystemExit(f"{arm_dir}'s server kept no request's ids: a replay from engine start reads every pass's from "
                         "the ids the arm's server kept (prod-record)")
    order = passes(arm_dir)
    if target["tag"] not in order:
        raise SystemExit(f"{arm_dir} names no pass {target['tag']} among its passes {order}")
    order = order[:order.index(target["tag"]) + 1]
    pass_of = lambda rid: next((t for t in order if f"-{t}-" in rid), None)   # noqa: E731
    (trace,) = S.step_traces(arm_dir)
    recs = S.trace_records(trace)
    first = next(r["before_step"] for r in recs if r["kind"] == "arrive" and f"-{target['tag']}-" in r["request"])
    last = first + target["steps"][-1]["step"]
    reqs, prev = [], None
    for a in (r for r in recs if r["kind"] == "arrive" and r["before_step"] <= last):
        rid, tag = a["request"], pass_of(a["request"])
        if tag is None:
            raise SystemExit(f"{rid} arrived before the window's last step and belongs to none of the passes {order}")
        if rid not in kept:
            raise SystemExit(f"{rid} arrived before the window's last step and the server kept no ids for it")
        if off := unapplied(a["sampling"]):
            raise SystemExit(f"{rid} was served with {off}, which the replay does not give its engine (replay.params)")
        reqs.append({"engine_id": rid, "before_step": a["before_step"], "after_empty": a.get("after_empty", 0),
                     "prompt_ids": kept[rid]["prompt_ids"], "max_tokens": a["sampling"].get("max_tokens"),
                     "sampling": a["sampling"], "served": kept[rid]["output_ids"], "pass": tag,
                     "reset_before": prev is not None and tag != prev})
        prev = tag
    steps = [r for r in recs if r["kind"] == "step" and r["step"] <= last]
    return {"header": recs[0], "requests": reqs, "steps": steps, "tag": target["tag"], "target": target["tag"],
            "served_s": target["served_s"], "served_t0": target["served_t0"]}


#: the engine argument for each entry of the header's config that is passed only where the header holds it: a header holds
#: the KV cache's format and the speculative decoding only where the served engine left vLLM's defaults
HEADER_ARGS = {"long_prefill_token_threshold": "long_prefill_token_threshold", "kv_cache_dtype": "kv_cache_dtype",
               "speculative": "speculative_config"}


def served_under(arm: str | S.Arm | None, site: Path, private: Path | None, tactics: Path | None = None) -> dict[str, str]:
    """The environment a replay of ``arm``'s window (an arm's name, or the arm) runs in, so that its engine computes with what the served one did
    beside stock vLLM: the arm's other vLLM general plugins (`serve_tax.Arm.general`: the canonical DSA top-k) declared
    in ``site`` and on the path of every process, and the arm's environment, as its server had them
    (`serve_tax.server_env`), each plugin loaded once first (`serve_tax.check_plugins`). Of `servetax_plugin`'s
    changes, which record, only ``autotune``, where ``tactics`` names the served engine's FlashInfer autotune results
    (`serve_tax.keep_autotune`): put in ``site``/autotune, they are the file every process of the replay reads, whatever
    its config hash, so that its engine runs the served kernels instead of timing its own. What the arm keeps on the
    node goes under ``private``, and is not kept without one. Empty for an arm with no such plugin and no tactics, for
    one `serve_tax` doesn't define and has none, and where the job's own environment already sets what the arm's does
    and there are none (a job that runs the replay under the arm's environment itself, which is left as it is once the
    plugins are seen to load in it)."""
    served = arm if isinstance(arm, S.Arm) else S.ARMS.get(arm or "")
    if (served is None or not served.general) and tactics is None:
        return {}
    served = served or S.Arm(None, "")
    fixed = {k: v for k, v in served.env.items() if S.PRIVATE not in v}
    ours = S.replace(served, plugin=("autotune",) if tactics else (), tick=False, rows={},
                     env=fixed if private is None else served.env)
    job = dict(os.environ)
    if tactics is None and fixed and all(job.get(k) == v for k, v in fixed.items()):
        S.check_plugins(job, ours)
        return {}
    under = S.server_env(ours, site, S.plugin_site(site, ours), None, 0.0, private=private)
    if tactics:
        Path(under[S.AUTOTUNE_ENV]).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(tactics, Path(under[S.AUTOTUNE_ENV]) / TACTICS)
    S.check_plugins(under, ours)
    return under


def use_env(under: dict[str, str], site: Path) -> None:
    """This process's environment for an engine built again, set before vLLM is imported so that every process it
    starts inherits it: ``under`` (`served_under`) in place of the job's where it holds any, with its path on
    `sys.path` too; this file's directory and the tree's on the path, where its workers find what a collective call
    runs; vLLM's engine in this process, under the served request ids; and the autotune directory in ``site`` where
    none is set."""
    env = dict(under or os.environ)
    if under:
        sys.path[:0] = [p for p in under["PYTHONPATH"].split(os.pathsep) if p and p not in sys.path]
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys([str(HERE), str(ROOT), *env.get("PYTHONPATH", "").split(os.pathsep)]))
    env.update(VLLM_ENABLE_V1_MULTIPROCESSING="0", VLLM_DISABLE_REQUEST_ID_RANDOMIZATION="1")
    env.setdefault(S.AUTOTUNE_ENV, str(site / "autotune"))
    os.environ.clear()
    os.environ.update(env)


#: the file of vLLM's autotune directory override every process of a replay on the served tactics reads
TACTICS = "autotune_configs.json"


def tactics_of(path: Path) -> dict[str, Any]:
    """An autotune file's tactics: each op and shape's choice, without the file's own metadata (``_``-keys)."""
    return {k: v for k, v in json.loads(path.read_text()).items() if not k.startswith("_")}


def engine_args(server_argv: list[str], checkpoint: Path, header: dict, eager: bool, tp: int = 1) -> Any:
    """The served engine's arguments: its server's argv as vLLM's OpenAI server parses it (`tp_restore.engine_args`, the
    header's block count and batch caps pinned), with the checkpoint where the replay finds it, eager where ``eager``.
    Where the served line left the context limit to vLLM (the header's ``max_model_len_auto``), it is -1 on the header's
    block count, so that vLLM fits the served limit to the pool as it did while serving (`replay` refuses an engine it
    fitted another to). A block size the served line left to vLLM stays vLLM's: pinned, its warm-up registers other
    kernels than the served engine's. Refused where ``tp`` is not the served line's width."""
    import tp_restore as TR

    cfg = header["config"]
    args = TR.engine_args(server_argv, cfg)
    if "--block-size" not in server_argv and not any(x.startswith("--block-size=") for x in server_argv):
        args.block_size = None
    args.model = str(checkpoint)
    args.enforce_eager = args.enforce_eager or eager
    if cfg.get("max_model_len_auto"):
        args.max_model_len = -1
    if args.tensor_parallel_size != tp:
        raise SystemExit(f"--tp {tp}, but the served line ran at tensor-parallel width {args.tensor_parallel_size}")
    return args


def engine(server_argv: list[str], checkpoint: Path, header: dict, eager: bool, tp: int = 1) -> Any:
    """The served engine again (`engine_args`), configured under the OpenAI server's usage context as the served one was."""
    from vllm.usage.usage_lib import UsageContext
    from vllm.v1.engine.llm_engine import LLMEngine
    from vllm.v1.executor import Executor

    args = engine_args(server_argv, checkpoint, header, eager, tp)
    usage = UsageContext.OPENAI_API_SERVER
    vc = args.create_engine_config(usage)
    return LLMEngine(vllm_config=vc, executor_class=Executor.get_class(vc), log_stats=not args.disable_log_stats,
                     usage_context=usage, multiprocess_mode=False)


def params(r: dict, logprobs: bool = False) -> Any:
    from vllm import SamplingParams

    s = r["sampling"]
    return SamplingParams(n=1, temperature=s.get("temperature", 0.0), top_p=s.get("top_p", 1.0), top_k=s.get("top_k", 0),
                          seed=s.get("seed"), max_tokens=r["max_tokens"], ignore_eos=bool(s.get("ignore_eos")), detokenize=False,
                          logprobs=0 if logprobs else None)


#: how many times over a soiled engine's unrelated load fills its KV pool (`soil`)
SOIL_OVER = 1.25
SOIL_PROMPT = 8192


def soil(eng: Any) -> dict:
    """An unrelated load served to its end on ``eng``: prompts of random token ids, greedy and one token each, `SOIL_OVER`
    times the KV pool's tokens in all, then the prefix cache emptied. vLLM's pool hands out its free blocks from the head
    of its queue and takes freed ones back at the tail, so a load over the pool's size writes every block: the window is
    then served from blocks that hold other requests' KV."""
    import random

    from vllm import SamplingParams

    from verity_vllm.engine import handle
    from verity_vllm.engine.step_trace import StepTrace

    sched = handle.scheduler(eng)
    pool = len(sched.kv_cache_manager.block_pool.blocks) * int(sched.cache_config.block_size)
    n, rng, t = -(-int(pool * SOIL_OVER) // SOIL_PROMPT), random.Random(1), time.monotonic()
    probe = StepTrace().install(eng)
    for i in range(n):
        eng.add_request(f"soil-{i}", {"prompt_token_ids": [rng.randrange(1000, 100000) for _ in range(SOIL_PROMPT)]},
                        SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True, detokenize=False))
    while eng.has_unfinished_requests():
        eng.step()
    for _ in range(probe.scheduled - probe.executed):
        eng.step()
    probe.uninstall()
    if not sched.reset_prefix_cache():
        raise SystemExit("the prefix cache could not be emptied after the unrelated load: a block was still held")
    return {"requests": n, "tokens": n * SOIL_PROMPT, "pool_tokens": pool, "steps": probe.executed,
            "seconds": round(time.monotonic() - t, 1)}


def replay(w: dict, server_argv: list[str], checkpoint: Path, eager: bool, logprobs: bool = False, tp: int = 1,
           capture: tuple[list[str], Path] | None = None, up: Callable[[], None] | None = None,
           soiled: bool = False) -> dict:
    """``w`` replayed on the served engine again (`engine`), where ``soiled`` after an unrelated load (`soil`); ``up``
    is called once the engine is up, before any request is added (`refuse_tactics`)."""
    sys.path.insert(0, str(ROOT / "adapters/vllm"))
    from verity_vllm.engine import sampler_capture as SC
    from verity_vllm.engine.hooks import Hooks
    from verity_vllm.engine.step_trace import StepTrace

    t0 = time.monotonic()
    eng = engine(server_argv, checkpoint, w["header"], eager, tp)
    if up:
        up()
    if capture:
        eng.collective_rpc(SC.install, args=(capture[0],))
    ready = time.monotonic() - t0
    soiling = soil(eng) if soiled else None
    trace = StepTrace().install(eng)
    limit, served = trace.records[0]["config"].get("max_model_len"), w["header"]["config"].get("max_model_len")
    if limit != served:
        raise SystemExit(f"the replay's engine has a context limit of {limit}, the served engine's was {served}: not the "
                         f"engine that served this window")
    pending = sorted(w["requests"], key=lambda r: r["before_step"])
    tokens: dict[str, list[int]] = {}
    lps: dict[str, list[float]] = {}

    def add_due(scheduling: bool = False) -> None:
        # a request goes back before the step it arrived before; right before a schedule, only after as many schedules
        # that scheduled nothing as its arrival says, so that it runs with the requests the step in flight releases and
        # not alone a schedule early (an idle engine makes no further schedule, so there the count is not asked)
        while (pending and pending[0]["before_step"] == trace.scheduled
               and (not scheduling or pending[0]["after_empty"] == trace.empty)):
            r = pending.pop(0)
            if r.get("reset_before") and not trace.sched.reset_prefix_cache():
                raise SystemExit(f"the prefix cache could not be emptied before {r['engine_id']}, its pass's first "
                                 "request, as the server's was: a block was still held")
            eng.add_request(r["engine_id"], {"prompt_token_ids": r["prompt_ids"]}, params(r, logprobs))
        if pending and pending[0]["before_step"] < trace.scheduled:
            raise SystemExit(f"the replay passed step {pending[0]['before_step']} before {pending[0]['engine_id']} arrived")

    def schedule(orig):
        def wrapped(*a, **kw):
            add_due(scheduling=True)
            return orig(*a, **kw)
        return wrapped

    hooks = Hooks(tag="serve-tax-replay")
    hooks.wrap(trace.sched, "schedule", schedule)
    start = time.monotonic()
    while pending or eng.has_unfinished_requests():
        if not eng.has_unfinished_requests():
            add_due()
            if not eng.has_unfinished_requests():
                raise SystemExit(f"the replay is idle at step {trace.scheduled} with {pending[0]['engine_id']} due at "
                                 f"step {pending[0]['before_step']}")
        for o in eng.step():
            if o.finished:
                c = o.outputs[0]
                tokens[o.request_id] = [int(t) for t in c.token_ids]
                if logprobs:
                    lps[o.request_id] = [float(c.logprobs[i][t].logprob) for i, t in enumerate(c.token_ids)]
    # an engine that schedules a step while the one before it runs has a step in flight when the last request's finish
    # comes back: one more row of that request, whose output nobody reads. The served engine took that output, so its
    # trace holds the step, and the replay takes it too
    for _ in range(trace.scheduled - sum(r["kind"] == "step" for r in trace.records)):
        eng.step()
    wall = time.monotonic() - start
    takes = eng.collective_rpc(SC.take, args=(str(capture[1]),)) if capture else None
    hooks.uninstall()
    trace.uninstall()
    return {"ready_s": ready, "wall_s": wall, "steps": [r for r in trace.records if r["kind"] == "step"], "tokens": tokens,
            "logprobs": lps, "takes": takes, "soiled": soiling}


def emitted_at(steps: list[dict]) -> dict[str, list[int]]:
    """Each request's step of each output position, from the steps' emitted counts."""
    at: dict[str, list[int]] = {}
    for s in steps:
        for rid, n in (s.get("emitted") or {}).items():
            at.setdefault(rid, []).extend([s["step"]] * int(n))
    return at


def logprob_diff(want: dict[str, list[float]], got: dict[str, list[float]], steps: list[dict]) -> dict:
    """Where two replays' sampled-token logprobs first differ, bit for bit: per request its first position and that
    position's step, and the earliest step over all requests. A logprob is the sampled token's logit less the row's
    log-sum-exp, so a difference in any logit of the row almost surely shows."""
    at = emitted_at(steps)
    out = []
    for rid, a in want.items():
        b = got.get(rid, [])
        i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
        if i is None and len(a) == len(b):
            continue
        i = min(len(a), len(b)) if i is None else i
        pos = at.get(rid, [])
        out.append({"request": rid, "first_position": i, "step": pos[i] if i < len(pos) else None,
                    "positions": sum(x != y for x, y in zip(a, b)) + abs(len(a) - len(b)),
                    "want": a[i] if i < len(a) else None, "got": b[i] if i < len(b) else None})
    out.sort(key=lambda d: (d["step"] is None, d["step"]))
    return {"requests_logprobs_differing": len(out), "first_step": out[0]["step"] if out else None,
            "requests_differing": out[:DIFFERING_MAX]}


def _kept(private: Path, name: str) -> Path:
    """Where the replay keeps its file ``name``, which holds request values: in its ``--private``, on the node."""
    return private / name


def read_logprobs(private: Path) -> dict[str, list[float]]:
    with gzip.open(_kept(private, "replay_logprobs.jsonl.gz"), "rt") as f:
        return {r["request"]: r["logprobs"] for r in map(json.loads, f) if r}


def write_logprobs(private: Path, lps: dict[str, list[float]]) -> None:
    with gzip.open(_kept(private, "replay_logprobs.jsonl.gz"), "wt") as f:
        for rid in sorted(lps):
            f.write(json.dumps({"request": rid, "logprobs": lps[rid]}, separators=(",", ":")) + "\n")


#: the differing requests replay.json lists, each with its lengths and first differing position
DIFFERING_MAX = 100


def token_diff(want: dict[str, list[int]], got: dict[str, list[int]]) -> list[dict]:
    """Each request of ``want`` whose tokens in ``got`` differ: both lengths, the first position that differs and how many do."""
    out = []
    for rid, a in want.items():
        b = got.get(rid, [])
        if a != b:
            first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            out.append({"request": rid, "tokens": len(a), "tokens_replayed": len(b), "first_position": first,
                        "positions": sum(x != y for x, y in zip(a, b)) + abs(len(a) - len(b))})
    return out


def tactics_ran(tactics: Path | None, under: dict[str, str]) -> dict:
    """Which FlashInfer autotune results the replay's engine ran: the served engine's (``served``, its file's SHA-512;
    ``ran``, the SHA-512 of the file the engine held once up), and whether that file held the same tactics
    (``as_served``: an engine that timed an op the served one had not adds it), or its own, timed as it started
    (``fresh``)."""
    if tactics is None:
        return {"fresh": True}
    ran = Path(under[S.AUTOTUNE_ENV]) / TACTICS
    return {"fresh": False, "served": S.file_digest(tactics, "sha512"),
            "ran": S.file_digest(ran, "sha512") if ran.is_file() else None,
            "as_served": ran.is_file() and tactics_of(ran) == tactics_of(tactics)}


def refuse_tactics(tactics: Path | None, under: dict[str, str], kept: dict | None) -> None:
    """Refuse a replay on the served tactics whose file is not the one the serve recorded (``kept``: its meta.json's
    ``autotune``, `serve_tax.keep_autotune`), or whose engine, once up, held other tactics than it (`tactics_ran`)."""
    if tactics is None:
        return
    algorithm = next((k for k in ("sha512", "sha256") if (kept or {}).get(k)), None)
    if algorithm and S.file_digest(tactics, algorithm) != kept[algorithm]:
        raise SystemExit(f"{tactics} is not the autotune file the serve recorded ({algorithm} {kept[algorithm][:16]}...): "
                         "replay on the served file, or with --fresh-tactics")
    if not (ran := tactics_ran(tactics, under))["as_served"]:
        raise SystemExit(f"the replay's engine ran other FlashInfer tactics than the served engine's ({ran}): it timed an "
                         "op the served one had not, or read another file; replay with --fresh-tactics to time its own")


#: the steps from the window's first whose served and replayed records replay.json sets side by side where they differ
FIRST_STEPS = 6
#: a step record's fields that hold no wall time (`StepTrace`)
STEP_FIELDS = ("rows", "new", "resumed", "cache_hit", "preempted", "emitted", "finished")


def first_steps(served: list[dict], mine: list[dict], n: int = FIRST_STEPS) -> list[dict]:
    """Each of the first ``n`` steps whose records differ: each differing field (`STEP_FIELDS`), served and replayed."""
    a, b = ({s["step"]: s for s in steps if s["step"] < n} for steps in (served, mine))
    out = []
    for step in sorted(set(a) | set(b)):
        x, y = a.get(step, {}), b.get(step, {})
        fields = {f: {"served": x.get(f), "replayed": y.get(f)} for f in STEP_FIELDS if x.get(f) != y.get(f)}
        if fields:
            out.append({"step": step, **fields})
    return out


def first_token_step(tok_differ: list[dict], served: list[dict], mine: list[dict]) -> dict | None:
    """The earliest step that emitted a token that differs: over the requests whose tokens differ, the served step of each
    one's first differing position (`emitted_at`), with the request, the position and the replay's step of it. A step
    can schedule the same rows on both sides and still emit another token; this is the first step where one does."""
    at, at_mine = emitted_at(served), emitted_at(mine)
    out = []
    for d in tok_differ:
        i, a, b = d["first_position"], at.get(d["request"], []), at_mine.get(d["request"], [])
        if i < len(a):
            out.append({"step": a[i], "replayed_step": b[i] if i < len(b) else None, "request": d["request"], "position": i})
    return min(out, key=lambda x: (x["step"], x["position"]), default=None)


def compare(w: dict, got: dict) -> dict:
    served = {s["step"]: s["rows"] for s in w["steps"]}
    mine = {s["step"]: s["rows"] for s in got["steps"]}
    steps = sorted(set(served) | set(mine))
    differ = [s for s in steps if served.get(s) != mine.get(s)]
    rows = sum(len(set(map(tuple, served.get(s, ()))) ^ set(map(tuple, mine.get(s, ())))) for s in differ)
    reqs = {r["engine_id"]: r["served"] for r in w["requests"]}
    tok_differ = token_diff(reqs, got["tokens"])
    return {"steps_served": len(served), "steps_replayed": len(mine), "steps_differing": len(differ),
            "rows_served": sum(map(len, served.values())), "rows_differing": rows, "first_differing_step": differ[0] if differ else None,
            "first_token_step": first_token_step(tok_differ, w["steps"], got["steps"]),
            "requests": len(reqs), "requests_tokens_differing": len(tok_differ),
            "token_positions_differing": sum(d["positions"] for d in tok_differ),
            "tokens_served": sum(map(len, reqs.values())), "bit_exact": not differ and not tok_differ,
            "requests_differing": tok_differ[:DIFFERING_MAX], "first_steps": first_steps(w["steps"], got["steps"])}


def read_tokens(private: Path) -> dict[str, list[int]]:
    with gzip.open(_kept(private, "replay_tokens.jsonl.gz"), "rt") as f:
        return {r["request"]: r["tokens"] for r in map(json.loads, f) if r}


def write_tokens(private: Path, tokens: dict[str, list[int]]) -> None:
    with gzip.open(_kept(private, "replay_tokens.jsonl.gz"), "wt") as f:
        for rid in sorted(tokens):
            f.write(json.dumps({"request": rid, "tokens": tokens[rid]}, separators=(",", ":")) + "\n")


def capture_template(meta: dict, given: str | None = None) -> str:
    """The token select a capture's rows are units of: ``given``, else the check the served arm's boundary commitment was
    made under (its meta.json's ``boundary_rows``), else its model's (`serve_tax.Model.check`). The second stage reads a
    capture only as the class's own check's (`two_stage.spans_of`), so a replay takes the serve's unless told otherwise."""
    model = S.MODELS.get(str(meta.get("model_id")))
    t = given or (meta.get("boundary_rows") or {}).get("check") or (model.check if model else None)
    if not t:
        raise SystemExit("the served arm made no boundary commitment and its model names no check template: "
                         "--capture-template T")
    return t


KIND = "serve-tax-replay/v1"


def result(a: argparse.Namespace, out: dict) -> None:
    sys.path.insert(0, str(ROOT / "benchmarks/harness"))
    from verity_bench import kit

    w = kit.writer(a.result, KIND)
    w.fingerprint(minify=a.minify, arm_dir=str(a.arm_dir), load=a.load, rep=a.rep, tp=a.tp, mode=out["mode"],
                  from_start=a.from_start)
    rel = (a.out / "replay.json").resolve().relative_to(a.result.resolve()).as_posix()
    w.measurement_file(rel)
    w.validation("passed" if out["bit_exact"] else "failed", "replay.py: the Python replay of the window on vLLM's engine "
                 "against the served step trace and tokens, not a proof the Lean verifier accepted",
                 f"{out['steps_differing']} of {out['steps_served']} steps, {out['rows_differing']} rows and "
                 f"{out['requests_tokens_differing']} of {out['requests']} requests' tokens differ", [rel])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--arm-dir", type=Path, required=True)
    ap.add_argument("--load", required=True)
    ap.add_argument("--rep", type=int, default=1)
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--eager", action="store_true")
    ap.add_argument("--against", type=Path, help="an earlier replay's --out, whose tokens this one's are compared with too")
    ap.add_argument("--logprobs", action="store_true",
                    help="record each sampled token's logprob too, and compare them with --against's, step by step")
    ap.add_argument("--tp", type=int, default=1, help="the tensor-parallel width the window was served at")
    ap.add_argument("--capture", help="engine ids: take their logits rows and ids at the sampler (`sampler_capture`) into "
                                      "--private/capture, each a span of --capture-template's units")
    ap.add_argument("--capture-template", help="the token select the captured rows are units of (default: the check the "
                                               "served arm committed under, `capture_template`)")
    ap.add_argument("--fresh-tactics", action="store_true",
                    help="the engine times FlashInfer's autotune tactics itself, as vLLM does where it holds no file "
                         "for its config hash, instead of running the served engine's (`served_under`)")
    ap.add_argument("--from-start", action="store_true",
                    help="replay every pass the served engine ran from its start through the window, emptying the "
                         "prefix cache between passes as the server did (`from_start`): the window on the engine state "
                         "it was served on, not a fresh engine's")
    ap.add_argument("--soiled", action="store_true",
                    help="before the window, serve an unrelated load that writes every block of the KV pool and empty "
                         "the prefix cache (`soil`): the window on blocks that hold other requests' KV")
    ap.add_argument("--private", type=Path, required=True,
                    help="a directory outside every run's, for what the replay and the served arm's other plugins keep "
                         "on the node: the replay's tokens and logprobs, the canonical top-k's counters")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--result", type=Path, help=f"a directory holding --out: write its result.json, of kind {KIND}, "
                    "passed only where the replay was bit-exact")
    ap.add_argument("--minify", help="the minify run whose copy served the arm, where the arm's meta.json names none "
                                     "(its run_id); the result's fingerprint names it under `minify`")
    a = ap.parse_args(argv)
    if a.result and not a.out.resolve().is_relative_to(a.result.resolve()):
        raise SystemExit(f"--out {a.out} is outside --result {a.result}: the result names replay.json by a path inside it")
    for public in (a.out, *([Path(SHARED.RESEARCH_RUN_DIR)] if SHARED.RESEARCH_RUN_DIR else [])):
        if a.private.resolve().is_relative_to(public.resolve()):
            raise SystemExit(f"the private directory {a.private} is inside {public}, which leaves the node: --private DIR, "
                             "outside every run's directory")
    if sys.flags.hash_randomization:
        raise SystemExit("run with PYTHONHASHSEED=0, as the served engine did: the scheduler iterates sets of request ids")
    meta = json.loads((a.arm_dir / "meta.json").read_text())
    if a.minify and meta.get("run_id") and a.minify != meta["run_id"]:
        raise SystemExit(f"--minify {a.minify}, but {a.arm_dir / 'meta.json'} says run {meta['run_id']} served it")
    a.minify = a.minify or meta.get("run_id")
    if a.result and not a.minify:
        raise SystemExit(f"{a.arm_dir / 'meta.json'} names no run_id: --minify RUN, the minify run whose copy served the "
                         "arm, so the result names the copy it replayed")
    tactics = a.arm_dir / "server" / S.AUTOTUNE_FILE
    tactics = tactics if tactics.is_file() and not a.fresh_tactics else None
    under = served_under(meta.get("arm"), a.out / ".site", a.private, tactics)
    served = S.ARMS.get(meta.get("arm") or "")
    served = served if served is not None and served.general else None
    if served is not None and "VERITY_CUT" in served.env:
        raise SystemExit(f"{meta['arm']} cuts at window edges, which fall by every schedule its engine made, those that "
                         "scheduled nothing too: a second engine cuts at other steps. Rerun a window of it from the "
                         "edge that opens it (rerun.py)")
    use_env(under, a.out / ".site")
    settings = S.value_settings()       # the environment the engine and every process it starts are given
    w = (from_start if a.from_start else window)(a.arm_dir, a.load, a.rep)
    refuse_tactics(tactics, under, meta.get("autotune"))
    capture = (a.capture.split(","), a.private / "capture" / "ranks") if a.capture else None
    template = capture_template(meta, a.capture_template) if capture else None
    got = replay(w, meta["server_argv"], a.checkpoint or Path(meta["checkpoint"]), a.eager, a.logprobs, a.tp, capture,
                 lambda: refuse_tactics(tactics, under, meta.get("autotune")), a.soiled)
    out = {"schema": "verity-bench/serve-tax/replay/v0", "arm_dir": str(a.arm_dir), "served_run_id": meta.get("run_id"),
           "run_id": SHARED.RESEARCH_RUN_ID, "load": a.load, "rep": a.rep, "mode": "eager" if a.eager else "compiled",
           "served_under": {"plugins": [entry for entry, _ in served.general], "by": "the replay" if under else "the job",
                            "env": {k: v for k, v in S.arm_env(served, os.environ).items() if S.PRIVATE not in v}} if served else None,
           "settings": settings,
           "served_mode": "eager" if "--enforce-eager" in meta["server_argv"] else "compiled", "requests": len(w["requests"]),
           "served_window_s": w["served_s"], "replay_wall_s": got["wall_s"], "replay_over_served": got["wall_s"] / w["served_s"],
           "engine_ready_s": got["ready_s"], "gpus": a.tp, "private": str(a.private.resolve()),
           "tactics": tactics_ran(tactics, under), "from_start": a.from_start, "soiled": got.get("soiled"), **compare(w, got)}
    if a.from_start:
        reqs = {r["engine_id"]: r["served"] for r in w["requests"] if r["pass"] == w["target"]}
        d = token_diff(reqs, got["tokens"])
        out["target"] = {"tag": w["target"], "requests": len(reqs), "requests_tokens_differing": len(d),
                         "first_token_step": first_token_step(d, w["steps"], got["steps"]),
                         "requests_differing": d[:DIFFERING_MAX]}
    if a.against:
        earlier = S.private_of(a.against)
        if earlier is None:
            raise SystemExit(f"{a.against / 'replay.json'} names no private directory, where its tokens are kept")
        d = token_diff(read_tokens(earlier), got["tokens"])
        out["against"] = {"replay": str(a.against), "requests_tokens_differing": len(d), "requests_differing": d[:DIFFERING_MAX]}
        if a.logprobs and _kept(earlier, "replay_logprobs.jsonl.gz").is_file():
            out["against"]["logprobs"] = logprob_diff(read_logprobs(earlier), got["logprobs"], got["steps"])
    if capture:
        from verity_vllm.engine import sampler_capture as SC
        spans = SC.spans(got["takes"], got["steps"])
        SC.write(a.private / "capture", template, spans)
        served = {r["engine_id"]: r["served"] for r in w["requests"]}
        out["capture"] = {rid: {"tokens": len(s["tokens"]), "as_served": s["tokens"] == served[rid], "program": s["program"]}
                          for rid, s in spans.items()}
        out["capture_missing"] = sorted(set(capture[0]) - set(spans))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "replay.json").write_text(json.dumps(out, indent=1))
    a.private.mkdir(mode=0o700, parents=True, exist_ok=True)
    write_tokens(a.private, got["tokens"])
    if a.logprobs:
        write_logprobs(a.private, got["logprobs"])
    with open(_kept(a.private, "replay_steps.jsonl"), "w") as f:
        for s in got["steps"]:
            f.write(json.dumps(s, separators=(",", ":")) + "\n")
    if a.result:
        result(a, out)
    print(json.dumps({**{k: out[k] for k in ("mode", "requests", "steps_served", "steps_differing", "rows_differing",
                                             "requests_tokens_differing", "bit_exact", "served_window_s", "replay_wall_s")},
                      **({"against_requests_differing": out["against"]["requests_tokens_differing"]} if a.against else {})}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
