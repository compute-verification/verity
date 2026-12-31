"""Which of vLLM's text models can be mirrored: serve each one tiny on the CPU, and list the operations it uses.

Usage: survey.py OUT.json [ARCHITECTURE ...], with vLLM built for the CPU. The default is every text generation model in
vLLM's registry. Each gets its own process, a random tiny configuration, and one short request. An operation counts as
supported when `fixed_order.InOrder` states its order. Then `model.export` traces the model, and the trace is run one
token at a time and compared with the scores vLLM served. Nothing here is specific to a model.
"""
import json, multiprocessing as mp, multiprocessing.connection, os, re, sys, tempfile, time, traceback
import record  # sets vLLM's environment
import torch
from torch.utils._python_dispatch import TorchDispatchMode
import fixed_order, model

# Small values for the names configurations use. Only the names a configuration already has are set.
SMALL = {
    **dict.fromkeys(["vocab_size"], 64), **dict.fromkeys(["hidden_size", "n_embd", "d_model", "word_embed_proj_dim"], 64),
    **dict.fromkeys(["num_hidden_layers", "n_layer", "num_layers", "n_layers"], 2),
    **dict.fromkeys(["num_attention_heads", "n_head", "n_heads"], 2), **dict.fromkeys(["num_key_value_heads", "num_kv_heads"], 2),
    **dict.fromkeys(["intermediate_size", "ffn_dim", "n_inner", "ffn_hidden_size", "moe_intermediate_size"], 64), "head_dim": 32,
    **dict.fromkeys(["shared_expert_intermediate_size"], 64),
    **dict.fromkeys(["max_position_embeddings", "n_positions", "seq_length"], 64), "rotary_dim": 16,
    **dict.fromkeys(["num_experts", "num_local_experts", "n_routed_experts", "moe_num_experts"], 4),
    **dict.fromkeys(["num_experts_per_tok", "moe_k", "moe_topk", "moe_top_k"], 2),
    "n_shared_experts": 1, "n_group": 1, "topk_group": 1, "first_k_dense_replace": 1,
    "q_lora_rank": 32, "kv_lora_rank": 16, "qk_nope_head_dim": 32, "qk_rope_head_dim": 16, "v_head_dim": 32,
    "index_n_heads": 2, "index_head_dim": 32, "index_topk": 4, "pad_token_id": 0, "bos_token_id": 1, "eos_token_id": 2,
}


class Seen(TorchDispatchMode):
    """Run everything as PyTorch does, noting each operation that has no stated order."""
    used, missing = set(), set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = str(func).removeprefix("aten.")
        if name in fixed_order.EXACT or name in fixed_order.ORDERED:
            Seen.used.add(name)
        elif func._can_decompose():
            with self:
                return func.decompose(*args, **(kwargs or {}))
        else:
            Seen.missing.add(name)
        return func(*args, **(kwargs or {}))


def kind(arch):
    """The configuration class for an architecture, from transformers or from vLLM."""
    from transformers import CONFIG_MAPPING
    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES as names
    from vllm.transformers_utils.config import _CONFIG_REGISTRY as ours
    plain = lambda s: s.replace("_", "").lower()
    stem = plain(re.sub("(ForCausalLM|LMHeadModel|ForConditionalGeneration|Model)$", "", arch))
    for k, v in names.items():
        if arch == v or arch in v:
            return CONFIG_MAPPING[k]
    for table in (ours, CONFIG_MAPPING):
        for k in sorted(table):
            if plain(k) in (stem, stem + "text"):
                return table[k]
    raise LookupError("no configuration known offline")


def configuration(arch, wanted=()):
    """Tiny, with one layer of each kind the default has. `wanted` names settings vLLM asked for that the class lacks."""
    cls = kind(arch)
    c = cls()
    d = c.to_dict()
    small = {k: v for k, v in SMALL.items() if d.get(k, getattr(c, k, None)) is not None or k in ("pad_token_id", *wanted)}
    count = d.get("num_hidden_layers")
    each = {k: v for k, v in d.items() if isinstance(v, list) and len(v) == count}
    kinds = {json.dumps([v[i] for v in each.values()]): i for i in reversed(range(count or 0))}
    kept = sorted(kinds.values()) if len(kinds) > 1 else [0, 0]
    d |= small | {k: [v[i] for i in kept] for k, v in each.items()}
    if "num_hidden_layers" in small:
        d["num_hidden_layers"] = len(kept)
    d |= {"architectures": [arch], "torch_dtype": "float32", "model_type": c.model_type}
    d.pop("transformers_version", None)
    while True:  # some settings are computed from others
        try:
            cls.from_dict(dict(d))
            return d
        except AttributeError as e:
            fixed = re.search("property '(\\w+)' of .* has no setter", str(e))
            if not fixed or fixed[1] not in d:
                raise
            del d[fixed[1]]


def serve(arch, wanted):
    from vllm import EngineArgs, LLMEngine, SamplingParams, TokensPrompt
    fixed_order.InOrder = Seen
    fixed_order.install()
    with tempfile.TemporaryDirectory() as d:
        json.dump(configuration(arch, wanted), open(f"{d}/config.json", "w"))
        llm = LLMEngine.from_engine_args(EngineArgs(
            model=d, skip_tokenizer_init=True, load_format="dummy", dtype="float32", max_model_len=64, block_size=record.BLOCK,
            max_num_batched_tokens=64, max_num_seqs=2, enable_prefix_caching=False, async_scheduling=False, enforce_eager=True,
            num_gpu_blocks_override=9, seed=0, disable_log_stats=True))

    def watch(loaded):
        def wrap(f):
            def run(*args, **kwargs):
                with Seen():
                    return f(*args, **kwargs)
            return run
        plain.extend((loaded.forward, loaded.compute_logits))
        loaded.forward, loaded.compute_logits = map(wrap, plain)
    plain, scores = [], []

    def watch(loaded):
        for p in loaded.parameters():
            if p.is_floating_point():
                p.data.mul_(300)  # vLLM's random weights are under 0.001, which would hide a wrong layer
        plain.extend((loaded.forward, loaded.compute_logits))

        def forward(*args, **kwargs):
            with Seen():
                return plain[0](*args, **kwargs)

        def compute_logits(*args, **kwargs):
            with Seen():
                scores.append(plain[1](*args, **kwargs))
            return scores[-1]
        loaded.forward, loaded.compute_logits = forward, compute_logits
    Seen.used.clear(), Seen.missing.clear()
    llm.apply_model(watch)
    prompt = [5, 6, 7, 8, 9]
    llm.add_request("r", TokensPrompt(prompt_token_ids=prompt), SamplingParams(temperature=0.0, max_tokens=4, detokenize=False, ignore_eos=True))
    while llm.has_unfinished_requests():
        done = llm.step()
    tokens = prompt + list(done[0].outputs[0].token_ids)[:-1]
    seen = {"used": sorted(Seen.used), "missing": sorted(Seen.missing)}

    def trace(m):
        m.forward, m.compute_logits = plain
        exported = model.export(m, 64)
        ops = sorted({str(n.target).removeprefix("aten.") for n in exported.graph.nodes if n.op == "call_function"})
        ours, theirs = torch.stack(model.replay(m, exported.module(), tokens)[len(prompt) - 1:]), torch.cat(scores)
        assert ours.shape == theirs.shape
        return {"traced": ops, "off": float((ours - theirs).abs().max() / theirs.abs().max()), "same bits": bool((ours == theirs).all())}
    try:
        return seen | llm.apply_model(trace)[0]
    except Exception as e:
        traceback.print_exc()
        return seen | {"untraced": f"{type(e).__name__}: {str(e).strip().splitlines()[0][:200] if str(e).strip() else ''}"}


def child(arch, wanted, pipe):
    log = os.open(f"{os.environ.get('SURVEY_LOGS', tempfile.gettempdir())}/survey-{arch}.log", os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
    os.dup2(log, 1), os.dup2(log, 2)
    torch.set_num_threads(1)
    try:
        r = serve(arch, wanted)
    except BaseException as e:
        traceback.print_exc()
        r = {"error": f"{type(e).__name__}: {str(e).strip().splitlines()[0][:200] if str(e).strip() else ''}",
             "used": sorted(Seen.used), "missing": sorted(Seen.missing)}
    pipe.send(r)
    pipe.close()
    os._exit(0)


def survey(archs, at_once=3, limit=60):
    """Each architecture's result, as it finishes. One thread does all the forking."""
    waiting, running = [(a, ()) for a in archs], {}
    while waiting or running:
        while waiting and len(running) < at_once:
            here, there = mp.Pipe(False)
            p = mp.get_context("fork").Process(target=child, args=(*waiting[0], there))
            p.start()
            there.close()
            running[here] = waiting.pop(0), p, time.time()
        ready = mp.connection.wait(running, 1)
        for pipe, ((arch, wanted), p, start) in list(running.items()):
            took = round(time.time() - start, 1)
            if pipe not in ready and took < limit:
                continue
            try:
                r = pipe.recv() if pipe in ready else {"error": f"nothing after {limit} s"}
            except EOFError:
                r = {"error": "the process died"}
            p.kill()
            p.join()
            del running[pipe]
            lacks = re.search("has no attribute '(\\w+)'", r.get("error", ""))
            if lacks and lacks[1] in SMALL and lacks[1] not in wanted:
                waiting.append((arch, (*wanted, lacks[1])))
                continue
            yield arch, r | {"seconds": took}


def main(out, *archs):
    import vllm, transformers  # once, before the forks
    from vllm import LLMEngine  # noqa: F401
    from vllm.model_executor.models import registry
    archs = archs or list(registry._TEXT_GENERATION_MODELS)
    found = {}
    for arch, r in survey(archs):
        found[arch] = r
        print(arch, r["seconds"], r.get("error") or r.get("untraced") or f"traced, off by {r['off']:.0e}", "|", *r.get("missing", []), flush=True)
    json.dump(dict(sorted(found.items())), open(out, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
