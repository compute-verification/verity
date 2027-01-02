"""Try any of vLLM's text models, and see how far it gets and why it stops. This is where to iterate.

    harness.py MODEL ...               each model, alone and then with overlapping requests
    harness.py --save OUT.json [MODEL ...]   the same, one request each, kept in a file. The default is vLLM's whole registry

MODEL is a name from vLLM's registry, such as LlamaForCausalLM. Nothing has to be written for one: it gets a small random
configuration, from `configs/MODEL.json` if that is there, and is served on the CPU with the kernels of `fixed_order.py`. Needs vLLM
built for the CPU, and `serving-model` built by Lake. A model takes about a minute, and reaches the last of these levels it can:

- served: vLLM runs it
- traced: `model.export` traces it, and the trace gives what vLLM computed
- exact: with the scheduler, as one program run by Lean, it gives vLLM's hidden states, scores and tokens bit for bit
- overlapping: so do three requests that share two places, one with its prompt cut and one in a finished one's place. One request
  alone cannot show rows in the wrong order, or a state left by an earlier request

SURVEY_SECONDS, SURVEY_AT_ONCE, SURVEY_DTYPE and SURVEY_LOGS set a model's time limit (90), how many run at once (3), the number type
(float32, or bfloat16) and where each model's log goes.
"""
import contextlib, inspect, json, pathlib, multiprocessing as mp, multiprocessing.connection, os, re, signal, subprocess, sys, tempfile, time, traceback
import record  # sets vLLM's environment
import numpy as np
import torch
import case
from verity_program import lean
from verity_vllm.mirror import fixed_order, from_torch, gpu, loops, model

# Small values for the names configurations use. Only the names a configuration already has are set.
SMALL = {
    **dict.fromkeys(["vocab_size", "padded_vocab_size"], 64), **dict.fromkeys(["hidden_size", "n_embd", "d_model", "word_embed_proj_dim"], 16),
    **dict.fromkeys(["num_hidden_layers", "n_layer", "num_layers", "n_layers"], 3),
    **dict.fromkeys(["num_attention_heads", "n_head", "n_heads"], 2), **dict.fromkeys(["num_key_value_heads", "num_kv_heads", "num_attention_groups"], 2),
    **dict.fromkeys(["intermediate_size", "ffn_dim", "n_inner", "ffn_hidden_size", "moe_intermediate_size"], 16), "head_dim": 8,
    **dict.fromkeys(["shared_expert_intermediate_size"], 16),
    **dict.fromkeys(["max_position_embeddings", "original_max_position_embeddings", "n_positions", "seq_length"], 16), "rotary_dim": 4,
    **dict.fromkeys(["num_experts", "num_local_experts", "n_routed_experts", "moe_num_experts"], 4),
    **dict.fromkeys(["num_experts_per_tok", "moe_k", "moe_topk", "moe_top_k"], 2),
    "n_shared_experts": 1, "n_group": 1, "topk_group": 1, "num_expert_group": 1, "num_experts_per_token": 2, "zero_expert_num": 2, "expert_ffn_hidden_size": 16, "expert_hidden_dim": 16,
    "moe_shared_expert_intermediate_size": 16, "dense_intermediate_size": 16, "first_k_dense_replace": 1, "num_dense_layers": 1,
    "q_lora_rank": 16, "kv_lora_rank": 8, "qk_nope_head_dim": 8, "qk_rope_head_dim": 8, "v_head_dim": 8,
    "max_seq_len": 16, "kv_n_heads": 2, "attention_hidden_size": 16, "attention_head_dim": 8, "kv_channels": 8, "num_query_groups": 2,
    "vocab_size_per_layer_input": 64, "hidden_size_per_layer_input": 8, "laurel_rank": 8, "n_mamba_heads": 2, "mamba_n_heads": 2,
    **dict.fromkeys(["linear_key_head_dim", "linear_value_head_dim"], 8),
    **dict.fromkeys(["linear_num_key_heads", "linear_num_value_heads"], 2),
    "index_n_heads": 2, "index_head_dim": 8, "index_topk": 4, "pad_token_id": 0, "bos_token_id": 1, "eos_token_id": 2,
    "rope_head_dim": 8, "mova_num_experts": 4, "mova_num_experts_per_tok": 2, "share_expert_dim": 16, "share_q_dim": 16, "max_position_embedding": 16,
    # Which layers have no experts, or have them: the first has none.
    "mlp_only_layers": [0], "moe_layers_enum": "1,2",
    "n_heads_in_group": 1, "num_kv_shared_layers": 1, "block_dim": 16, "block_ff_dim": 16, "block_multiple_of": 8, "intermediate_size_mlp": 16,
    # A state's sizes: twice the hidden size is two heads of 16.
    **dict.fromkeys(["state_size", "ssm_state_size", "mamba_d_state", "time_step_rank"], 4),
    **dict.fromkeys(["expand", "mamba_expand", "mamba_num_heads"], 2), **dict.fromkeys(["conv_dim", "conv_dim_out"], 16),
    **dict.fromkeys(["mamba_d_head", "mamba_head_dim", "mamba_headdim"], 16), "mamba_d_ssm": 32, "adapter_rank": 8,
    # Keys and values of two widths, in the layers with a window.
    "swa_num_attention_heads": 2, "swa_num_key_value_heads": 2, "swa_head_dim": 8, "swa_v_head_dim": 4, "sliding_window_size": 4,
    "sliding_window": 4,  # shorter than a run, so the window is used
}
# Settings a published configuration may leave to its model's own code, which is never run here. Given only when vLLM
# asks for them.
FILL = {"rope_theta": 10000.0, "max_position_embeddings": 16, "original_max_position_embeddings": 16, "tie_word_embeddings": False,
        "rms_norm_eps": 1e-6, "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0}, "rope_local_theta": 10000.0,
        "layer_types": ["sliding_attention", "full_attention", "full_attention"], "hidden_act": "silu", "qkv_bias": False, "norm_topk_prob": True,
        "router_enable_expert_bias": True, "interleaved_sliding_window": [4, None, None], "routed_scaling_factor": 1.5}
POSITIONS, PROMPT, NEW = 16, [5, 6, 7, 8, 9], 4


class Loose(fixed_order.InOrder):
    """Run an operation that has no stated order as PyTorch does, and note its name."""
    missing = set()

    def unknown(self, name, func, args, kwargs):
        Loose.missing.add(name)
        return func(*args, **kwargs)


def known(arch):
    try:
        kind(arch)
        return True
    except LookupError:
        return False


def kind(arch):
    """The configuration class for an architecture, from transformers or from vLLM."""
    from transformers import CONFIG_MAPPING
    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES as names
    from vllm.transformers_utils.config import _CONFIG_REGISTRY as ours
    plain = lambda s: s.replace("_", "").lower()
    stem = plain(re.sub("(ForCausalLM|LMHeadModel|ForConditionalGeneration|Model)$", "", arch))
    for k, v in sorted(names.items(), key=lambda x: not x[0].endswith("_text")):  # not one that also has images
        if arch == v or arch in v:
            return ours[k] if k in ours else CONFIG_MAPPING[k]
    for table in (ours, CONFIG_MAPPING):
        for k in sorted(table):
            if plain(k) in (stem, stem + "text"):
                return table[k]
    raise LookupError("no configuration known offline")


def like(arch):
    """Another model vLLM builds with the same code, or with a class this one's derives from, whose configuration is known."""
    from vllm.model_executor.models import ModelRegistry, registry
    table = {**registry._TEXT_GENERATION_MODELS}
    bases = [b.__name__ for b in ModelRegistry._try_load_model_cls(arch).__mro__[1:]]
    for name in [a for a in table if a != arch and table[a] == table[arch]] + [b for b in bases if b in table]:
        if known(name) or (PUBLISHED / f"{name}.json").exists():
            return name


def shrink(d, wanted):
    """Small sizes, and one layer of each kind. A part of a configuration is shrunk like a whole one."""
    apart = {int(k): v for k, v in (d.pop("per_layer_config", None) or {}).items()}  # sizes that differ by layer
    inner = {}
    parts = lambda v: isinstance(v, list) and v and all(isinstance(x, dict) for x in v)
    d = {k: shrink(v, wanted) if isinstance(v, dict) and not k.startswith(("vision", "audio")) and k not in ("id2label", "label2id")
         else [shrink(x, wanted) for x in v] if parts(v) else v for k, v in d.items()}
    if count := d.get("num_hidden_layers"):  # a part's lists of layers' numbers stand beside the whole's, counted from 0
        for part in [k for k, v in d.items() if isinstance(v, dict)]:
            lists = {k: v for k, v in d[part].items() if "layers" in str(k) and isinstance(v, list) and v and all(type(i) is int for i in v)}
            first = int(sorted(sum(lists.values(), [])) == [*range(1, count + 1)])
            d |= {f"{part}.layers.{k}": [i - first for i in v] for k, v in lists.items()}
            inner[part] = {k: first for k in lists}
    unset = {"pad_token_id", "n_group", "topk_group", "num_experts_per_tok"}  # often None by default, which means they are not chosen yet
    small = {k: v for k, v in SMALL.items() if d.get(k) not in (None, []) or k in d and k in unset or k in wanted}
    small |= {k: 1 for k in small if k.startswith("num_experts_per_tok") and d.get(k) == 1}  # vLLM has a case for one
    small |= {k: 2 for k in ("n_groups", "mamba_n_groups", "mamba_ngroups") if (d.get(k) or 1) > 1}
    if "state_size" in small and "num_heads" in d:  # these heads are the state's
        small |= {"num_heads": 2, "head_dim": 16} | ({"intermediate_size": 32} if "intermediate_size" in small else {})
    elif "head_dim" in small and "num_heads" in d and "num_attention_heads" not in d:  # a part for one kind of layer
        small["num_heads"] = 2
    if d.get("index_kpool"):  # the choice of pools is mirrored only where it leaves none out
        small.pop("index_topk", None)
    if d.get("attention_hidden_size") == 2 * (d.get("hidden_size") or 0) > 0:
        small |= {"attention_hidden_size": 32, "attention_head_dim": 16}
    small |= {k: v for k, v in FILL.items() if k in wanted and d.get(k) is None}
    count = d.get("num_hidden_layers") or len(d.get("layers_block_type") or ())  # some classes count the list
    each = {k: v for k, v in d.items() if isinstance(v, list) and v and len(v) == count}
    # A list of layers' numbers says which layers are of a kind.
    chosen = {k: v for k, v in d.items() if isinstance(v, list) and v and re.search("layers|layer_ids|idxs", k) and k not in small
              and all(type(i) is int for i in v) and v == sorted(set(v)) and v[-1] < (count or 0) and (len(v) > 2 or v[-1] > 1)}
    kinds = {json.dumps([v[i] for k, v in each.items() if k not in chosen] + [i in v for v in chosen.values()]): i for i in reversed(range(count or 0))}
    kept = sorted(kinds.values()) if len(kinds) > 1 else [0] * SMALL["num_hidden_layers"]
    if d.get("num_kv_shared_layers"):  # the last ones read the caches of the first
        kept, small["num_kv_shared_layers"] = kept * 2, len(kept)
    if apart:
        d["per_layer_config"] = {i: shrink(apart[k], wanted) for i, k in enumerate(kept) if k in apart}
    d |= small | {k: [min(v[i], small[k]) if k in small else v[i] for i in kept] for k, v in each.items()}
    d |= {k: [i for i, old in enumerate(kept) if old in v] for k, v in chosen.items()}
    for part, lists in inner.items():
        d[part] |= {k: [i + first for i in d.pop(f"{part}.layers.{k}")] for k, first in lists.items()}
    d |= {k: d[k][:SMALL["head_dim"] // 2] for k in ("short_factor", "long_factor") if isinstance(d.get(k), list)}  # one for each pair turned
    if 0 < (d.get("partial_rotary_factor") or 1) < 1:
        d["partial_rotary_factor"] = 0.5  # an even part of a small head
    if "num_hidden_layers" in small:
        d["num_hidden_layers"] = len(kept)
    return d


PUBLISHED = pathlib.Path(__file__).with_name("configs")
LOGS = os.environ.get("SURVEY_LOGS", tempfile.gettempdir())
DTYPE = os.environ.get("SURVEY_DTYPE", "float32")  # the type vLLM serves in: float32, or bfloat16
CARD = None  # the GPU whose kernels to serve with, which `on_gpu.py` sets
DEFAULTS = "the class's defaults"  # in `wanted`: start from them, though a published configuration is known
LEVELS = ["not running", "served", "traced", "exact"]


class Named(dict):
    """A part of a configuration whose settings are read as attributes, as a list of blocks' are."""
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None

    @staticmethod
    def of(x):
        return Named({k: Named.of(v) for k, v in x.items()}) if isinstance(x, dict) else [Named.of(v) for v in x] if isinstance(x, list) else x


def holding(t, d, others={}):
    """A class for the settings `d` of a model of type `t` that keeps each under its own name. `others` are other names for some."""
    from transformers import AutoConfig, PretrainedConfig
    early = {k: d[k] for k in ("max_position_embeddings",) if k in d}  # transformers reads it before it is set

    def init(self, **settings):
        PretrainedConfig.__init__(self, **settings)
        for k, v in list(vars(self).items()):
            if isinstance(v, list):
                setattr(self, k, Named.of(v))
    cls = type("HoldingConfig", (PretrainedConfig,), {"model_type": t, "__init__": init, "attribute_map": others, **early})
    AutoConfig.register(t, cls, exist_ok=True)
    return cls


def published(arch, wanted=()):
    """A model's published configuration, from `configs/`, and its class. Only its sizes are shrunk. A text model gets the
    part for text, unless vLLM asked it for that part."""
    from transformers import CONFIG_MAPPING
    from vllm.transformers_utils.config import _CONFIG_REGISTRY as ours
    d = json.load(open(PUBLISHED / f"{arch}.json"))
    if arch.endswith("ForCausalLM") and "model_type" in d.get("text_config", ()) and "text_config" not in wanted:  # a model that also reads images holds this one
        d = d["text_config"]
    t = d.get("model_type")
    cls = ours[t] if t in ours else CONFIG_MAPPING[t] if t in CONFIG_MAPPING else None
    if cls is None:
        # Its class ships only as the model's own code, which is never run here. A plain class holds the published
        # settings instead, so vLLM's model reads them as it would.
        t = t or re.sub("(?<!^)(?=[A-Z])", "_", re.sub("(ForCausalLM|LMHeadModel|ForConditionalGeneration|Model)$", "", arch)).lower()
        cls = holding(t, d)
    return cls, {k: v for k, v in d.items() if k not in ("auto_map", "quantization_config")}


def configuration(arch, wanted=()):
    """A tiny one. `wanted` names settings vLLM asked for that the class lacks. The class's defaults are the start, or
    the published configuration where `configs/` has one."""
    if (PUBLISHED / f"{arch}.json").exists() and DEFAULTS not in wanted:
        cls, d = published(arch, wanted)
        c = cls.from_dict(dict(d))
        d = c.to_dict()
    elif not known(arch) and (other := like(arch)):
        return configuration(other, wanted) | {"architectures": [arch]}
    else:
        if not known(arch):  # each setting is one that vLLM's own code for the model names
            from vllm.model_executor.models import ModelRegistry
            named = inspect.getsource(sys.modules[ModelRegistry._try_load_model_cls(arch).__module__])
            wanted = (*wanted, *(k for k in SMALL | FILL if re.search(rf"config\.{k}\b|config, *\"{k}\"", named)))
        cls = kind(arch) if known(arch) else holding(arch.lower(), {})
        c = cls()
        d = c.to_dict()
        if "rope_theta" in wanted and not c.sub_configs:  # transformers has moved it, and vLLM's model still reads it where it was
            cls = holding(c.model_type, d, c.attribute_map)
        if (PUBLISHED / f"{arch}.json").exists():
            real, settings = published(arch)
            lost = {*(real.from_dict(settings).to_dict().get("layer_types") or ())} - {*(d.get("layer_types") or ())}
            assert not lost, f"the class's defaults have no layer of kind {', '.join(sorted(lost))}"
    d |= {k: v for k in SMALL if k not in d and isinstance(v := vars(type(c)).get(k), int)}  # defaults the class keeps to itself
    d = shrink(d, wanted)
    d |= {"architectures": [arch], "torch_dtype": DTYPE, "model_type": c.model_type}
    d = {k: v for k, v in d.items() if k != "transformers_version" and (k, v) != ("auto_map", None)}
    while True:  # some settings are computed from others
        try:
            cls.from_dict(dict(d))
            return d
        except AttributeError as e:
            fixed = re.search("property '(\\w+)' of .* has no setter", str(e))
            if not fixed or fixed[1] not in d:
                raise
            del d[fixed[1]]


def recorded(passes, tokens, layers):
    """The run as `record.py` would write it. One request runs alone, so its schedule is plain."""
    steps = [{"kind": "step", "step": k, "rows": [["r", 0, len(PROMPT)] if k == 0 else ["r", len(PROMPT) + k - 1, 1]], "emitted": {"r": 1}, "preempted": [],
              "finished": {"r": {"reason": "length"}} if k == NEW - 1 else {}} for k in range(NEW)]
    arrive = {"kind": "arrive", "request": "r", "before_step": 0, "prompt_len": len(PROMPT), "sampling": {"max_tokens": NEW}}
    return {"trace": [arrive, *steps], "requests": 2, "positions": POSITIONS, "layers": layers, "vocab": SMALL["vocab_size"],
            "budget": POSITIONS, "max_running": 2, "blocks": 8, "block_size": record.BLOCK, "threshold": 0, "prompts": [PROMPT],
            "outputs": [tokens], "stops": [[]], "made": passes}


def compute(arch, run, ours):
    """Run the scheduler and the model as one program in Lean, with vLLM's tokens and choices of experts as advice."""
    data = from_torch.serving(case.config(run), ours)
    r, = lean.check(data, [case.with_model(run, ours.numbers.tolist())])
    good = lean.exact(r)
    return {"level": "exact" if good else "traced", "bytes": len(data), "weights": len(ours.numbers), "gates": r["gates"],
            "tests": r["tests"], "advice": r["advice"]} | ({} if good else {"why": f"Lean disagrees: {r['wrong']} wrong tokens, "
            f"numbers agree: {r['calls agree']}, the advice settles every test: {r['unrolls to the same circuit']}"})


def reason(e):
    return f"{type(e).__name__}: {str(e).strip().splitlines()[0][:200] if str(e).strip() else ''}"


def serve(arch, wanted, note):
    """Serve and mirror one model. `note` is told of each level reached, in case the next one never ends."""
    from vllm import EngineArgs, LLMEngine, SamplingParams, TokensPrompt
    fixed_order.InOrder = Loose
    fixed_order.install()
    if CARD:
        gpu.install(CARD)
    with tempfile.TemporaryDirectory() as d:
        json.dump(configuration(arch, wanted), open(f"{d}/config.json", "w"))
        llm = LLMEngine.from_engine_args(EngineArgs(
            model=d, skip_tokenizer_init=True, language_model_only=True, load_format="dummy", dtype=DTYPE, max_model_len=POSITIONS, block_size=record.BLOCK,
            max_num_batched_tokens=64, max_num_seqs=2, enable_prefix_caching=False, async_scheduling=False, enforce_eager=True,
            num_gpu_blocks_override=9, seed=0, disable_log_stats=True))
    Loose.missing.clear(), Loose.apart.clear()

    def watch(loaded):
        for p in loaded.parameters():
            if p.is_floating_point():
                p.data.mul_(300)  # vLLM's random weights are under 0.001, which would hide a wrong layer
        plain.extend((loaded.forward, loaded.compute_logits))
        return fixed_order.watch(loaded)
    plain = []
    passes, = llm.apply_model(watch)
    llm.add_request("r", TokensPrompt(prompt_token_ids=PROMPT), SamplingParams(temperature=0.0, max_tokens=NEW, detokenize=False, ignore_eos=True))
    while llm.has_unfinished_requests():
        done = llm.step()
    tokens = list(done[0].outputs[0].token_ids)
    found = {"level": "served"}
    if Loose.apart:  # how far the stated arithmetic is from PyTorch's
        found["arithmetic off"] = max((off, name) for name, off in Loose.apart.items())

    def mirror(m):
        note(found)
        m.forward, m.compute_logits = plain
        traces = model.export(m, POSITIONS)
        with Loose():
            made = model.replay(m, traces, PROMPT + tokens[:-1], POSITIONS, len(PROMPT))
        for name, ours in (("hidden", [h for h, _ in made]), ("scores", [s for _, s in made[len(PROMPT) - 1:]])):
            ours = torch.stack(ours).float().numpy()
            theirs = np.array([x for p in passes for x in p[name]], np.uint32).view(np.float32).reshape(ours.shape)
            found[f"{name} off"] = float(abs(ours - theirs).max() / abs(theirs).max())
            found[f"{name} off by token"] = [int((o != t).sum()) for o, t in zip(ours, theirs)]
        if max(found["hidden off"], found["scores off"]) > 1e-4:
            raise ValueError("the trace differs from what vLLM served")
        found["level"] = "traced"
        note(found)
        ours = from_torch.Model(POSITIONS, *traces)
        found["loops"] = [[len(p.copies), len(p.body)] for p in ours.body.parts if isinstance(p, loops.Loop)]
        found["windows"] = sorted(r for r in set(ours.rooms.values()) if r < POSITIONS)
        if Loose.missing:
            raise NotImplementedError("no stated order for " + ", ".join(sorted(Loose.missing)))
        found.update(compute(arch, recorded(passes, tokens, len(model.attentions(m))), ours))
    try:
        llm.apply_model(mirror)
    except Exception as e:
        traceback.print_exc()
        found["why"] = reason(e)
    return found


def child(arch, wanted, pipe):
    os.setsid()  # so that stopping it stops the Lean run it started
    log = os.open(f"{LOGS}/survey-{arch}.log", os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
    os.dup2(log, 1), os.dup2(log, 2)
    torch.set_num_threads(1)
    try:
        r = serve(arch, wanted, lambda found: pipe.send((False, found)))
    except BaseException as e:
        traceback.print_exc()
        r = {"level": "not running", "why": reason(e)}
    pipe.send((True, r))
    pipe.close()
    os._exit(0)


def survey(archs, at_once=3, limit=90):
    """Each architecture's result, as it finishes. One thread does all the forking."""
    waiting, running, first = [(a, ()) for a in archs], {}, {}
    while waiting or running:
        while waiting and len(running) < at_once:
            here, there = mp.Pipe(False)
            p = mp.get_context("fork").Process(target=child, args=(*waiting[0], there))
            p.start()
            there.close()
            running[here] = waiting.pop(0), p, time.time(), {"level": "not running"}
        ready = mp.connection.wait(running, 1)
        for pipe, ((arch, wanted), p, start, reached) in list(running.items()):
            took = round(time.time() - start, 1)
            if pipe not in ready and took < limit:
                continue
            try:
                done, r = pipe.recv() if pipe in ready else (True, reached | {"why": f"not finished after {limit} s"})
            except EOFError:
                done, r = True, reached | {"why": "the process died"}
            if not done:
                reached.update(r)
                continue
            with contextlib.suppress(ProcessLookupError):
                os.killpg(p.pid, signal.SIGKILL)
            p.join()
            del running[pipe]
            lacks = re.search("has no attribute '(\\w+)'", r.get("why", ""))
            if lacks and (lacks[1] in SMALL or lacks[1] in FILL or lacks[1] == "text_config") and lacks[1] not in wanted:
                waiting.append((arch, (*wanted, lacks[1])))
                continue
            r |= {"seconds": took}
            if r["level"] != "exact" and DEFAULTS not in wanted and (PUBLISHED / f"{arch}.json").exists() and known(arch):
                first[arch] = r | {"from": "published configuration"}
                waiting.append((arch, (DEFAULTS,)))  # and keep the better
                continue
            if arch in first:
                r |= {"from": "class defaults"}
                if r["level"] != "exact":
                    print(arch, "also", first[arch]["level"], first[arch].get("why", ""), flush=True)
                r = max(first.pop(arch), r, key=lambda r: LEVELS.index(r["level"]))
            yield arch, r


def overlapping(arch, wanted):
    """Serve three requests through `VerityVLLM`, in this process, and compare everything with Lean."""
    from vllm import SamplingParams
    from verity_vllm import integration
    from verity_vllm.mirror.serve import Request, Room
    engine = integration.engine

    def grown(arguments):
        """vLLM's random weights are under 0.001, which would hide a wrong layer."""
        llm = engine(arguments)
        llm.apply_model(lambda m: [p.data.mul_(300) for p in m.parameters() if p.is_floating_point()] and None)
        return llm
    integration.engine = grown
    ask = lambda prompt, n, step: Request(prompt, SamplingParams(temperature=0, max_tokens=n, detokenize=False, ignore_eos=True), step)
    with tempfile.TemporaryDirectory() as d:
        json.dump(configuration(arch, wanted), open(f"{d}/config.json", "w"))
        model = integration.VerityVLLM(dict(
            model=d, skip_tokenizer_init=True, language_model_only=True, load_format="dummy", dtype=DTYPE, max_model_len=POSITIONS, block_size=record.BLOCK,
            max_num_batched_tokens=5, max_num_seqs=2, enable_prefix_caching=False, num_gpu_blocks_override=17, seed=0, disable_log_stats=True),
            Room(requests=3, steps=12))
        run = model.serve([ask([5, 6, 7, 8, 9, 3], 2, 0), ask([9, 4, 11], 3, 1), ask([12, 5], 2, 2)])
        r, = lean.check(model.program, [run.case])
    print("==" + json.dumps({"exact": lean.exact(r), "gates": r["gates"], "wrong tokens": r["wrong"], "numbers agree": r["calls agree"]}), flush=True)
    os._exit(0)


def together(arch, alone):
    """`overlapping`, in a process of its own: vLLM keeps one engine's state for a process."""
    start, wanted = time.time(), [DEFAULTS] if alone.get("from") == "class defaults" else []
    while True:
        p = subprocess.run([sys.executable, "-B", __file__, "--overlapping", arch, *wanted], capture_output=True, text=True, timeout=1500)
        lacks = re.findall(r"^(?:\[rank0\]: )?AttributeError: '\w+' object has no attribute '(\w+)'", p.stderr, re.M)
        if not lacks or lacks[-1] in wanted:
            break
        wanted.append(lacks[-1])  # vLLM asked for a setting that the class lacks, as in the survey
    said = [json.loads(l[2:]) for l in p.stdout.splitlines() if l.startswith("==")]
    errors = re.findall(r"^(?:\[rank0\]: )?([\w.]*(?:Error|Refused).*)", p.stderr, re.M)
    r = (said[0] if said else {"exact": False, "why": errors[-1][:200] if errors else p.stderr[-200:]}) | {"seconds": round(time.time() - start, 1)}
    return r


def main(*archs):
    out = archs[1] if archs[:1] == ("--save",) else None
    archs = archs[2:] if out else archs
    assert archs or out, __doc__
    import vllm, transformers  # once, before the forks
    from vllm import LLMEngine  # noqa: F401
    from vllm.model_executor.models import registry
    archs = archs or list(registry._TEXT_GENERATION_MODELS)
    found = {}
    at_once, limit = int(os.environ.get("SURVEY_AT_ONCE", 3)), int(os.environ.get("SURVEY_SECONDS", 90))
    for arch, r in survey(archs, at_once, limit):
        found[arch] = r
        print(arch, r["seconds"], r["level"], r.get("why", ""), flush=True)
    if out:
        return write(found, out)
    for arch in (a for a, r in found.items() if r["level"] == "exact"):
        r = together(arch, found[arch])
        print(arch, r["seconds"], "overlapping" if r["exact"] else f"not overlapping: {r.get('why') or r}", flush=True)
    for arch in (a for a, r in found.items() if r["level"] != "exact"):
        print(f"{arch}'s log is {LOGS}/survey-{arch}.log")


def write(found, out):
    """One model a line, so a change to one is one changed line."""
    open(out, "w").write("{\n" + ",\n".join(f" {json.dumps(k)}: {json.dumps(v)}" for k, v in sorted(found.items())) + "\n}\n")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--overlapping"]:
        overlapping(sys.argv[2], tuple(sys.argv[3:]))
    main(*sys.argv[1:])
