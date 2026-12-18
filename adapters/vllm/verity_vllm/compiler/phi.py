"""φ — the base context known before execution, from which the predictor builds a Program without tracing.

    Phi.model     the pinned checkpoint: repo, revision and its `config.json` (the HF config the model class is built from)
    Phi.target    the declared `TargetProfile` (its card, or the capability and SM count a device reported; batch invariance,
                  numerics profile, FA version knob): a target that names its card names the GPU vLLM's tuned configs are keyed
                  by (`TargetProfile.device_name`)
    Phi.tp        {"world", "rank"}
    Phi.sampling  the row's declared sampling policy (`build_sampling.sampling_policy` shape: greedy | stochastic)
    Phi.engine    the engine args (block_size, max_num_seqs, max_num_batched_tokens, chunked prefill, prefix caching,
                  disable_custom_all_reduce), the layout of an FP8 KV cache (`kv_cache_dtype`: `STATED_KV_LAYOUT`), the speculative
                  decoding it drafts under (`speculative`: `STATED_SPECULATIVE`) and the `env` its engines run under (the
                  all-reduce switches)
    Phi.workload  the workload manifest's requests (request_id, prompt length, max_tokens, arrive_step, seed, n)
    Phi.execution the row's execution label (`bi-eager`, `eager`): the target's batch invariance and execution mode

`phi_of(row)` reads φ from a Build row's DECLARED inputs only: the row id, its workload manifest and the pinned
checkpoint's `config.json`.  It never reads a Build output (descriptor, result, derive report): what the Build derived is the
ground truth the prediction is scored against, not an input to it.

`served_phi` is φ of an engine that served, from its run's record: the one formula every compile of a served engine's
requests reads φ by.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any

from verity_vllm.base.schema_ids import PHI_SCHEMA

if TYPE_CHECKING:
    from verity_vllm.dispatch.target_profile import TargetProfile

__all__ = ["Phi", "hf_config_path", "phi_of", "phi_of_serve", "registered_seed", "sampling_of", "served_phi", "workload_phi"]


@dataclass
class Phi:
    schema: str = PHI_SCHEMA
    model: dict[str, Any] = field(default_factory=dict)       # {"repo", "revision", "hf_config"}
    target: dict[str, Any] = field(default_factory=dict)      # TargetProfile.to_json()
    tp: dict[str, Any] = field(default_factory=lambda: {"world": 1, "rank": 0})
    sampling: dict[str, Any] = field(default_factory=lambda: {"kind": "greedy"})
    engine: dict[str, Any] = field(default_factory=dict)
    workload: dict[str, Any] = field(default_factory=dict)
    execution: str = field(kw_only=True)
    profile: str = "b1-eager-v3"

    def to_json(self) -> dict:
        return {"schema": self.schema, "model": self.model, "target": self.target, "tp": self.tp, "sampling": self.sampling,
                "engine": self.engine, "workload": self.workload, "execution": self.execution, "profile": self.profile}

    @classmethod
    def from_json(cls, d: dict) -> Phi:
        if d.get("schema") != PHI_SCHEMA:
            raise ValueError(f"phi schema {d.get('schema')!r} != {PHI_SCHEMA!r}")
        engine, workload = d.get("engine"), d.get("workload")   # a φ that leaves one out declares no engine argument, no request
        if not isinstance(d.get("execution"), str) or not d["execution"]:
            raise ValueError("phi states no execution label (execution), so its target's mode can't be read")
        return cls(model=dict(d["model"]), target=dict(d["target"]), tp=dict(d.get("tp") or {"world": 1, "rank": 0}),
                   sampling=dict(d.get("sampling") or {"kind": "greedy"}), engine=dict(engine) if engine else {},
                   workload=dict(workload) if workload else {}, execution=d["execution"], profile=d.get("profile", "b1-eager-v3"))

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(self.to_json(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    @property
    def hf_config(self) -> dict:
        config = self.model.get("hf_config")   # a model block that carries no config.json has an empty one
        return dict(config) if config else {}

    @property
    def requests(self) -> list[dict]:
        declared = self.workload.get("requests")   # a workload that states none has no request
        return list(declared) if declared else []

    def target_profile(self) -> TargetProfile:
        """The declared `TargetProfile`; where the target block does not declare `batch_invariant`, the one the execution label names
        (`TargetProfile.execution_label`: a `bi-*` row runs the batch-invariant kernels, an `eager` row vLLM's defaults), and a
        ValueError where it names neither."""
        from verity_vllm.dispatch.target_profile import TargetProfile
        names = {f.name for f in fields(TargetProfile)}
        tp = TargetProfile(**{k: (tuple(v) if k == "compute_capability" else v) for k, v in self.target.items() if k in names})
        tp = tp if tp.numerics_profile == self.profile else tp.with_overrides(numerics_profile=self.profile)
        if "batch_invariant" in self.target:
            return tp
        named = [t for t in (tp.with_overrides(batch_invariant=b) for b in (True, False)) if t.execution_label == self.execution]
        if not named:
            raise ValueError(f"phi's target declares no batch_invariant and its execution {self.execution!r} is no label of either mode")
        return named[0]

    def request_shapes(self) -> list[tuple[int, int]]:
        """The distinct (LP, T) request shapes of the workload in first-occurrence order (T = max_tokens - 1 decode steps)."""
        seen: list[tuple[int, int]] = []
        for r in self.requests:
            s = (_prompt_len(r), _max_tokens(r) - 1)
            if s not in seen:
                seen.append(s)
        return seen


def _prompt_len(r: dict) -> int:
    if r.get("prompt_token_ids") is not None:
        return len(r["prompt_token_ids"])
    stated: Any = r.get("prompt_len") or r.get("input_len")   # a request that states neither has no length: `int`'s TypeError
    return int(stated)


def _max_tokens(r: dict) -> int:
    params = r.get("sampling_params")   # where a request may state its `max_tokens` instead; one that states it nowhere has 0
    return int(r.get("max_tokens") or (params.get("max_tokens") if params else None) or 0)


def hf_config_path(hf_home: str, repo: str, revision: str) -> str:
    return os.path.join(hf_home, "models--" + repo.replace("/", "--"), "snapshots", revision, "config.json")


def phi_of(rec: dict, *, hf_home: str | None = None, config: str | None = None) -> Phi:
    """φ from a row's declared inputs: never a Build output (the traced Programs are what φ's prediction is scored against).  The
    checkpoint's `config.json` is `config`, else the pinned snapshot's under `hf_home`."""
    from verity_vllm.dispatch.config import DTYPES, RowEngine
    from verity_vllm.dispatch.row_ids import RowId
    from verity_vllm.dispatch.devices import card_sku, device_name_of_row
    from verity_vllm.dispatch.row_device import declared_profile

    from .served_needs import Unexpressible
    rid = RowId.parse(rec["row"])
    w = rec.get("workload")
    if not w:
        raise Unexpressible(f"row {rec['row']}: no declared workload manifest at {rec.get('workload_path')}")
    repo = w.get("model")
    rev: Any = RowEngine.of(w).revision   # a row that pins none names no snapshot dir: without `config`, os.path.join's TypeError
    cp = config or hf_config_path(str(hf_home), repo, rev)
    if not os.path.exists(cp):
        raise Unexpressible(f"no config.json for {repo}@{rev} under {hf_home}")
    with open(cp) as f:
        hf = json.load(f)
    declared = w.get("requests")   # a manifest that states no requests declares none
    reqs = [{"request_id": q.get("request_id"), "index": q.get("index", i), "prompt_len": q.get("prompt_len") or q.get("prompt_token_ids"),
             "max_tokens": q.get("max_tokens"), "arrive_step": q.get("arrive_step", 0), "n": q.get("n"), "seed": q.get("seed")}
            for i, q in enumerate(declared)] if declared else []
    target = declared_profile(rec["row"], w)
    if (device := device_name_of_row(rec["row"])) is not None:
        target["card"] = card_sku(device)
    eng = RowEngine.of(w)
    phi = Phi(model={"repo": repo, "revision": rev, "hf_config": hf, "dtype": DTYPES.get(rid.dtype, rid.dtype)}, target=target,
              tp={"world": rid.world, "rank": 0}, engine={**eng.args, **({"env": dict(eng.env)} if eng.env else {})},
              workload={"requests": reqs}, execution=rid.execution, profile=target.get("numerics_profile") or "b1-eager-v3")
    phi.sampling = sampling_of(w, phi)
    return phi


#: the policy fields a component Program reads (`vllm_meta.make_wrapper`); the rest of the Build's policy record is provenance
_POLICY_FIELDS = ("kind", "temperature", "top_p", "top_k", "seeded", "splits", "rid")


def sampling_of(w: dict, phi: Phi) -> dict:
    """The row's sampling policy as the Build declares it (`build_sampling.sampling_policy` over the workload manifest, then
    `sampler_geometry` on the declared target: the registered split count)."""
    from .build_sampling import sampler_geometry, sampling_policy

    from .served_needs import Unexpressible
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "workload.json")
        with open(path, "w") as f:
            json.dump(w, f)
        pol = sampling_policy(None, path)
        refusal = sampler_geometry(pol, phi.target_profile()) if pol.get("kind") == "stochastic" else None
    if refusal is not None:
        raise Unexpressible(f"sampling: the Build refuses the policy ({refusal.get('hint')})")
    return {k: pol[k] for k in _POLICY_FIELDS if k in pol}


def workload_phi(row: str, case: str) -> Phi:
    """The φ of a workload of record (`workloads.row_file`, fetched when absent), its checkpoint's config.json the package's
    pinned copy (`hf_configs/<case>.config.json`), as `phi_of` makes it."""
    from verity_vllm.dispatch.config import RowEngine
    from verity_vllm.models.workloads import row_file
    from verity_vllm.models.dense_generic import HF_CONFIG_DIR
    w = json.loads(row_file(row).read_text())
    home = Path(tempfile.mkdtemp(prefix="step-needs-hf-"))
    model = w["model"]
    revision: Any = RowEngine.of(w).revision   # a row that pins none names no snapshot dir: os.path.join's TypeError
    cp = Path(hf_config_path(str(home), model, revision))
    cp.parent.mkdir(parents=True, exist_ok=True)
    cp.write_bytes((HF_CONFIG_DIR / f"{case}.config.json").read_bytes())
    return phi_of({"row": row, "workload": w}, hf_home=str(home))


#: the engine args a served engine's φ carries from its engine record: the ones class G states (`engine_classes.CLASS_G_LIMITS`,
#: the prefix cache). A request Program's length rule reads ``max_model_len`` (`steps.compile_steps`), so two compiles of one
#: served engine's requests that read them differently compile different Programs
REGISTERED_ENGINE = ("max_num_batched_tokens", "max_model_len", "long_prefill_token_threshold", "max_num_seqs", "enable_prefix_caching")
#: the ``kv_cache_dtype`` values a launch's request Programs are stated at: vLLM's default, and bf16 by name, the default's
#: format for a model computed in bf16
STATED_KV_CACHE = ("auto", "bfloat16")
#: the FP8 KV cache a launch's request Programs are stated at beyond `STATED_KV_CACHE`, by (``kv_cache_dtype``, the model's
#: architecture, `family_facts`' ``arch``), on a target that registers `KV_LAYOUT_KERNEL`: the layout vLLM d9105ea80 stores it
#: in, which φ's engine states as its ``kv_cache_dtype``. On cc 9.0 the first sparse MLA backend whose latent cache takes ``fp8``
#: is FLASHMLA_SPARSE (platforms/cuda.py:136-151; flashmla_sparse.py:110-118 lists ``fp8`` as ``fp8_ds_mla``'s alias and not
#: ``fp8_e4m3``), and the layer stores a quantized cache in its layout ``fp8_ds_mla`` (mla_attention.py:353-370)
STATED_KV_LAYOUT = {("fp8", "dsa-moe"): "fp8_ds_mla"}
#: the attention backend a launch at a `STATED_KV_LAYOUT` format may name: the one that stores it in that layout
KV_LAYOUT_BACKEND = "FLASHMLA_SPARSE"
#: the launch (`dispatch.LAUNCHES`) and kernel a target's dispatch row names where vLLM serves `STATED_KV_LAYOUT` through
#: `KV_LAYOUT_BACKEND`
KV_LAYOUT_KERNEL = ("sparse_mla_fp8", "flashmla")


def _registers_kv_layout(capability: tuple[int, ...] | None) -> bool:
    """Whether a target of compute ``capability`` registers `KV_LAYOUT_KERNEL` at vLLM's served defaults."""
    from verity_vllm.dispatch.dispatch import LAUNCHES, dispatch
    from verity_vllm.dispatch.gemm_targets import (
        UnregisteredGemmTarget,
        gemm_target_for,
    )
    if capability is None:
        return False
    try:
        gemm_target_for(capability, batch_invariant=False)
        row = dispatch(f"sm_{capability[0]}{capability[1]}", *LAUNCHES[KV_LAYOUT_KERNEL[0]], "default")
    except (UnregisteredGemmTarget, LookupError):
        return False
    return row.kernel == KV_LAYOUT_KERNEL[1]
#: the engine args that turn speculative decoding on: the config, and vLLM's short forms of its method, model and token count
SPECULATIVE = ("speculative_config", "spec_method", "spec_model", "spec_tokens")
#: the `SpeculativeConfig` fields of vLLM's short forms in `SPECULATIVE`
SPECULATIVE_SHORT = {"spec_method": "method", "spec_model": "model", "spec_tokens": "num_speculative_tokens"}
#: the one speculative decoding φ states, as its engine's ``speculative`` (the `SpeculativeConfig` fields set): the model's own
#: MTP module drafting 5 tokens a decode row. Every other field set, method or count is refused by name
STATED_SPECULATIVE = {"method": "mtp", "num_speculative_tokens": 5}


def _speculative(kw: Mapping[str, Any]) -> dict | None:
    """The speculative decoding the engine args ``kw`` turn on, `STATED_SPECULATIVE`, or None where none of `SPECULATIVE` is
    set; a ValueError naming the arg for a launch that states it in both the config's form and the short ones, a config that
    is no mapping, or a field set to a value `STATED_SPECULATIVE` doesn't hold (another method or count, a draft model, any
    other field) or left out of it."""
    config = kw.get("speculative_config")
    short = {f: kw[k] for k, f in SPECULATIVE_SHORT.items() if kw.get(k) is not None}
    if config is None and not short:
        return None
    if config is not None and short:
        also = ", ".join(f"{k}={kw[k]!r}" for k in SPECULATIVE_SHORT if kw.get(k) is not None)
        raise ValueError(f"engine speculative_config={config!r} beside {also}: the launch states its speculative decoding twice. "
                         "Serve with one of the two to compile it")
    if config is not None and not isinstance(config, Mapping):
        raise ValueError(f"engine speculative_config={config!r}: φ reads a speculative config as a mapping of SpeculativeConfig's "
                         "fields. Serve with it as one to compile it")
    name = {f: f"speculative_config.{f}" for f in config} if config is not None else {f: k for k, f in SPECULATIVE_SHORT.items()}
    stated = {f: v for f, v in (dict(config) if config is not None else short).items() if v is not None}
    want = " and ".join(f"{f}={v!r}" for f, v in STATED_SPECULATIVE.items())
    for f, v in sorted(stated.items()):
        if f not in STATED_SPECULATIVE or type(v) is not type(STATED_SPECULATIVE[f]) or v != STATED_SPECULATIVE[f]:
            raise ValueError(f"engine {name[f]}={v!r}: a request Program states speculative decoding only at {want}, so the "
                             f"compile of this launch would be Programs it did not run. Serve at {want}, or with speculative "
                             "decoding off, to compile it")
    for f in STATED_SPECULATIVE:
        if f not in stated:
            raise ValueError(f"engine speculative decoding {stated!r} leaves {f} unset: a request Program states it only at {want}. "
                             f"Serve at {want}, or with speculative decoding off, to compile it")
    return dict(STATED_SPECULATIVE)


def _refuse_unstated(kw: Mapping[str, Any], model_type: str | None = None, capability: tuple[int, ...] | None = None) -> str | None:
    """The layout φ states for the launch's KV cache (`STATED_KV_LAYOUT`, at the architecture of the model's ``model_type`` on a target of compute
    ``capability``), None for a launch at a format of `STATED_KV_CACHE` or none; a ValueError for engine args that serve what no
    request Program states: another KV cache format (a ``kv_cache_dtype`` outside both), whose cache other kernels than the
    default's may write and read, the FP8 one beside an attention backend other than `KV_LAYOUT_BACKEND` or with layers kept at
    the default (``kv_cache_dtype_skip_layers``, mla_attention.py:466-471), either of which stores it otherwise. φ carries none
    of those (`REGISTERED_ENGINE`), so the compiler's check of φ's engine (`domain.engine_facts`) never sees them, and the
    compile of such a launch would be the Programs of a launch without them, which it did not run."""
    cache, layout = kw.get("kv_cache_dtype"), None
    if cache is not None and cache not in STATED_KV_CACHE:
        from verity_vllm.models.family_facts import FAMILY_FACTS
        arch = FAMILY_FACTS.get(model_type or "", {}).get("arch")
        layout = STATED_KV_LAYOUT.get((cache, arch)) if _registers_kv_layout(capability) else None
        if layout is None:
            stated = "; ".join(f"at kv_cache_dtype {c!r} only the {m} architecture's on a target registering {KV_LAYOUT_KERNEL[1]} "
                               f"{KV_LAYOUT_KERNEL[0]} (its layout {lay})" for (c, m), lay in STATED_KV_LAYOUT.items())
            raise ValueError(f"engine kv_cache_dtype={cache!r} for model_type {model_type!r} on cc {capability!r}: a request Program "
                             f"models the KV cache of a launch at kv_cache_dtype {' or '.join(STATED_KV_CACHE)}, and {stated}, so the "
                             "compile of this launch would be Programs it did not run. Serve with kv_cache_dtype at vLLM's default to "
                             "compile it")
        backend, skipped = kw.get("attention_backend"), kw.get("kv_cache_dtype_skip_layers")
        if backend is not None and backend != KV_LAYOUT_BACKEND:
            raise ValueError(f"engine attention_backend={backend!r} at kv_cache_dtype={cache!r}: a request Program models that cache "
                             f"in {KV_LAYOUT_BACKEND}'s layout {layout}, which another backend does not store it in. Leave the backend "
                             "to vLLM to compile it")
        if skipped:
            raise ValueError(f"engine kv_cache_dtype_skip_layers={skipped!r} at kv_cache_dtype={cache!r}: a request Program models "
                             f"every layer's cache in the layout {layout}, and those layers keep the default's. Serve with no layer "
                             "skipped to compile it")
    return layout


def engine_of(meta: Mapping[str, Any], rank: int, hf_config: Mapping[str, Any] | None = None) -> tuple[dict, dict]:
    """A served engine's tensor-parallel world at ``rank`` and its engine args (`REGISTERED_ENGINE`), from the run's engine record
    (``meta``'s ``engine_record``: `LLM.engine_record`'s ``engine_kwargs``; where the launch left ``max_model_len`` to vLLM, -1,
    the length the built engine reads back, ``effective``), the layout of an FP8 KV cache as ``kv_cache_dtype`` (`STATED_KV_LAYOUT`,
    for the model of the pinned config ``hf_config`` on the run's ``target``), its speculative decoding as ``speculative`` where
    it drafts (`STATED_SPECULATIVE`, which `domain.check_phi` refuses to build a Program for until the predictor models drafts),
    and, from a record of the environment its build set (``env_flags``), the DSA top-k's (`engine_classes.DSA_TOPK_ENV`) as set or
    not, so `predict.dsa` refuses a row past INDEX_TOPK the engine served in the kernels' own order; a ValueError for a rank the
    world doesn't have, and for a launch that names another KV cache format (`_refuse_unstated`) or decodes speculatively
    otherwise (`_speculative`)."""
    from verity_vllm.dispatch.engine_classes import DSA_TOPK_ENV

    rec = meta.get("engine_record")
    kw = None if rec is None else rec.get("engine_kwargs")
    layout = None
    if kw is not None:
        model_type = str(hf_config.get("model_type", "")).lower() if hf_config else None
        target = meta.get("target")
        cc = None if target is None else target.get("compute_capability")   # a target that states none: no capability φ states a layout at
        layout = _refuse_unstated(kw, model_type, None if cc is None else tuple(int(x) for x in cc))
    world = 1 if kw is None else int(kw.get("tensor_parallel_size") or 1)
    if not 0 <= rank < world:
        raise ValueError(f"rank {rank}: the run's engine has tensor-parallel world {world}")
    engine = {} if kw is None else {k: kw[k] for k in REGISTERED_ENGINE if k in kw}
    if layout is not None:
        engine["kv_cache_dtype"] = layout
    spec = None if kw is None else _speculative(kw)
    if spec is not None:
        engine["speculative"] = spec
    if engine.get("max_model_len") == -1:
        effective = rec.get("effective")
        engine["max_model_len"] = None if effective is None else effective.get("max_model_len")
    if rec is not None and "env_flags" in rec:
        flags = rec["env_flags"]
        engine["env"] = {} if flags is None else {k: flags[k] for k in DSA_TOPK_ENV if k in flags}
    return {"world": world, "rank": rank}, engine


def checkpoint_dtype(hf_config: Mapping[str, Any]) -> str | None:
    """The checkpoint dtype φ states (``model["dtype"]``, in `config.DTYPES`' names, as `predict.score` states a served row's from its
    id), read from the pinned config's `quantization_config`: a block-FP8 checkpoint (``quant_method: fp8``, ``fmt: e4m3``) is
    ``float8_e4m3fn``, the dtype `predict.dsa`'s domain requires. Any other config states none, and the decoder takes the dtype its
    config's shape implies (bfloat16, or int8)."""
    from verity_vllm.dispatch.config import DTYPES

    q = hf_config.get("quantization_config")
    return DTYPES["fp8"] if q is not None and q.get("quant_method") == "fp8" and q.get("fmt", "e4m3") == "e4m3" else None


def served_phi(meta: Mapping[str, Any], hf_config: Mapping[str, Any], rank: int = 0) -> Phi:
    """φ of an engine that served, from its run's record ``meta`` (its ``model`` and ``revision``, its ``target`` profile, its
    ``execution`` label, and its ``engine_record``): the model at its pinned config ``hf_config``,
    with the checkpoint dtype that config states (`checkpoint_dtype`), on the run's target at its execution, at the engine's
    tensor-parallel world at ``rank`` with the engine args class G states and the layout of an FP8 KV cache (`engine_of`, whose
    ValueError it raises); no workload. A served window's registered compiler and the Builds its row dir holds both compile under
    it, so the Programs the one compiles are the Programs the other wrote."""
    tp, engine = engine_of(meta, rank, hf_config)
    dtype = checkpoint_dtype(hf_config)
    return Phi(model={"repo": meta["model"], "revision": meta["revision"], "hf_config": dict(hf_config), **({"dtype": dtype} if dtype else {})},
               target=dict(meta["target"]), execution=meta["execution"], tp=tp, engine=engine)


def phi_of_serve(serve: Mapping[str, Any], hf_config: str | None = None, target: str | None = None) -> Phi:
    """φ of a served engine from its ``serve.json`` (`served_phi`): the pinned model (``model``, ``revision`` and the checkpoint's
    ``config.json``: ``hf_config``, else the pin's config of record, `dense_generic.pinned_hf_config`), the serving device's target
    profile (``target``, else the file ``target``), the execution label (``execution``, else ``engine.execution``) and the engine
    record (``engine``); no workload. A ValueError names what ``serve.json`` lacks, a model no manifest pins with no
    ``hf_config`` among it."""
    import json
    from pathlib import Path

    from verity_vllm.models.dense_generic import pinned_hf_config

    prof = json.loads(Path(target).read_text()) if target else serve.get("target")
    if not isinstance(prof, Mapping):
        raise ValueError("serve.json records no target profile (the serving device's TargetProfile.to_json()), so φ can't be read: "
                         "--target F gives it")
    engine = serve.get("engine")
    execution = serve.get("execution") or (engine.get("execution") if isinstance(engine, Mapping) else None)
    if not isinstance(execution, str) or not execution:
        raise ValueError("serve.json records no execution label (execution, engine.execution), so φ can't be read")
    path = hf_config or pinned_hf_config(serve["model"], serve["revision"])
    if path is None:
        raise ValueError(f"{serve['model']}@{serve['revision']} is pinned by no manifest, so φ reads its config.json from "
                         "the one given (hf_config)")
    return served_phi({"model": serve["model"], "revision": serve["revision"], "target": prof, "execution": execution,
                       "engine_record": engine if isinstance(engine, Mapping) else None}, json.loads(Path(path).read_text()))


def registered_seed(serve: Mapping[str, Any]) -> int:
    """The default seed a served window's docket fixes, `engine.served_seed.DEFAULT_SEED`; a ValueError when ``serve.json`` says
    the server filled in another (or says none), since a request that sent no seed would be compiled under a seed its sample
    didn't use."""
    from verity_vllm.recorder.served_seed import DEFAULT_SEED

    seed = serve.get("default_seed")
    if type(seed) is not int or seed != DEFAULT_SEED:
        raise ValueError(f"serve.json: the run's server filled in default seed {seed!r}, and the registered one is "
                         f"engine.served_seed.DEFAULT_SEED ({DEFAULT_SEED}): serve it under that rule")
    return DEFAULT_SEED
