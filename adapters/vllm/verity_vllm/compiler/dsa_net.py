"""One rank's DSA decoder configuration (`Net`): the weights record, the target's selections and the refusals of what the
compiler's step needs (`step_needs`) cannot express, with the vocabulary's kind for a role (`kind`)."""

from __future__ import annotations

import re
from typing import Any, NoReturn

from verity.circuits.types import Array, Type, Value

from .phi import Phi
from .served_needs import Unexpressible

__all__ = ["Net", "Unexpressible", "kind"]


def _refuse(fact: str) -> NoReturn:
    raise Unexpressible(f"vocabulary cannot express: {fact}")


def kind(role: str, **statics: Any) -> Any:
    """The vocabulary's kind for `role` at `statics` (the object the rules' `ctx.kind` returns), or `Unexpressible` naming why not."""
    from verity_vllm.dispatch import targets as TG
    from verity_vllm.dispatch.vocab import PROFILE_B1_EAGER_V3 as VOC
    try:
        fn = VOC.kind(role, **statics)
    except TG.UnregisteredTarget as e:
        raise Unexpressible(f"numerics_unregistered: {e}") from None
    if fn is None:
        raise Unexpressible(f"vocabulary {VOC.name!r} has no kind for role {role!r} with {statics}")
    return fn


def served_class(vllm_class: str) -> str:
    """The class vLLM instantiates for a family (`FAMILY_FACTS[...]["vllm_class"]`): the one its registry maps the architecture to
    ("X (= Y)" is Y), else the named class."""
    alias = re.search(r"\(= (\w+)\)", vllm_class)
    named: Any = re.match(r"\w+", vllm_class)   # as given: a class that begins with no word character is None's AttributeError
    return alias.group(1) if alias else named.group(0)


def _arr(shape: tuple[int, ...], w: int) -> Type:
    t: Type = Value(w)
    for n in reversed(shape):
        t = Array(int(n), t)
    return t


def _arr_shape(t: Type) -> tuple[int, ...]:
    shape = []
    while isinstance(t, Array):
        shape.append(t.n)
        t = t.elem
    return tuple(shape)


def graph_capture_sizes(phi) -> tuple[int, ...]:
    """The capture sizes of φ's breakable CUDA graphs (`TargetProfile.graph_capture_sizes`); () for an execution without them."""
    return phi.target_profile().graph_capture_sizes()


def _at(t: Type, path: tuple) -> Type:
    for p in path:
        t = t.elem if isinstance(p, int) else dict(t.fields)[p]
    return t


class Net:
    """One rank's decoder: the configuration, the weights record (`leaves`), the peers a pass reads (`peer_shapes`) and the target's
    selections."""

    DOMAIN = ((8,), ("eager", "compiled"), ("float8_e4m3fn",), ("fp8_ds_mla",))
    #: the served launches the forward writes, each with the kernels it writes Calls for; the target names the one vLLM runs
    #: (`targets.kernel_of`, `GemmTarget.kernels`), and a launch whose kernel is none of these is refused by name (`route`)
    ROUTES = {"sparse_mla": ("fa3", "trtllm_gen"), "dense_mha_prefill": ("fa3",), "sparse_mla_fp8": ("flashmla",),
              "bf16_linear": ("cublas",), "bf16_f32out": ("cublas",), "router_gemm": ("cutedsl_ll_bf16", "cutedsl_ll_bf16_cc10x"),
              "fp8_block_linear": ("flashinfer_deepgemm", "deepgemm_mxf8"), "fp8_moe_tuned_tile": ("triton_mma_rule", "triton_tcgen05_rule"),
              "dsa_mqa_logits": ("deepgemm_hopper", "deepgemm_blackwell")}
    #: the launches only some steps or caches take, refused where one is written rather than when the decoder is made
    SOMETIMES = ("dense_mha_prefill", "sparse_mla_fp8")

    def __init__(self, phi: Phi, M: int, history: int) -> None:
        from op_circuits.registry import dsa
        from op_circuits.registry.tp_allreduce import settings_of
        from verity_vllm.models import family_facts as FF
        from verity_vllm.dispatch.engine_classes import DSA_TOPK_ENV
        from verity_vllm.models.derive import (
            MLA_SCALES,
            derive_config,
            mla_weight_field,
        )
        from verity_vllm.models import model as analytic
        from verity_vllm.dispatch import targets as TG
        from verity_vllm.dispatch.dsa import FA3_SPARSE_GEOMETRY, SPARSE_MLA_TRTLLM as TRTLLM
        hf = phi.hf_config
        self.world, self.rank = int(phi.tp["world"]), int(phi.tp.get("rank", 0))
        try:
            C, _ = derive_config(hf, repo=phi.model.get("repo"), revision=phi.model.get("revision"), world=self.world)
        except (KeyError, ValueError) as e:
            raise Unexpressible(f"config.json: {e}") from None
        self.tp = phi.target_profile()
        if C.get("FP8_BLOCK") and TG.registered_kernel(self.tp, "fp8_block_linear") is not None \
                and (layout := TG.fp8_weight_scale_layout(self.tp)) != "f32_blocks":
            C = {**C, "FP8_WEIGHT_SCALES": layout}
        self.C, self.device = C, self.tp.device_name
        self.indexers = frozenset(C.get("INDEXER_LAYERS") or ())
        facts = []
        if phi.execution == "compiled" and self.tp.compilation != "breakable":
            facts.append(f"a compiled execution by {self.tp.compilation!r} (vLLM serves glm_moe_dsa's eager kernels from breakable CUDA "
                         f"graphs, the target's compilation 'breakable')")
        self.capture_sizes, self.max_num_seqs = graph_capture_sizes(phi), (phi.engine or {}).get("max_num_seqs")
        if self.capture_sizes and type(self.max_num_seqs) is not int:
            facts.append(f"breakable CUDA graphs at engine arg max_num_seqs {self.max_num_seqs!r}, not a stated count (a uniform decode "
                         f"step replays a FULL graph up to it)")
        self.kernels = {launch: TG.registered_kernel(self.tp, launch) for launch in self.ROUTES}
        facts += [why for launch in self.ROUTES if launch not in self.SOMETIMES and (why := self.unrouted(launch))]
        if not self.device:
            facts.append("a target without a device name (vLLM keys its tuned fused-MoE tiles by it)")
        if self.tp.moe_backend != "triton":
            facts.append(f"moe_backend {self.tp.moe_backend!r} (the decoder writes the Triton experts, moe_backend 'triton')")
        if C["tie_word_embeddings"]:
            facts.append("tied embeddings")
        if C["ROPE_NEOX"] or not C["INDEX_ROPE_INTERLEAVE"]:
            facts.append("a NeoX-style RoPE (the DSA kernels rotate interleaved pairs)")
        if (C["N_GROUP"], C["TOPK_GROUP"], C["RENORMALIZE"], C["SCORING"], bool(C["GATE_IN_EXPERTS"])) != (1, 1, True, "sigmoid", True):
            facts.append(f"a router of {C['N_GROUP']} groups (top {C['TOPK_GROUP']}), renormalize {C['RENORMALIZE']}, {C['SCORING']} scores, "
                         f"gate in the experts {C['GATE_IN_EXPERTS']} (MoeRouterSigmoidBias: one group, renormalized, sigmoid, in the "
                         f"shared-expert forward)")
        if self.kernels["sparse_mla"] == "fa3" and (int(C["QK_ROPE"]), int(C["KV_LORA"])) not in FA3_SPARSE_GEOMETRY:
            facts.append(f"FA3's sparse MLA at rope {C['QK_ROPE']}, latent {C['KV_LORA']} ({sorted(FA3_SPARSE_GEOMETRY)})")
        if self.kernels["sparse_mla"] == "trtllm_gen" and (want := {k: TRTLLM[k] for k in ("NH", "DR", "DV")}) != \
                (got := {"NH": int(C["NH"]), "DR": int(C["QK_ROPE"]), "DV": int(C["KV_LORA"])}):
            facts.append(f"TRT-LLM-gen's sparse MLA at {got} heads a rank, rope and latent (SparseMlaTrtllm_v1 is written at {want})")
        if 0 not in self.indexers:
            facts.append("a first layer without an indexer (an IndexShare layer reads the top-k of the indexer layer before it)")
        try:
            dsa.check_row_statics(int(C["INDEX_HEAD_DIM"]), int(C["QK_ROPE"]))
            dsa.check_eps(float(C["INDEX_K_EPS"]))
            dsa.check_logit_statics(int(C["INDEX_HEADS"]), int(C["INDEX_HEAD_DIM"]))
            self.dot = TG.tensor_core_dot(self.tp)
        except (ValueError, TG.UnregisteredTarget) as e:
            facts.append(str(e))
        self.kv_layout = (phi.engine or {}).get("kv_cache_dtype")
        if self.kv_layout is not None:
            facts += self._kv_layout_facts()
        if facts:
            _refuse("; ".join(facts))
        env = phi.engine.get("env")   # the switches the engines run under; a φ that states none sets none
        self.settings = settings_of(bool(phi.engine.get("disable_custom_all_reduce")), env if env else {})
        self.long_rows = None if env is None or all(env.get(k) == v for k, v in DSA_TOPK_ENV.items()) else (
            f"a row past INDEX_TOPK ({int(C['INDEX_TOPK'])}) keys under an engine whose environment sets "
            f"{', '.join(f'{k}={env.get(k)!r}' for k in DSA_TOPK_ENV)}, not {DSA_TOPK_ENV} (the kernels' own order past INDEX_TOPK, "
            f"not the ascending row DsaButterflyRows reads; serve it under the DSA top-k plugin's canonical row)")
        ff = FF.facts_for(hf)
        self.model_class, self.NL = served_class(ff["vllm_class"]), int(C["NL"])
        self.nodes_per_row_layer = 26 + int(C["NH"]) + 4 * int(C["TOPK"])
        T, field = analytic.mla_weights_type(C), mla_weight_field(hf, C)
        self._leaves: list[tuple[str, Type, object]] = []

        def add(name: str, layer: int | None = None) -> None:
            path = field(name)
            if path is not None:
                self._leaves.append((name, _at(T, path), path[-1] if layer is None else (layer, path[-1])))
            elif MLA_SCALES.match(name):
                self._leaves.append((name, Value(32), None))

        add("model.embed_tokens.weight")
        for L in range(self.NL):
            for rest in ff["params"]["order"]:
                add(f"model.layers.{L}.{rest}", L)
        add("model.norm.weight")
        add("lm_head.weight")
        for L in range(self.NL):
            for rest in ff["params"]["buffers"]:
                add(f"model.layers.{L}.{rest}")

    def unrouted(self, launch: str) -> str | None:
        """None where the target's kernel for `launch` is one the forward writes Calls for (`ROUTES`), else why not, naming it."""
        got, kernels = self.kernels[launch], self.ROUTES[launch]
        if got in kernels:
            return None
        where = f"cc {self.tp.capability_str} ({self.device!r})"
        if got is None:
            return f"route {launch}: the target at {where} registers no kernel for it (GemmTarget.kernels)"
        return f"route {launch}: the target at {where} runs {got!r}, which the decoder writes no Call for (it writes {', '.join(kernels)})"

    def route(self, launch: str) -> str:
        """The kernel the target runs for `launch`, one the forward writes Calls for; `Unexpressible` naming the route where it is not."""
        if (why := self.unrouted(launch)) is not None:
            _refuse(why)
        return str(self.kernels[launch])

    def row(self, launch: str) -> Any:
        """The target's dispatch row for `launch`, the one `route` names."""
        from verity_vllm.dispatch import targets as TG
        self.route(launch)
        return TG.served_row(self.tp, launch)

    def _kv_layout_facts(self) -> list[str]:
        """What of an `fp8_ds_mla` cache (`phi.STATED_KV_LAYOUT`) the calls `_Model.attention` writes over it do not hold: its rows
        are the DsaLatentRowDsMla split of a latent of 512 and a rope of 64 (`DsaLatentRowDsMla_v1`, `Fp8DsMlaUpconvertRow_v1`), and
        FlashMLA's sparse fp8 kernel takes every sparse row of a step in one mixed batch below MIN_HEADS_FOR_BF16_PREFILL heads a
        rank, over whole BN-row blocks of INDEX_TOPK rows (`FlashMlaV32Decode_v1`)."""
        from verity_vllm.dispatch.dsa import MIN_HEADS_FOR_BF16_PREFILL, SPARSE_MLA_FLASHMLA
        C, G = self.C, SPARSE_MLA_FLASHMLA
        if self.kv_layout != "fp8_ds_mla":
            return [f"a KV cache in layout {self.kv_layout!r} (the decoder writes fp8_ds_mla's)"]
        facts = [why] if (why := self.unrouted("sparse_mla_fp8")) else []
        if (int(C["KV_LORA"]), int(C["QK_ROPE"])) != (G["DN"], G["DR"]):
            facts.append(f"an fp8_ds_mla cache at latent {C['KV_LORA']} and rope {C['QK_ROPE']} (its row is {G['DN']} e4m3, "
                         f"{G['DN'] // G['QT']} f32 scales and {G['DR']} bf16)")
        if int(C["NH"]) >= MIN_HEADS_FOR_BF16_PREFILL:
            facts.append(f"an fp8_ds_mla cache at {C['NH']} heads a rank (FlashMLA's mixed batch serves fewer than "
                         f"{MIN_HEADS_FOR_BF16_PREFILL}; from it on, prefills upconvert to bf16)")
        if int(C["INDEX_TOPK"]) % G["BN"]:
            facts.append(f"an fp8_ds_mla cache at INDEX_TOPK {C['INDEX_TOPK']} (FlashMLA reads whole {G['BN']}-row blocks)")
        return facts

    def leaves(self) -> list[tuple[str, Type]]:
        return [(name, t) for name, t, _ in self._leaves]

    def past_topk(self, keys: int) -> bool:
        """Whether a row of up to `keys` keys selects its top-k from its logits: a row past INDEX_TOPK."""
        return int(keys) > int(self.C["INDEX_TOPK"])

    def peer_shapes(self, r: int) -> list[tuple[int, int]]:
        """A pass of r rows: the embedding's all-reduce, each layer's attention and MLP all-reduces, the sampled row's logits gather."""
        H = int(self.C["H"])
        return [(r, H)] * (1 + 2 * self.NL) + [(1, int(self.C["V"]))]

    def edge_groups(self, keys: int) -> tuple[str, ...]:
        """The history groups of a request whose rows read up to `keys` keys that some row of it reads, which a Commit window's edge
        carries (`segment.edge_of`): the latent rows, and the indexer's keys and scales where a row reads past INDEX_TOPK (below, its
        top-k selection keeps every key and reads no logit: `past_topk`); over an fp8_ds_mla cache the latent rows are its cache
        rows' three parts (`prefix_params`)."""
        rows = ("prefix", "prefix_scale", "prefix_rope") if self.kv_layout is not None else ("prefix",)
        return (*rows, *(("prefix_ik", "prefix_iks") if self.past_topk(keys) else ()))

    def prefix_params(self, C: int) -> list[tuple[str, Type]]:
        """The Inputs a request's history of its first C positions opens with (`_Model.open_with`), as `vllm_dsa` keeps it: every
        layer's latent rows `prefix` (bf16 [NL, C, KV_LORA + QK_ROPE]: the normed kv_c, then the roped k_pe), and the indexer
        layers', in layer order, index-K slots `prefix_ik` (e4m3 [NI, C, INDEX_HEAD_DIM]) and their scales `prefix_iks` (f32 [NI, C]).
        Over an fp8_ds_mla cache every layer's latent rows are its cache rows' three parts: `prefix` the e4m3 NoPE bytes
        [NL, C, KV_LORA], `prefix_scale` their f32 scales [NL, C, KV_LORA / 128] and `prefix_rope` the bf16 k_pe [NL, C, QK_ROPE]."""
        NI, KVL, R = len(self.indexers), int(self.C["KV_LORA"]), int(self.C["QK_ROPE"])
        if self.kv_layout is not None:
            from verity_vllm.dispatch.dsa import SPARSE_MLA_FLASHMLA
            rows = [("prefix", _arr((self.NL, C, KVL), 8)), ("prefix_scale", _arr((self.NL, C, KVL // SPARSE_MLA_FLASHMLA["QT"]), 32)),
                    ("prefix_rope", _arr((self.NL, C, R), 16))]
        else:
            rows = [("prefix", _arr((self.NL, C, KVL + R), 16))]
        return [*rows, ("prefix_ik", _arr((NI, C, int(self.C["INDEX_HEAD_DIM"])), 8)), ("prefix_iks", _arr((NI, C), 32))]
