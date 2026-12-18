"""The wires of a step of the served engine `program.predict.served_needs.ServedNeeds` counts: every call of the step in the
order the fold names them (`observe.fold`), its site, and where each of its operands is read from, stated as a
`program.predict.wiring` wiring of segments and the step's parameters.

A step's wiring is fixed by its shape (`ServedWires.shape`): its launches, each request's kind (a decoding request's one
verified token and k drafts, or a prompt's rows), and which kinds of row it holds; its requests' positions, row counts and
kept rows are its parameters (`ServedWires.params`), so a step's wires do not grow with its rows.  A request's rows are one
or two runs, those of at most TOPK keys and those past it, each stated once as a loop over its rows (``each``); a row past
TOPK selects its keys at its class, its keys rounded up to a multiple of TOPK, its rows padded to the class unless they
fill it (``if``), and a row of at most TOPK keys takes them all; a prompt's first chunk alone in its step with no row past TOPK is a dense prefill, each row's ragged MHA over the
chunk's rows so far; a prompt's chunk whose logits exceed the indexer's buffer (`LOGITS_ELEMS`) is scored a group of rows
at a time, each group's logits ahead of its rows' top-k.  A launch past the fused all-reduce norm's reduces its pass's rows and adds and normalizes its
launch's apart; at one rank there is no collective, layer 0's input norm is fused into the embedding and each residual
norm adds and normalizes its launch's rows.  A segment is one section of the step, a decoder layer of the target, the target's embedding or
head, a draft pass: the layers of one kind are one segment, their weights and what they read of the layers before them its
arguments.

Every weight a call reads, the draft layer's included, is a registered field (`registered_weight_fields`).  A carried value
(``["h"]``) is read only where no call of the step wrote what it reads: the decoding requests' tokens the embedding looks up
and the tokens the draft layer's first pass embeds (the step before sampled them, or the engine's buffers hold them), the
drafts the acceptance verifies, the cache's rows of the keys before a request's first row of the step (the steps before
wrote them), and a launch's padding rows where the calls before them ran on the pass's rows alone (what the buffers held).
A call is named as the fold names it: with its row's position where its pattern attributes its rows or its rows are the
step's or its logits rows', and the draft layer's calls with their layer where the fold's hint carries it.  A step this
states no wires for has its reason (`ServedWires.refusal`).
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from verity.circuits.types import Array, RecordType, Type

from .served_needs import TOPK, Request, ServedNeeds, kernel_of
from .served_step import Shape, Step
from .wiring import named
from .wiring_emit import Emit

__all__ = ["ServedWires", "registered_weight_fields", "weight_fields", "weights_config"]

#: vLLM's VLLM_SPARSE_INDEXER_MAX_LOGITS_MB (512) in fp32 logits: a prompt's chunk of T keys scores at most this many over T of
#: its rows at a time, each such group's logits ahead of its rows' top-k
LOGITS_ELEMS = 512 * 2**20 // 4


def weight_fields(t: Type) -> dict[str, tuple[int, int]]:
    """Each leaf field of the registered weights' type ``t`` by its dotted path (``layers.3.w13``), with its first leaf and
    its leaves."""
    out: dict[str, tuple[int, int]] = {}

    def walk(t: Type, base: int, path: tuple[str, ...]) -> None:
        if isinstance(t, RecordType):
            for name, ft in t.fields:
                walk(ft, base, (*path, name))
                base += ft.leaves
        elif isinstance(t, Array) and isinstance(t.elem, RecordType):
            for i in range(t.n):
                walk(t.elem, base + i * t.elem.leaves, (*path, str(i)))
        else:
            out[".".join(path)] = (base, t.leaves)
    walk(t, 0, ())
    return out


def weights_config(hf_config: Mapping[str, Any], world: int, kv_cache_dtype: str, scale_layout: str) -> dict[str, Any]:
    """What `program.model.mla_weights_type` reads of a DSA checkpoint's configuration ``hf_config`` at one rank of ``world``:
    the rank's heads, expert and dense widths and vocabulary shard, its block-FP8 scales in ``scale_layout``, and the fp8
    cache's ``k_scale`` under ``kv_cache_dtype`` fp8."""
    c = hf_config
    if kv_cache_dtype not in ("auto", "fp8", "fp8_ds_mla"):
        raise ValueError(f"kv_cache_dtype={kv_cache_dtype!r}: only fp8 on an MLA family has a weights field")
    NL = int(c["num_hidden_layers"])
    q = c.get("quantization_config") or {}
    C: dict[str, Any] = {
        "H": int(c["hidden_size"]), "V": int(c["vocab_size"]) // world, "NL": NL, "FIRST_DENSE": int(c["first_k_dense_replace"]),
        "INDEXER_LAYERS": tuple(i for i, t in enumerate(tuple(c.get("indexer_types") or ())[:NL]) if t == "full"),
        "MAX_POS": int(c["max_position_embeddings"]), "NH": int(c["num_attention_heads"]) // world,
        "Q_LORA": int(c["q_lora_rank"]), "KV_LORA": int(c["kv_lora_rank"]), "QK_NOPE": int(c["qk_nope_head_dim"]),
        "QK_ROPE": int(c["qk_rope_head_dim"]), "V_HEAD": int(c["v_head_dim"]), "I_DENSE": int(c["intermediate_size"]) // world,
        "NUM_EXPERTS": int(c["n_routed_experts"]), "I": int(c["moe_intermediate_size"]) // world,
        "SHARED_EXPERTS": int(c["n_shared_experts"]), "INDEX_HEADS": int(c["index_n_heads"]), "INDEX_HEAD_DIM": int(c["index_head_dim"]),
        "KV_CACHE_FP8": kv_cache_dtype != "auto", "DRAFT_LAYER": int(c.get("num_nextn_predict_layers") or 0) == 1}
    if q.get("quant_method") == "fp8":
        C["FP8_BLOCK"] = int(q["weight_block_size"][0])
        if scale_layout != "f32_blocks":
            C["FP8_WEIGHT_SCALES"] = scale_layout
    return C


def registered_weight_fields(phi: Any, kv_cache_dtype: str) -> dict[str, tuple[int, int]]:
    """`weight_fields` of the weights φ registers at its rank (`program.model.mla_weights_type` over `weights_config`), its
    block-FP8 scales in the layout the target's ``fp8_block_linear`` kernel stores them in (``f32_blocks`` where it
    registers none)."""
    from verity_vllm.program.model import mla_weights_type
    tp = phi.target_profile()
    try:
        kernel_of(tp, "fp8_block_linear")
    except ValueError:
        layout = "f32_blocks"
    else:
        layout = tp.gemm_target().fp8_weight_scales
    return weight_fields(mla_weights_type(weights_config(phi.hf_config, int(phi.tp["world"]), kv_cache_dtype, layout)))


class ServedWires:
    """The wires of ``served``'s steps over the registered weights' fields ``fields`` (`weight_fields`)."""

    def __init__(self, served: ServedNeeds, fields: Mapping[str, tuple[int, int]]) -> None:
        self.s, self.f = served, fields
        self._wirings: dict[Shape, tuple[list, dict[str, list]]] = {}

    def refusal(self, requests: Sequence[Request], launch: int) -> str | None:
        """Why a step of ``requests`` at ``launch`` has no wires stated, or None."""
        from verity_vllm.definitions.registry import tp_allreduce as AR
        s = self.s
        if not requests:
            return "a step of no request"
        if any(r.drafts not in (0, s.k) or r.drafts and r.rows != s.k + 1 for r in requests):
            return "a request that is neither one verified token and its k drafts nor a prompt's rows"
        if any(r.drafts and r.kept is None for r in requests):
            return "a request whose kept rows the advice does not state (a finishing request's)"
        if any(not r.greedy for r in requests):
            return "a request that does not sample greedily"
        first = [max(r.start + 1, TOPK + 1) for r in requests if r.start + r.rows > TOPK][:1]
        if self.groups(requests) > 1:
            first = [requests[0].start + 1 + g * self.group_rows(requests[0]) for g in range(self.groups(requests))]
        later = [T for r in requests if (T := r.start + (r.kept if r.drafts and r.kept is not None else r.rows)) > TOPK][:1]
        if any(T % TOPK == 0 for T in first + later):
            return (f"a pass (or a group of rows its indexer scores at once) whose first row past {TOPK} keys fills its class, "
                    "before which the fold states the top-k's or the concentrator's padding row")
        if any(self.groups([r]) > 1 for r in requests) and (len(requests) > 1 or requests[0].start + 1 <= TOPK):
            return ("a prompt's chunk whose indexer scores its rows in groups, beside other requests or with rows of at most "
                    f"{TOPK} keys, whose wires are not stated")
        if self.dense(requests) and (len(requests) > 1 or requests[0].start):
            return "a dense prefill beside other requests or after its prompt's first chunk, whose wires are not stated"
        device = (s.tp.compute_capability, s.tp.num_sms)
        if s.launch(len(requests)) > AR.fused_max_tokens(s.H, s.world, device):
            return "a later draft pass's launch past the fused all-reduce norm's, whose wires are not stated"
        return None

    def dense(self, requests: Sequence[Request]) -> bool:
        """Whether a step's attention is a dense prefill's: it holds a prompt's chunk and no row past TOPK keys."""
        prefills = [r for r in requests if r.rows > self.s.k + 1]
        return bool(prefills) and max(r.start + r.rows for r in prefills) <= TOPK

    def group_rows(self, r: Request) -> int:
        """The rows of a prompt's chunk its indexer scores at a time: as many as fit `LOGITS_ELEMS` over its keys."""
        return LOGITS_ELEMS // (r.start + r.rows)

    def groups(self, requests: Sequence[Request]) -> int:
        """How many groups of rows a step's one prompt chunk's indexer scores one after another (1 for any other step)."""
        prefills = [r for r in requests if r.rows > self.s.k + 1]
        if len(prefills) != 1 or self.dense(requests):
            return 1
        return -(-prefills[0].rows // self.group_rows(prefills[0]))

    def shape(self, requests: Sequence[Request], launch: int) -> Shape:
        """A step's shape: its launches; each request whether it drafts, has keys before its rows, has rows of at most
        TOPK keys and rows past it, is one row, and the row its later draft passes continue from is past TOPK; and which of its launch, later launch and request count are its rows' or its logits
        rows' count (the fold names calls of that many rows with their positions)."""
        q, R = len(requests), sum(r.rows for r in requests)
        logits = sum(r.drafts + 1 for r in requests)
        later = self.s.launch(q)
        reqs = []
        for r in requests:
            cont = r.start + (r.kept if r.drafts else r.rows)
            reqs.append((bool(r.drafts), r.start > 0, r.start + 1 <= TOPK, r.start + r.rows > TOPK, r.rows == 1, cont > TOPK))
        return Shape(int(launch), later, tuple(reqs), (launch in (R, logits), later in (R, logits), q in (R, logits)),
                     self.dense(requests), self.groups(requests))

    def params(self, requests: Sequence[Request], launch: int) -> list[int]:
        """A step's parameters: its launch, its later passes' launch, the sparse MLA's CTAs a row of its first passes and of
        its later ones, then each request's start, rows and the rows its later passes continue past (its kept rows, a
        prompt's chunk its rows), and where its indexer scores its rows in groups, a group's rows (`group_rows`)."""
        from verity_vllm.definitions.registry.sparse_mla_trtllm import ctas_kv
        sms = int(self.s.tp.num_sms)
        out = [int(launch), self.s.launch(len(requests)),
               ctas_kv(sum(r.rows for r in requests), sms=sms, max_seq_len=TOPK, top_k=TOPK),
               ctas_kv(len(requests), sms=sms, max_seq_len=TOPK, top_k=TOPK)]
        for r in requests:
            assert r.kept is not None or not r.drafts
            out += [r.start, r.rows, int(r.kept) if r.drafts and r.kept is not None else r.rows]
        if self.groups(requests) > 1:
            out.append(self.group_rows(requests[0]))
        return out

    def wiring(self, requests: Sequence[Request], launch: int) -> tuple[list, dict[str, list]]:
        """The wiring of a step of ``requests`` at ``launch``, ``[segment, args]`` items, and its segments by name."""
        shape = self.shape(requests, launch)
        if shape not in self._wirings:
            e = Emit(self.s.world)
            Step(self.s, self.f, e, shape).build()
            e.section()
            segments: dict[str, list] = {}
            items = []
            for units, args in e.sections:
                name = named(units)
                segments.setdefault(name, units)
                items.append([name, args])
            self._wirings[shape] = (items, segments)
        return self._wirings[shape]
