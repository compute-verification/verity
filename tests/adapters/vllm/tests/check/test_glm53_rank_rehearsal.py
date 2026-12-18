"""A GLM-5.3 tensor-parallel rank's two-layer capture log in the served shape (rank 0 of 8, cc 9.0, the fused norm/RoPE Triton
launch and the CUDA norms carrying no module, FlashInfer's fused all-reduce norm, the MLA absorb `bmm` over the strided W_UV view),
for the fold tests that read it."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

from tests.observe.test_fold_glm53_defaults import (
    BMM_OUT_SCHEMA,
    CUDA,
    FAR_SCHEMA,
    H200,
    view,
)
from verity_vllm.observe.events import (
    DispatchEnter,
    DispatchExit,
    Root,
    RunHeader,
    StepEnd,
    StepStart,
    StorageAlloc,
    TritonLaunch,
    ViewDesc,
)
from verity_vllm.observe.fold.patterns import dsa as DSA

CFG = json.loads((Path(__file__).parent / "fixtures" / "glm_moe_dsa" / "config.json").read_text())
LAYERS, PROMPT = (0, 1), [5, 7]
M = len(PROMPT)
#: the absorb reads 64 latent rows of W_UV: 8 x 256 x 64 = 131,072 unit runs, past compact.HASH_RLE_RUNS
KUV = 64
SIZE = {"bfloat16": 2, "float32": 4, "int32": 4, "int64": 8, "uint8": 1}
RMS_SCHEMA = "_C::rms_norm(Tensor($0! -> ) result, Tensor input, Tensor? weight, float epsilon) -> ()"
ADD_SCHEMA = "_C::fused_add_rms_norm(Tensor($0! -> ) input, Tensor($1! -> ) residual, Tensor? weight, float epsilon) -> ()"
NORM_ROPE_PINS = {"Q_DIM": 2048, "Q_BLOCK_SIZE": 2048, "KV_DIM": 512, "KPE_HALF_ROT_DIM": 32, "MLA_CACHE_BLOCK_SIZE": 64,
                  "MLA_CACHE_FP8": False, "MLA_CACHE_DS_MLA": False, "MLA_NUM_TILES": 1, "MLA_TILE_DIM": 1, "TOPK": 2048,
                  "TOPK_BLOCK_SIZE": 1024, "INDEX_ROPE_INTERLEAVE": True, "HAS_INDEXER": True, "INDEX_K_DIM": 128,
                  "INDEX_K_BLOCK_SIZE": 128, "INDEX_K_HALF_ROT_DIM": 32}


def _log(profile, crossed: bool = False) -> list:
    """One prefill step of rank 0: embedding, then per layer the input norm, the fused norm/RoPE launch (q_a / kv_a norms, k_pe, index-K)
    and the W_UV absorb, then the post-attention norm; the residual norms alternate between FlashInfer's fused all-reduce (module = the
    decoder layer) and the moduleless CUDA fused add.  `crossed`: layer 1's absorb reads layer 0's W_UV."""
    C = profile.config
    H, VS, EPS = C["H"], C["V"], C["EPS"]
    ids_ = itertools.count(1)
    ev = [RunHeader("verity-capture/log/v1", "2026-10-16T00:00:00Z", "glm53-rank-rehearsal",
                    {"gpu": {"name": "NVIDIA H200", "compute_capability": [9, 0], "multi_processor_count": 132,
                             "tuned_gemm_arch_family": "hopper"}, "backends": {}, "target": H200.to_json()},
                    {"repo": "zai-org/GLM-5.3-FP8", "config": {}},
                    {"requests": [{"request_id": "r0", "prompt_token_ids": PROMPT, "max_tokens": 1}], "sampling": {"temperature": 0.0}},
                    notes={"tp2": {"rank": 0, "world_size": 8}})]

    def alloc(shape, dtype="bfloat16", origin="op", nbytes=None):
        v = view(next(ids_), shape, dtype)
        ev.append(StorageAlloc(v.alloc, 0x100000 * v.alloc, nbytes or v.numel * SIZE[dtype], CUDA, 0, origin))
        return v

    def root(name, shape, dtype="bfloat16"):
        v = alloc(shape, dtype, "param")
        ev.append(Root(v, "weight", name))
        return v

    embed = root("model.embed_tokens.weight", (VS, H))
    cs = root("model.layers.0.self_attn.rotary_emb.cos_sin_cache", (C["MAX_POS"], 64))
    W = {}
    for i in LAYERS:
        p = f"model.layers.{i}"
        W[i] = {"ln1": root(f"{p}.input_layernorm.weight", (H,)), "ln2": root(f"{p}.post_attention_layernorm.weight", (H,)),
                "q_a": root(f"{p}.self_attn.q_a_layernorm.weight", (2048,)), "kv_a": root(f"{p}.self_attn.kv_a_layernorm.weight", (512,)),
                "k_w": root(f"{p}.self_attn.indexer.k_norm.weight", (128,), "float32"),
                "k_b": root(f"{p}.self_attn.indexer.k_norm.bias", (128,), "float32")}
        kv_b = alloc((512, 8 * 448), origin="param")
        W[i]["w_uv"] = view(kv_b.alloc, (8, 512, 256), strides=(448, 3584, 1), offset=192)
        ev += [Root(view(kv_b.alloc, (8, 192, 512), strides=(448, 1, 3584)), "weight", f"{p}.self_attn.W_UK_T"),
               Root(W[i]["w_uv"], "weight", f"{p}.self_attn.W_UV")]
    norm = root("model.norm.weight", (H,))
    ids, pos, topk = alloc((M,), "int32"), alloc((M,), "int64"), alloc((16, 2048), "int32")
    caches = {}
    for i in LAYERS:
        ic = alloc((2, 64, 132), "uint8")
        caches[i] = (alloc((2, 64, 576)), ic, view(ic.alloc, (2, 64, 33), "float32"))
    ev.append(StepStart(0, [("r0", t) for t in range(M)], PROMPT, list(range(M)), {"r0": M}, {"r0": 0}, {"r0": [0]}, 64, list(range(M)),
                        [("r0", M - 1)], [M - 1], 1, M, M, ids, pos, "prefill"))
    ev.append(Root(ids, "prompt_token", "prompt[r0]", PROMPT))
    eid = itertools.count(100)

    def dispatch(op, schema, args, kwargs=None, module=""):
        k = next(eid)
        ev.extend([DispatchEnter(k, None, 0, "forward", op, schema, list(args), kwargs or {}, 7, module), DispatchExit(k, None)])

    def residual_norm(site, x, res, w, i):
        if site % 2:
            h = alloc((M, H))
            dispatch("vllm.flashinfer_trtllm_fused_allreduce_norm.default", FAR_SCHEMA, [x, res, w, EPS, 8, True, True, 42, 1, h],
                     module=f"model.layers.{i}")
            return h, x
        dispatch("_C.fused_add_rms_norm.default", ADD_SCHEMA, [x, res, w, EPS])
        return x, res

    def attention(i, x):
        lat, ikc, isc = caches[i]
        col = lambda lo, w: ViewDesc(x.alloc, x.offset + lo, (M, w), (H, 1), "bfloat16", CUDA)  # noqa: E731
        qo = alloc((M, 2048))
        args = {"pos_ptr": pos, "q_c_ptr": col(0, 2048), "q_c_out_ptr": qo, "q_rms_norm_w_ptr": W[i]["q_a"], "q_rms_eps": 1e-6,
                "kv_ptr": col(2048, 512), "kv_rms_norm_w_ptr": W[i]["kv_a"], "kv_rms_eps": 1e-6, "kpe_ptr": col(2560, 64),
                "kpe_rope_cos_sin_cache_ptr": cs, "mla_cache_ptr": lat, "index_k_ptr": col(2624, 128),
                "index_k_layer_norm_w_ptr": W[i]["k_w"], "index_k_layer_norm_bias_ptr": W[i]["k_b"], "index_k_layer_norm_eps": 1e-6,
                "index_k_rope_cos_sin_cache_ptr": cs, "indexer_cache_ptr": ikc, "indexer_cache_scale_ptr": isc,
                "indexer_cache_block_size": 64, "indexer_cache_stride": 132, "topk_indices_ptr": topk}
        ev.append(TritonLaunch(next(eid), None, 0, "forward", f"vllm.v1.attention.ops.glm.{DSA.NORM_KERNEL}", DSA.NORM_SRC_SHA,
                               {**args, **NORM_ROPE_PINS}, NORM_ROPE_PINS, [M, 1, 1], 4, 3, 7, None))
        w = W[0 if crossed else i]["w_uv"]
        dispatch("aten.bmm.out", BMM_OUT_SCHEMA, [ViewDesc(qo.alloc, 0, (8, M, KUV), (64, 2048, 1), "bfloat16", CUDA),
                                                  ViewDesc(w.alloc, w.offset, (8, KUV, 256), w.strides, "bfloat16", CUDA)],
                 kwargs={"out": ViewDesc(alloc((M, 8 * 256)).alloc, 0, (8, M, 256), (256, 2048, 1), "bfloat16", CUDA)})

    emb, x = alloc((M, H)), alloc((M, H))
    dispatch("_C.vocab_parallel_embedding.default", "_C.vocab_parallel_embedding(...)", [emb, ids, embed, 0, VS, 0, VS, VS],
             module="model.embed_tokens")
    dispatch("_C.rms_norm.default", RMS_SCHEMA, [x, emb, W[0]["ln1"], EPS])
    res, site = emb, 1
    for i in LAYERS:
        if i:
            x, res = residual_norm(site, x, res, W[i]["ln1"], i)
            site += 1
        attention(i, x)
        x, res = residual_norm(site, x, res, W[i]["ln2"], i)
        site += 1
    dispatch("_C.rms_norm.default", RMS_SCHEMA, [alloc((M, H)), x, norm, EPS])
    ev.append(StepEnd(0))
    return ev
