"""A dense decoder's epoch compiles through the one compiler, to the Definitions the predicted Build's decoder writes
(`BUILD`, its calls at two layers)."""
import json
from collections import Counter

from verity_vllm.engine.profiles.dense_generic import HF_CONFIG_DIR
from verity_vllm.engine.profiles.model_description import MLP, Attention, Layer, MoE, SparseMLA, describe
from verity_vllm.program.predict.epoch_circuit import compile_records
from verity_vllm.program.predict.phi import Phi

LLAMA = json.loads((HF_CONFIG_DIR / "LLAMA32_1B.config.json").read_text())
GREEDY = {"temperature": 0.0}
ADVICE = [{"kind": "header", "schema": "verity-vllm/step-trace/v1", "config": {}},
          {"kind": "arrive", "request": "a", "before_step": 0, "prompt_len": 5, "sampling": GREEDY},
          {"kind": "boundary", "boundary": 0, "before_step": 0},
          {"kind": "step", "step": 0, "rows": [["a", 0, 5]], "emitted": {"a": 1}, "finished": {}},
          {"kind": "step", "step": 1, "rows": [["a", 5, 1]], "emitted": {"a": 1}, "finished": {}},
          {"kind": "step", "step": 2, "rows": [["a", 6, 1]], "emitted": {"a": 1}, "finished": {"a": {"reason": "length"}}},
          {"kind": "boundary", "boundary": 1, "before_step": 3},
          {"kind": "close", "before_step": 3}]
_DOT, _ATTN = "DOT=HopperBF16WgmmaDot16_v1", "NH=32,KVH=8,D=64,BN=128,DOT=HopperBF16WgmmaDot16_v1,INV=Fa2InvSum_v1,MASKED_FROM=0"
BUILD = Counter({**{f"Attention_v5{{T={T},{_ATTN}}}": 2 for T in range(1, 8)}, "Embedding_v1{V=128256,H=2048}": 7,
                 f"Gemm_v2{{K=2048,N=128256,{_DOT}}}": 3, **{f"Gemm_v2{{K={K},N={N},{_DOT}}}": 14
                                                             for K, N in ((2048, 16384), (2048, 2048), (2048, 3072), (8192, 2048))},
                 "RMSNormFusedCuda_v2{N=2048,EPS=1e-05}": 28, "RMSNormTriton_v1{N=2048,EPS=1e-05}": 7, "RoPE_v1{NHEADS=32,D=64}": 14,
                 "RoPE_v1{NHEADS=8,D=64}": 14, "SiluMul_v2{I=8192}": 14, "TokenSelect_v1{V=128256}": 3})


def _phi(layers: int) -> Phi:
    return Phi(model={"repo": "org/m", "revision": "r", "hf_config": LLAMA | {"num_hidden_layers": layers}},
               target={"card": "rtx-pro-6000-server"}, execution="bi-eager")


def _units(layers: int) -> Counter:
    records = list(compile_records(_phi(layers), ADVICE))
    assert not any("gap" in r for r in records if r["kind"] == "template")
    ids = {r["template"]: r["id"] for r in records if r["kind"] == "template"}
    units: Counter = Counter()
    for r in records:
        if r["kind"] == "step":
            for t, n, _ in r["units"]:
                units[ids[t]] += n
    return units


def test_dense_epoch_is_the_predicted_request():
    units = _units(2)
    assert units == BUILD
    assert set(_units(16)) == set(units)


def test_descriptions():
    d = describe(LLAMA)
    assert (d.H, d.V, d.NL, set(d.layers), d.draft) == (2048, 128256, 16, {Layer(Attention(32, 8, 64, 64), MLP(8192))}, ())
    g = describe(json.loads((HF_CONFIG_DIR / "GLM53.config.json").read_text()))
    assert all(isinstance(layer.attention, SparseMLA) and layer.attention.indexer.topk == 2048 for layer in g.layers)
    assert sum(layer.attention.indexer.own for layer in g.layers) == 21
    assert (g.first_moe, g.NL, len(g.draft), g.fp8_block) == (3, 78, 1, 128)
    assert isinstance(g.layers[-1].ffn, MoE) and g.layers[-1].ffn.E == 256
