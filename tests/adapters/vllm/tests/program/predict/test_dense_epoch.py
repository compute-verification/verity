"""A dense decoder's epoch compiles through the one compiler, to the Definitions the predicted Build's decoder writes."""
import json
from collections import Counter

from verity_vllm.engine.profiles.dense_generic import HF_CONFIG_DIR
from verity_vllm.engine.profiles.model_description import Attention, SparseMLA, describe
from verity_vllm.program.predict.build import build_program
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
    """Also catches a per-row static (attention's tile and mask) that differs from the Build's; the oracle takes ~20 s."""
    units = _units(2)
    oracle = build_program(_phi(2), "request", LP=5, T=2, finish=lambda body, net, params: (body, None), with_desc=False)
    assert units == Counter(n.fn.id for n in oracle.program.fn.body.nodes if n.form == "call")
    assert set(_units(16)) == set(units)


def test_descriptions():
    d = describe(LLAMA)
    assert (d.H, d.V, d.NL, d.attention, d.mlp.width, d.moe) == (2048, 128256, 16, Attention(32, 8, 64), 8192, None)
    g = describe(json.loads((HF_CONFIG_DIR / "GLM53.config.json").read_text()))
    assert isinstance(g.attention, SparseMLA) and g.attention.indexer.topk == 2048 and len(g.attention.indexer.layers) == 21
    assert (g.first_moe, g.NL, g.moe.E, g.draft_layers, g.fp8_block) == (3, 78, 256, 1, 128)
