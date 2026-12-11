"""The KV-writes probe's variants and its reading of the layers (`kv_writes`)."""
from __future__ import annotations

import kv_writes as K
import serve_tax as S


def test_each_variant_is_its_arm_with_the_fix_on_only_where_it_says_and_one_switch_besides():
    arms = {n: K.arm_of(v) for n, v in K.VARIANTS.items()}
    assert [n for n, a in arms.items() if S.KV_WRITES[0] in a.general] == ["fixed"]
    assert not arms["stock"].general and not arms["stock"].plugin
    served = arms["served"]
    assert S.replace(arms["fixed"], general=served.general) == served
    assert arms["full-decode-only"].args == (*served.args, *S.FULL_DECODE_ONLY)
    assert arms["no-breakable"].env == {**served.env, "VLLM_USE_BREAKABLE_CUDAGRAPH": "0"}
    assert arms["topk-only"].general == S.TOPK and arms["topk-only"].env == S.TOPK_ENV and not arms["topk-only"].plugin


def test_the_layers_are_read_by_kind_the_draft_layer_from_its_index():
    names = ["model.layers.0.self_attn.attn", "model.layers.0.self_attn.indexer.k_cache", "model.layers.78.self_attn.attn",
             "model.layers.78.self_attn.indexer.k_cache"]
    layers = [{"name": n, "rows": 4, "unwritten": 4 * (i % 2)} for i, n in enumerate(names)]
    assert {k: [x["name"] for x in v] for k, v in K.kinds(layers, 78).items()} == {
        "mla": names[:1], "indexer": names[1:2], "draft": names[2:]}
    assert set(K.kinds(layers, None)) == {"mla", "indexer"}
