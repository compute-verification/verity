"""`embedding.FusedEmbedNorm`: vLLM's gather of the whole table on a rank with the first layer's RMSNorm is the step's embedding
and one `TritonBlockRMSNorm_v1` a token at the launch's BLOCK and warps; without ``HAS_NORM`` the embedding alone; another source
or a launch off its table is refused."""
from __future__ import annotations

import pytest

from tests.observe.test_fold_glm53_dsa_launches import _ctx, view
from verity_vllm.observe.events import TritonLaunch
from verity_vllm.observe.fold.patterns.embedding import (
    EMBED_NORM_SRC_SHA,
    FusedEmbedNorm,
)
from verity_vllm.observe.fold.resolver import (
    Compute,
    Group,
    PerRow,
    Shared,
    Unsupported,
    spec_label,
)
from verity_vllm.observe.fold.tree import build_trees

FN = "vllm.model_executor.layers.fused_embed_norm._fused_embed_norm_kernel"


def _launch(rows=2, has_norm=True, src=EMBED_NORM_SRC_SHA, **args):
    bound = {"ids_ptr": view(1, (rows,), "int64"), "table_ptr": view(2, (1000, 6144), "bfloat16"), "table_stride_0": 6144,
             "out_ptr": view(3, (rows, 6144), "bfloat16"), "normed_ptr": view(4, (rows, 6144), "bfloat16"),
             "chain_w_ptr": view(5, (6144,), "bfloat16"), "eps": 1e-5, **args}
    consts = {"H": 6144, "BLOCK": 8192, "HAS_NORM": has_norm}
    launch = TritonLaunch(9, None, 0, "forward", FN, src, {**bound, **consts}, consts, [rows], 16, 3, 7, "model")
    return build_trees([launch])[0][0]


def test_the_fused_gather_is_the_embedding_then_one_block_rmsnorm_a_token_at_the_launchs_block_and_warps():
    ctx = _ctx([("a", [0, 1])])
    r = FusedEmbedNorm().match(_launch(), ctx)
    assert isinstance(r, Group) and r.consumed == (9,)
    gather, norm = r.parts
    assert [spec_label(p.spec) for p in r.parts] == ["Embedding_v1{V=1000,H=6144}", "TritonBlockRMSNorm_v1{N=6144,BLOCK=8192,WARPS=16,EPS=1e-05}"]
    assert gather.operands == (PerRow(view(1, (2,), "int64")), Shared(view(2, (1000, 6144), "bfloat16")))
    assert isinstance(norm, Compute) and norm.operands == (PerRow(view(3, (2, 6144), "bfloat16")), Shared(view(5, (6144,), "bfloat16")))
    assert norm.outputs == (PerRow(view(4, (2, 6144), "bfloat16")),)
    alone = FusedEmbedNorm().match(_launch(has_norm=False), ctx)
    assert isinstance(alone, Compute) and spec_label(alone.spec) == "Embedding_v1{V=1000,H=6144}"


@pytest.mark.parametrize("kw,reason", [
    ({"src": "0" * 64}, "fused embed/norm source differs from vLLM d9105ea80's"),
    ({"table_stride_0": 8192}, "fused embed/norm launch differs from its [M,H] gather of the table"),
    ({"eps": None}, "fused embed/norm's norm is not a bf16 [M,H] row under a bf16 [H] weight and a static eps"),
], ids=["source", "stride", "eps"])
def test_a_fused_gather_off_its_source_or_table_is_refused(kw, reason):
    off = FusedEmbedNorm().match(_launch(**kw), _ctx([("a", [0, 1])]))
    assert isinstance(off, Unsupported) and off.reason == reason
