"""`predict.served_wires.registered_weight_fields`: the registered weights' fields and offsets are the fold's
(`observe.fold.fold.weights_type_of` over `profiles.generic.build_profile`) for GLM-5.3 at eight ranks and for its one-card
stand-in, on the B300 (block-FP8 scales in ue8m0 rows) and the H100 (f32 blocks)."""
from __future__ import annotations

import json

import pytest

from verity_vllm.engine.profiles import stand_in
from verity_vllm.engine.profiles.dense_generic import HF_CONFIG_DIR
from verity_vllm.program.predict.phi import Phi
from verity_vllm.program.predict.served_wires import registered_weight_fields, weight_fields

fold = pytest.importorskip("verity_vllm.observe.fold.fold")
generic = pytest.importorskip("verity_vllm.observe.fold.profiles.generic")

FULL = json.loads((HF_CONFIG_DIR / "GLM53.config.json").read_text())


def _folds(phi: Phi) -> dict[str, tuple[int, int]]:
    profile = generic.build_profile("GLM53", int(phi.tp["world"]), hf_config=phi.hf_config, repo=phi.model["repo"],
                                    revision=phi.model["revision"], kv_cache_dtype="fp8")
    config = dict(profile.config or {})
    layout = fold._targets().fp8_weight_scale_layout(phi.target_profile())
    if config.get("FP8_BLOCK") and layout != "f32_blocks":
        config["FP8_WEIGHT_SCALES"] = layout
    return weight_fields(fold.weights_type_of(profile, config))


@pytest.mark.parametrize(("hf_config", "world", "rank", "card"), [
    (FULL, 8, 0, "b300-sxm-270gb"), (FULL, 8, 5, "b300-sxm-270gb"), (FULL, 8, 0, "h100-sxm-80gb"),
    (stand_in.cut(FULL, layers=7, experts=16, heads=8), 1, 0, "b300-sxm-270gb")])
def test_the_registered_weights_are_the_folds(hf_config, world, rank, card):
    phi = Phi(model={"repo": "zai-org/GLM-5.1-FP8", "revision": "r", "hf_config": hf_config}, target={"card": card},
              tp={"world": world, "rank": rank}, execution="eager")
    assert list(registered_weight_fields(phi, "fp8").items()) == list(_folds(phi).items())
