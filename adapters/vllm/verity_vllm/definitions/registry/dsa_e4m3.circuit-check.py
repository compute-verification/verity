"""circuit-check's bindings of `verity_vllm.definitions.registry.dsa_e4m3`'s Definitions, in `circuit_check.targets`' forms
(`circuit_check.sidecars`)."""
from __future__ import annotations

from typing import Any, Callable


def _model_roots() -> list[tuple[str, Callable[[], Any]]]:
    """Each Definition at GLM-5.3's served statics (scales 1.0) and the latent row and MQA query at a small width and a scale
    that is not 1."""
    from verity.circuits.defs import bind

    from verity_vllm.definitions.registry import dsa_e4m3 as X

    return [
        ("DsaLatentRowE4m3_v1/glm53", lambda: bind(X.DsaLatentRowE4m3, KVL=512, R=64, EPS=1e-5, SCALE=1.0)),
        ("DsaLatentRowE4m3_v1/small", lambda: bind(X.DsaLatentRowE4m3, KVL=256, R=8, EPS=1e-5, SCALE=0.5)),
        ("DsaMqaQCuteDslHead_v1/glm53", lambda: bind(X.DsaMqaQCuteDslHead, NOPE=512, R=64, SCALE=1.0)),
        ("DsaMqaQCuteDslHead_v1/small", lambda: bind(X.DsaMqaQCuteDslHead, NOPE=64, R=8, SCALE=0.5)),
        ("DsaMqaQCuteDsl_v1/glm53", lambda: bind(X.DsaMqaQCuteDsl, NH=8, NOPE=512, R=64, SCALE=1.0)),
        ("DsaIndexerQCuteDslHead_v1/glm53", lambda: bind(X.DsaIndexerQCuteDslHead, D=128, ROPE=64, NH=32)),
        ("DsaIndexerQCuteDsl_v1/glm53", lambda: bind(X.DsaIndexerQCuteDsl, H=32, D=128, ROPE=64)),
    ]
