"""circuit-check's bindings of `operations.attention.indexer`, at the smallest statics that run each routine."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.attention import indexer as I

    return [
        bind(I.IndexerKey, D=32, R=16, EPS=1e-6),
        bind(I.IndexerQuery, H=2, D=32, R=16, ROUTINE="triton"),
        bind(I.IndexerQuery, H=2, D=32, R=16, ROUTINE="cutedsl"),
        bind(I.MqaLogits, N=2, H=16, D=32, ARCHITECTURE="hopper"),
        bind(I.MqaLogits, N=2, H=8, D=32, ARCHITECTURE="blackwell"),
        bind(I.LatentRow, KVL=256, R=8, EPS=1e-5, FORMAT="bf16", TILE=None),
        bind(I.LatentRow, KVL=256, R=8, EPS=1e-5, FORMAT="e4m3", TILE=None),
        bind(I.LatentRow, KVL=256, R=8, EPS=1e-5, FORMAT="e4m3_tiles", TILE=64),
        bind(I.MlaQuery, H=2, NOPE=64, R=8, SCALE=0.5),
    ]
