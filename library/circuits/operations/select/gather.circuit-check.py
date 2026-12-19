"""circuit-check's bindings of `operations.select.gather`, at small statics of each network, word width and pad, and the
one-word gather of each format, past 1024 words once."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.select import gather as G

    return [
        bind(G.GatherRows, rows=9, size=9, k=8, width=3, word_bits=16, network="butterfly"),
        bind(G.GatherRows, rows=20, size=20, k=16, width=1, word_bits=32, network="butterfly"),
        bind(G.GatherRows, rows=9, size=16, k=8, width=4, word_bits=8, network="butterfly"),
        bind(G.GatherRows, rows=9, size=9, k=8, width=3, word_bits=16, network="waksman"),
        bind(G.GatherRows, rows=7, size=7, k=5, width=4, word_bits=8, network="waksman"),
        bind(G.GatherRows, rows=6, size=6, k=3, width=2, word_bits=16, network="waksman"),
        bind(G.GatherSwitch, width=576, word_bits=16, swap=True),
        bind(G.GatherSwitch, width=576, word_bits=8, swap=True),
        bind(G.GatherSettings, size=9, k=8),
        bind(G.GatherSettings, size=20, k=16),
        bind(G.GatherSettings, size=33, k=8),
        *[bind(G.Gather, rows=7, format=f) for f in ("bf16", "f32", "e4m3", "i32")],
        bind(G.Gather, rows=1100, format="f32"),
    ]
