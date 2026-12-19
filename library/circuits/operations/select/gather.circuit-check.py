"""circuit-check's bindings of `operations.select.gather`, at small statics of each network, word width and pad."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.select import gather as G

    return [
        bind(G.GatherRows, T=9, N=9, K=8, W=3, E=16, NETWORK="butterfly"),
        bind(G.GatherRows, T=20, N=20, K=16, W=1, E=32, NETWORK="butterfly"),
        bind(G.GatherRows, T=9, N=16, K=8, W=4, E=8, NETWORK="butterfly"),
        bind(G.GatherRows, T=9, N=9, K=8, W=3, E=16, NETWORK="waksman"),
        bind(G.GatherRows, T=7, N=7, K=5, W=4, E=8, NETWORK="waksman"),
        bind(G.GatherRows, T=6, N=6, K=3, W=2, E=16, NETWORK="waksman"),
        bind(G.GatherSwitch, W=576, E=16, TWO=True),
        bind(G.GatherSwitch, W=576, E=8, TWO=True),
        bind(G.GatherSettings, N=9, K=8),
        bind(G.GatherSettings, N=20, K=16),
        bind(G.GatherSettings, N=33, K=8),
    ]
