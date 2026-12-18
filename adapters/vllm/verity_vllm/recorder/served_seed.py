"""The served seed rule's two public values: the default seed of a greedy request that sends none (`DEFAULT_SEED`), and the
seed of a stochastic one that sends none (`derived`), a hash of its window's verifier coin and its certified id, the body's
``user``. The compiler's seed rule (`compiler.seed_rule`) computes `derived` in gates, and `compiler.phi` refuses a window
served under any other default.

Stdlib only.
"""
from __future__ import annotations

import hashlib

__all__ = ["DEFAULT_SEED", "DERIVED", "derived"]

#: The public default seed: the first 63 bits of SHA-512 over its name, so nobody chose its value.
DEFAULT_SEED = int.from_bytes(hashlib.sha512(b"verity-vllm/served-default-seed/v1").digest()[:8], "big") >> 1
#: `derived`'s domain
DERIVED = b"verity-vllm/served-seed/derived/v1"


def derived(coin: bytes, request_id: str) -> int:
    """The seed of a request that sends none, in a window whose verifier coin is ``coin``: the first 63 bits of SHA-512 over
    `DERIVED`, the coin and the request's certified id, each length-prefixed (u32be), so nobody serving it chose its value."""
    if type(coin) is not bytes or not coin:
        raise ValueError(f"a window's verifier coin is non-empty bytes, not {coin!r}")
    if type(request_id) is not str:
        raise ValueError(f"a request's id is a string, not {request_id!r}")
    rid = request_id.encode()
    data = DERIVED + len(coin).to_bytes(4, "big") + coin + len(rid).to_bytes(4, "big") + rid
    return int.from_bytes(hashlib.sha512(data).digest()[:8], "big") >> 1

