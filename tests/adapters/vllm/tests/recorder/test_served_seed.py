"""`recorder.served_seed`: the public default seed is the hash of its name, and a derived seed is the hash of its domain, its
window's coin and its certified id, each length-prefixed."""
from __future__ import annotations

import hashlib

import pytest

from verity_vllm.recorder import served_seed


def test_the_default_is_the_hash_of_its_name():
    want = int.from_bytes(hashlib.sha512(b"verity-vllm/served-default-seed/v1").digest()[:8], "big") >> 1
    assert want == served_seed.DEFAULT_SEED and 0 <= want < 1 << 63


def test_a_derived_seed_is_the_hash_of_its_domain_the_coin_and_the_id_each_length_prefixed():
    coin = bytes(range(64))
    data = served_seed.DERIVED + (64).to_bytes(4, "big") + coin + (2).to_bytes(4, "big") + b"q1"
    want = int.from_bytes(hashlib.sha512(data).digest()[:8], "big") >> 1
    assert served_seed.derived(coin, "q1") == want and 0 <= want < 1 << 63 and want != served_seed.DEFAULT_SEED
    assert served_seed.derived(coin + b"q", "1") != served_seed.derived(coin, "q1")
    for bad in (b"", "coin", None):
        with pytest.raises(ValueError, match="a window's verifier coin is non-empty bytes"):
            served_seed.derived(bad, "q1")
    with pytest.raises(ValueError, match="a request's id is a string"):
        served_seed.derived(coin, 1)
