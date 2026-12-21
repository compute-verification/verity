"""The recorder and offline verifier share a little-endian pair format."""
import struct

import numpy as np
import pytest

from verity_vllm.store import emitted_pairs


@pytest.mark.parametrize("tokens", [[], [0], [154879], [0, 1, 2, 3, 4, 5], [2**32 - 1], list(range(256))])
def test_emissions_match_word_layout_for_one_pass_inputs(tokens):
    step = 2**32 - 1
    expected = np.array([(step, t) for t in tokens], dtype="<u4").tobytes()
    assert emitted_pairs(step, iter(tokens)) == expected
    assert emitted_pairs(step, np.array(tokens, dtype="<u4")) == expected
    assert list(struct.iter_unpack("<II", expected)) == [(step, t) for t in tokens]


@pytest.mark.parametrize("step, token", [(-1, 0), (0, -1), (2**32, 0), (0, 2**32)])
def test_emissions_never_wrap_an_invalid_word(step, token):
    with pytest.raises(struct.error):
        emitted_pairs(step, [token])
