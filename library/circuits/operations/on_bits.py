"""The Boolean version of each word primitive that keeps an id of its own, by that id: the new library's Boolean Definition
of the same gates, for `verity.circuits.ops.boolean.versions.catalog_loader`."""
from __future__ import annotations

import re

from verity.circuits.defs import bind

__all__ = ["families"]


def _links() -> dict:
    from operations.activation.gated import GatedActivationElement
    from operations.attention.flash import FlashAttentionInverse
    from operations.linear import matmul, matmul_routine_words, ncp_words
    from operations.math import primitives
    from operations.math.libdevice import TanhF32
    from operations.position.rope import RotaryEmbeddingElement
    from operations.sample.nucleus import SampleNucleusKeepCount
    from operations.sample.nucleus_words import KeepCount
    from operations.sample.random import PhiloxLane, PhiloxStreamKey

    def activation(name: str, routine: str, gated: bool = True):
        return bind(GatedActivationElement, activation=name, routine=routine, gated=gated)

    lane = bind(PhiloxLane, distribution="gumbel")
    return {**primitives.ON_BITS, **ncp_words.ON_BITS,
            "SiluMulBf16_v1": activation("silu", "correctly_rounded"), "SiluMulBf16_v2": activation("silu", "cuda_expf"),
            "GeluTanhMulBf16_v1": activation("gelu_tanh", "cuda"), "GeluErfBf16_v1": activation("gelu_erf", "cuda", False),
            "TanhF32Rn_v1": bind(TanhF32, routine="correctly_rounded"),
            "RopeOut_v1": bind(RotaryEmbeddingElement, half="first"), "RopeOutAdd_v1": bind(RotaryEmbeddingElement, half="second"),
            "Fa3InvSum_v1": FlashAttentionInverse, "TopPNumkeep_v1": bind(SampleNucleusKeepCount),
            KeepCount.id: bind(SampleNucleusKeepCount),
            matmul_routine_words.HopperTf32WgmmaDot8.id: matmul.HopperTf32WgmmaDot8,
            "GumbelStreamKey_v1": bind(PhiloxStreamKey), "GumbelNoiseLane_v1": lane, "GumbelNoiseLane_v2": lane}


def _gather(m: re.Match):
    from operations.select.gather import Gather

    return bind(Gather, rows=int(m[2]), format=m[1].lower())


def _bit_at(m: re.Match):
    from operations.select.gather_words import bit_at_on_bits

    return bit_at_on_bits(int(m[1]))


def _keep_word(m: re.Match):
    from operations.sample.stochastic_words import topp_mask_word_on_bits

    return topp_mask_word_on_bits(int(m[1]))


def _matmul(m: re.Match):
    from operations.linear.matmul_routine_words import on_bits

    return on_bits(m[0])


def _flash_training(m: re.Match):
    from operations.attention import flash_backward_words, flash_training_words

    module = flash_backward_words if m[1].startswith("FlashTrainingBackward") else flash_training_words
    return module.on_bits(m[1], {k: int(v) for k, v in (pair.split("=") for pair in m[2].split(","))})


def families() -> tuple:
    """(word id pattern, its Boolean version's maker) for `catalog_loader`."""
    links = _links()
    return ((re.compile("^(?:%s)$" % "|".join(map(re.escape, links))), lambda m: links[m[0]]),
            (re.compile(r"^Gather(Bf16|F32|E4m3|I32)x(\d+)_v1$"), _gather), (re.compile(r"^BitAtx(\d+)_v1$"), _bit_at),
            (re.compile(r"^TopPMaskWordx(\d+)_v1$"), _keep_word), (re.compile(r"^MatmulWords_v1\{.*\}$"), _matmul),
            (re.compile(r"^(FlashTraining\w+)_v1\{([A-Z]+=\d+(?:,[A-Z]+=\d+)*)\}$"), _flash_training))
