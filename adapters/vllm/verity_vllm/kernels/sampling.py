"""The samplers: greedy sampling and the selection of a draft pass's tokens, one token a row of logits."""

from __future__ import annotations

from dataclasses import dataclass

from ..configuration import Configuration
from ..model.describe import Model
from ..model.weights import ceil_div
from op_circuits.registry import b1, spec

from .kernel import Call, Entry, Launch, Rows, Invocation, Signature, Wired, tokens
from .single_launch import operand

REJECTION = "vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils."
VOCAB_BLOCK, RESAMPLE_BLOCK = 8192, 1024
"""The rejection sampler's vocabulary blocks: its local statistics' and its resampling's."""


@dataclass(frozen=True, kw_only=True)
class Verify:
    """vLLM's rejection sampler, the target's sampler in a step that verifies drafts: its statistics, rejection,
    resampling, insertion and count launches. Each request's argmax over its logits rows, and for a request that
    verifies drafts the greedy acceptance of its drafts against them, are the rejection launch's calls."""

    def launches(self, invocation: Invocation, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        logits, requests = tokens(invocation), len(invocation.spans)
        calls: list[Call] = []
        row = 0
        for s in invocation.spans:
            every = range(row, row + s.length)
            calls.append(Call(definition=b1.TokenSelect, statics={"V": model.vocab},
                              inputs={"logits": operand("target_logits", "logits")}, outputs={"token": operand("sampled", "tokens")},
                              rows=every))
            if s.length > 1:
                calls.append(Call(definition=spec.Accept, statics={"K": s.length - 1},
                                  inputs={"cand": operand("draft_sampled", "drafts"),
                                          "argmax": Wired(launch=1, calls=(len(calls) - 1,), port="token")},
                                  outputs={"verdict": operand("sampled", "verdict", Rows.WHOLE),
                                           "accepted": operand("num_sampled", "accepted", Rows.WHOLE),
                                           "appended": operand("sampled", "appended", Rows.WHOLE)},
                                  rows=range(row + 1, row + s.length), per_row=False))
            row += s.length
        blocks, resample = ceil_div(model.vocab, VOCAB_BLOCK), ceil_div(model.vocab, RESAMPLE_BLOCK)
        return (_bare("_compute_local_logits_stats_kernel", (logits, blocks)),
                Launch(signature=Signature(REJECTION + "_rejection_kernel", Entry.TRITON, writes=("sampled", "num_sampled"),
                                           grid=(requests,)), calls=tuple(calls)),
                _bare("_resample_kernel", (requests, resample)), _bare("_insert_resampled_kernel", (requests,)),
                Launch(signature=Signature("vllm.v1.worker.gpu.input_batch._get_num_sampled_and_rejected_kernel",
                                           Entry.TRITON, writes=("num_sampled_ptr", "num_rejected_ptr"),
                                           grid=(requests,)), calls=()))


def _bare(kernel: str, grid: tuple[int, ...]) -> Launch:
    """A launch of the sampler that computes no value a call states: its work is restated by the rejection launch's
    calls."""
    return Launch(signature=Signature(REJECTION + kernel, Entry.TRITON, writes=(), grid=grid), calls=())
