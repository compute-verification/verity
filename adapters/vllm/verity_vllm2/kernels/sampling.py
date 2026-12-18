"""The samplers: greedy sampling and the selection of a draft pass's tokens, one token a row of logits."""

from __future__ import annotations

from dataclasses import dataclass

from ..configuration import Configuration
from ..errors import Refused
from ..model.describe import Model
from op_circuits.registry import b1, spec

from .kernel import Call, Entry, Launch, Rows, Shape, Signature, Wired, tokens
from .single import TOKEN_SELECT, o

REJECTION = "vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils."
VOCAB_BLOCK, RESAMPLE_BLOCK = 8192, 1024
"""The rejection sampler's vocabulary blocks: its local statistics' and its resampling's."""


@dataclass(frozen=True, kw_only=True)
class GreedySample:
    """The first largest logit of each row."""

    def launches(self, shape: Shape, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        return TOKEN_SELECT.launches(shape, model, configuration)


@dataclass(frozen=True, kw_only=True)
class DraftSelect:
    """The token a draft pass proposes for each request it continues: the first largest of its logits."""

    def launches(self, shape: Shape, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        if shape.draft_pass < 1 and configuration.drafting is None:
            raise Refused("no-kernel", "a draft token without drafting")
        return TOKEN_SELECT.launches(shape, model, configuration)


@dataclass(frozen=True, kw_only=True)
class Verify:
    """vLLM's rejection sampler, the target's sampler in a step that verifies drafts: its statistics, rejection,
    resampling, insertion and count launches. Each request's argmax over its logits rows, and for a request that
    verifies drafts the greedy acceptance of its drafts against them, are the rejection launch's calls."""

    def launches(self, shape: Shape, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        if configuration.drafting is None:
            raise Refused("no-kernel", "verification without drafting")
        logits, requests = tokens(shape), len(shape.spans)
        calls: list[Call] = []
        row = 0
        for s in shape.spans:
            every = range(row, row + s.length)
            calls.append(Call(definition=b1.TokenSelect, statics={"V": model.vocab},
                              inputs={"logits": o("target_logits", "logits")}, outputs={"token": o("sampled", "tokens")},
                              rows=every))
            if s.length > 1:
                calls.append(Call(definition=spec.Accept, statics={"K": s.length - 1},
                                  inputs={"cand": o("draft_sampled", "drafts"),
                                          "argmax": Wired(launch=1, call=len(calls) - 1, port="token")},
                                  outputs={"verdict": o("sampled", "verdict", Rows.WHOLE),
                                           "accepted": o("num_sampled", "accepted", Rows.WHOLE),
                                           "appended": o("sampled", "appended", Rows.WHOLE)},
                                  rows=range(row + 1, row + s.length)))
            row += s.length
        blocks, resample = -(-model.vocab // VOCAB_BLOCK), -(-model.vocab // RESAMPLE_BLOCK)
        return (_bare("_compute_local_logits_stats_kernel", (logits, blocks)),
                Launch(signature=_sig("_rejection_kernel", (requests,), ("sampled", "num_sampled")), calls=tuple(calls)),
                _bare("_resample_kernel", (requests, resample)), _bare("_insert_resampled_kernel", (requests,)),
                Launch(signature=Signature(symbol="vllm.v1.worker.gpu.input_batch._get_num_sampled_and_rejected_kernel",
                                           entry=Entry.TRITON, constants={}, warps=None, grid=(requests,),
                                           writes=("num_sampled_ptr", "num_rejected_ptr"), scratch=(),
                                           hardware_order=None), calls=()))


def _sig(kernel: str, grid: tuple[int, ...], writes: tuple[str, ...]) -> Signature:
    return Signature(symbol=REJECTION + kernel, entry=Entry.TRITON, constants={}, warps=None, grid=grid, writes=writes,
                     scratch=(), hardware_order=None)


def _bare(kernel: str, grid: tuple[int, ...]) -> Launch:
    """A launch of the sampler that computes no value a call states: its work is restated by the rejection launch's
    calls."""
    return Launch(signature=_sig(kernel, grid, ()), calls=())
