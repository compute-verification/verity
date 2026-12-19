"""The samplers: greedy sampling and the selection of a draft pass's tokens, one token a row of logits."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

from verity.circuits.defs import FunctionDefinition, StaticValue

from ..configuration import Configuration
from ..model.describe import Model
from ..model.weights import ceil_div
from op_circuits.registry import b1, spec

from .kernel import Call, Entry, Launch, Rows, Invocation, Signature, Wired, tokens
from .single_launch import operand

REJECTION = "vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils."
VOCAB_BLOCK, RESAMPLE_BLOCK = 8192, 1024
"""The rejection sampler's vocabulary blocks: its local statistics' and its resampling's."""
GUMBEL = "vllm.v1.worker.gpu.sample.gumbel._gumbel_sample_kernel"
COUNTS = "vllm.v1.worker.gpu.input_batch._get_num_sampled_and_rejected_kernel"
GUMBEL_BLOCK = 1024
"""The Gumbel kernel's vocabulary block: one program's lanes of a row."""
TRITON_WARPS = 4
"""A Triton launch's warps where vLLM names none."""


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
                                          "argmax": Wired(launch=1, call=len(calls) - 1, port="token")},
                                  outputs={"verdict": operand("sampled", "verdict", Rows.WHOLE),
                                           "accepted": operand("num_sampled", "accepted", Rows.WHOLE),
                                           "appended": operand("sampled", "appended", Rows.WHOLE)},
                                  rows=range(row + 1, row + s.length)))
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


@dataclass(frozen=True, kw_only=True)
class Stage:
    """One launch's call: its Definition, bound at ``statics`` of the invocation."""

    definition: FunctionDefinition
    statics: Callable[[Invocation, Model], Mapping[str, StaticValue]]


@dataclass(frozen=True, kw_only=True)
class GumbelSample:
    """vLLM V2's sampler where every request is greedy: the logits rows' positions and input tokens gathered, the Gumbel
    kernel at temperature 0, then the counts of sampled and rejected tokens. Its three launches that compute the token
    are ``block`` (``logits``) -> (``max``, ``index``): each vocabulary block's first maximum of a row widened to f32 and
    its token, ``argmax`` (``max``) -> ``block``: the first block of the row's maximum, and ``gather`` (``index``,
    ``block``) -> ``token``."""

    block: Stage
    argmax: Stage
    gather: Stage

    def launches(self, invocation: Invocation, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        n, blocks, rows = tokens(invocation), ceil_div(model.vocab, GUMBEL_BLOCK), range(tokens(invocation))
        gumbel = {"local_argmax_stride": blocks, "local_max_stride": blocks, "logits_cache_stride_0": 0,
                  "logits_cache_stride_1": 0, "logits_stride": model.vocab_rows * model.world, "vocab_size": model.vocab,
                  "BLOCK_SIZE": GUMBEL_BLOCK, "IS_DRAFTING": False, "APPLY_TEMPERATURE": False, "USE_FP64": False,
                  "PER_TOKEN_COL": False}
        index = Launch(signature=Signature("aten.index.Tensor", Entry.DISPATCHER, writes=()), calls=())
        block = Call(definition=self.block.definition, statics=self.block.statics(invocation, model),
                     inputs={"logits": operand("logits_ptr", "logits")},
                     outputs={"max": operand("local_max_ptr", "block_max"), "index": operand("local_argmax_ptr", "block_index")},
                     rows=rows)
        argmax = Call(definition=self.argmax.definition, statics=self.argmax.statics(invocation, model),
                      inputs={"max": Wired(launch=2, call=0, port="max")}, outputs={"block": operand("return", "block")},
                      rows=rows)
        gather = Call(definition=self.gather.definition, statics=self.gather.statics(invocation, model),
                      inputs={"index": Wired(launch=2, call=0, port="index"), "block": Wired(launch=3, call=0, port="block")},
                      outputs={"token": operand("return", "tokens")}, rows=rows)
        return (index, index,
                Launch(signature=Signature(GUMBEL, Entry.TRITON, writes=("local_argmax_ptr", "local_max_ptr"), constants=gumbel,
                                           warps=TRITON_WARPS, grid=(n, blocks)), calls=(block,)),
                Launch(signature=Signature("aten.argmax.default", Entry.DISPATCHER, writes=(),
                                           constants={"dim": -1, "keepdim": True}), calls=(argmax,)),
                Launch(signature=Signature("aten.gather.default", Entry.DISPATCHER, writes=(), constants={"dim": -1}),
                       calls=(gather,)),
                Launch(signature=Signature(COUNTS, Entry.TRITON, writes=("num_sampled_ptr", "num_rejected_ptr"),
                                           warps=TRITON_WARPS, grid=(len(invocation.spans),)), calls=()))
