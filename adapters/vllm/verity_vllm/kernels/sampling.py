"""The samplers as vLLM's V2 model runner launches them: the target's sampler where every request is greedy, and the
rejection sampler that verifies drafts greedily.

Each states the token a logits row selects by one call of a Definition stating the first maximum. On a row holding
NaN, V2's token follows its Triton reductions' order, which no Definition states: that row's replay does not verify."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace

from verity.circuits.defs import FunctionDefinition, StaticValue

from ..configuration import Configuration
from ..errors import Refused
from ..model.describe import Model
from ..model.weights import ceil_div
from .kernel import (Argument, Builder, Call, Copied, Entry, Indexed, Invocation, Launch, Operand, Rows, Signature, ViewRule,
                     Window, Wired, operand, tokens)

GPU = "vllm.v1.worker.gpu."
REJECTION = GPU + "spec_decode.rejection_sampler_utils."
COUNTS = GPU + "input_batch._get_num_sampled_and_rejected_kernel"
GUMBEL_BLOCK, VOCAB_BLOCK, RESAMPLE_BLOCK = 1024, 8192, 1024
"""The vocabulary blocks of the Gumbel kernel, of the rejection sampler's statistics and of its resampling."""
TRITON_WARPS = 4
"""A Triton launch's warps where vLLM names none."""
TOKEN_BITS = 32
"""The engine stores a token as an int64 whose low word is the Definition's token: a token id is below 2^31."""


@dataclass(frozen=True, kw_only=True)
class Stage:
    """A call's Definition, bound at ``statics`` of its count: a selection is applied to each row alone (count 1), an
    acceptance once to its request's drafts."""

    definition: FunctionDefinition
    statics: Callable[[int, Model], Mapping[str, StaticValue]]


def _slots(argument: str, name: str, request: int, n: int, launch: int, live: str | None, bits: int | None) -> Argument:
    """Elements 0 to ``n`` of row ``request`` of a ``[requests, n]`` or ``[requests]`` argument."""
    box = Window(start=(request, 0), size=(1, n), order=(0, 1), repeat=1) if n else \
        Window(start=(request,), size=(1,), order=(0,), repeat=1)
    return Argument(argument=argument, rows=(box,), view=ViewRule.ROW_MAJOR, holds=Operand(name=name), launch=launch,
                    live=live, bits=bits)


def _pow2(n: int) -> int:
    return 1 << (n - 1).bit_length()


@dataclass(frozen=True, kw_only=True)
class GumbelSample:
    """V2's sampler where every request is greedy (`Sampler.__call__`): the logits rows' positions and input tokens
    gathered, `gumbel_sample` at temperature 0 (each 1024-token block's first maximum widened to f32 and its index, the
    argmax over the blocks' maxima, the gather of that block's index), then the counts of sampled and rejected tokens.
    ``select`` is a row's token, read from the logits the Gumbel kernel reads and written where the gather writes."""

    select: Stage
    bits: int | None = TOKEN_BITS

    def launches(self, invocation: Invocation, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        n, blocks = tokens(invocation), ceil_div(model.vocab, GUMBEL_BLOCK)
        gumbel = {"local_argmax_stride": blocks, "local_max_stride": blocks, "logits_cache_stride_0": 0,
                  "logits_cache_stride_1": 0, "logits_stride": model.vocab_rows * model.world, "vocab_size": model.vocab,
                  "BLOCK_SIZE": GUMBEL_BLOCK, "IS_DRAFTING": False, "APPLY_TEMPERATURE": False, "USE_FP64": False,
                  "PER_TOKEN_COL": False}
        b = Builder()
        b.place(_index())
        b.place(_index())
        kernel = b.place(Launch(signature=Signature(GPU + "sample.gumbel._gumbel_sample_kernel", Entry.TRITON,
                                                    writes=("local_argmax_ptr", "local_max_ptr"), constants=gumbel,
                                                    warps=TRITON_WARPS, grid=(n, blocks)), calls=()))
        b.place(Launch(signature=Signature("aten.argmax.default", Entry.DISPATCHER, writes=(),
                                           constants={"dim": -1, "keepdim": True}), calls=()))
        select = Call(definition=self.select.definition, statics=self.select.statics(1, model),
                      inputs={"logits": operand("logits_ptr", "logits", launch=kernel)},
                      outputs={"token": operand("return", "tokens", launch=b.next, bits=self.bits)}, rows=range(n))
        b.place(Launch(signature=Signature("aten.gather.default", Entry.DISPATCHER, writes=(), constants={"dim": -1}),
                       calls=(select,)))
        b.place(_counts(len(invocation.spans), ()))
        return b.done()


@dataclass(frozen=True, kw_only=True)
class Verify:
    """V2's rejection sampler (`RejectionSampler.__call__`, one chunk) where every request is greedy: the drafts and
    positions gathered, the chunk's logits offsets, each 8192-token block's first maximum of every row, the rejection
    kernel (a request's drafts accepted while each is its row's argmax, the argmax stored at the first rejection, the
    count accepted), the bonus row's resampling and its insertion, then the counts.

    ``select`` is a request's rows' tokens, read from the logits the statistics kernel reads, at the slots of its row of
    ``sampled`` the insertion leaves; ``accept`` (``drafts``, ``target``) -> (``verdict``, ``accepted``, ``appended``)
    its acceptance. The engine writes only a request's first ``num_sampled`` slots, the accepted drafts and one argmax:
    a row's token past them, ``appended`` where a draft is rejected, and ``verdict``, which it keeps nowhere, are
    refused when read."""

    select: Stage
    accept: Stage
    bits: int | None = TOKEN_BITS

    def launches(self, invocation: Invocation, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        if configuration.drafting is None:
            raise Refused("kernel-missing", f"{invocation.module}: the rejection sampler verifies drafts, and the "
                                            "configuration drafts none")
        logits, requests, k = tokens(invocation), len(invocation.spans), configuration.drafting.tokens
        stats, resample = ceil_div(model.vocab, VOCAB_BLOCK), ceil_div(model.vocab, RESAMPLE_BLOCK)
        padded = model.vocab_rows * model.world
        none = {"draft_logits_stride_0": 0, "draft_logits_stride_1": 0}
        b = Builder()
        b.place(_index())
        b.place(_index())
        b.place(Launch(signature=Signature("aten.sub.Tensor", Entry.DISPATCHER, writes=(), constants={"other": 0}), calls=()))
        statistics = b.place(_triton("_compute_local_logits_stats_kernel", ("target_local_argmax_ptr", "target_local_max_ptr"), {
            "target_local_argmax_stride": stats, "target_local_max_stride": stats, "target_local_sumexp_stride": stats,
            "draft_local_max_stride": stats, "draft_local_sumexp_stride": stats, "target_logits_stride": padded,
            **none, "vocab_size": model.vocab, "num_speculative_steps": k, "BLOCK_SIZE": VOCAB_BLOCK,
            "HAS_DRAFT_LOGITS": False}, TRITON_WARPS, (logits, stats)))
        rejection = b.place(_triton("_rejection_kernel", (
            "sampled_ptr", "rejected_steps_ptr", "target_rejected_logsumexp_ptr", "draft_rejected_logsumexp_ptr"), {
            "sampled_stride": k + 1, "target_logits_stride": padded, "target_local_argmax_stride": stats,
            "target_local_max_stride": stats, "target_local_sumexp_stride": stats, **none,
            "draft_local_max_stride": stats, "draft_local_sumexp_stride": stats, "local_residual_mass_stride": 0,
            "vocab_num_blocks": stats, "PADDED_VOCAB_NUM_BLOCKS": _pow2(stats), "HAS_DRAFT_LOGITS": False,
            "SYNTHETIC_MODE": False, "USE_BLOCK_VERIFICATION": False}, 1, (requests,)))
        b.place(_triton("_resample_kernel", ("resampled_local_argmax_ptr", "resampled_local_max_ptr"), {
            "resampled_local_argmax_stride": resample, "resampled_local_max_stride": resample,
            "target_logits_stride": padded, **none, "vocab_size": model.vocab, "BLOCK_SIZE": RESAMPLE_BLOCK,
            "HAS_DRAFT_LOGITS": False, "USE_FP64": False, "USE_BLOCK_VERIFICATION": False}, TRITON_WARPS,
            (requests, resample)))
        insertion = b.next
        selects: list[Call] = []
        accepts: list[Call] = []
        row = 0
        for r, s in enumerate(invocation.spans):
            selects.append(Call(definition=self.select.definition, statics=self.select.statics(1, model),
                                inputs={"logits": operand("target_logits_ptr", "logits", launch=statistics)},
                                outputs={"token": _slots("sampled_ptr", "tokens", r, s.length, insertion,
                                                         "num_sampled_ptr", self.bits)},
                                rows=range(row, row + s.length)))
            if s.length > 1:
                accepts.append(Call(
                    definition=self.accept.definition, statics=self.accept.statics(s.length - 1, model),
                    inputs={"drafts": operand("draft_sampled_ptr", "drafts", launch=rejection, bits=self.bits),
                            "target": Wired(launch=insertion, calls=(len(selects) - 1,), port="token")},
                    outputs={"verdict": Argument(argument="verdict", rows=Rows.WHOLE, view=ViewRule.UNSTORED,
                                                 holds=Operand(name="verdict")),
                             "accepted": _slots("rejected_steps_ptr", "accepted", r, 0, rejection, None, None),
                             "appended": _slots("sampled_ptr", "appended", r, s.length, insertion, "num_sampled_ptr",
                                                self.bits)},
                    rows=range(row + 1, row + s.length), per_row=False))
            row += s.length
        b.place(_triton("_insert_resampled_kernel", ("sampled_ptr", "num_sampled_ptr"), {
            "sampled_stride": k + 1, "resampled_local_argmax_stride": resample,
            "resampled_local_max_stride": resample, "resample_num_blocks": resample,
            "PADDED_RESAMPLE_NUM_BLOCKS": _pow2(resample)}, TRITON_WARPS, (requests,), tuple(selects)))
        b.place(_counts(requests, tuple(accepts)))
        return b.done()


def _index() -> Launch:
    return Launch(signature=Signature("aten.index.Tensor", Entry.DISPATCHER, writes=()), calls=())


def _triton(kernel: str, writes: tuple[str, ...], constants: Mapping[str, int | bool], warps: int, grid: tuple[int, ...],
            calls: tuple[Call, ...] = ()) -> Launch:
    return Launch(signature=Signature(REJECTION + kernel, Entry.TRITON, writes=writes, constants=constants, warps=warps,
                                      grid=grid), calls=calls)


def _counts(requests: int, calls: tuple[Call, ...]) -> Launch:
    return Launch(signature=Signature(COUNTS, Entry.TRITON, writes=("num_sampled_ptr", "num_rejected_ptr"),
                                      warps=TRITON_WARPS, grid=(requests,)), calls=calls)


SPECULATOR = GPU + "spec_decode.autoregressive.speculator."


@dataclass(frozen=True)
class Gather:
    """An indexing of rows by the engine's own indices (`aten.index`): pure wiring, which no call computes."""

    def launches(self, invocation: Invocation, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        return (replace(_index(), copies=(Indexed(source="self", into="return", index="indices.0"),)),)


@dataclass(frozen=True)
class DraftPositions:
    """The first draft pass's positions, each continuing row's taken at its last token, and the sampling key one past
    it: public positions, which no call computes."""

    def launches(self, invocation: Invocation, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        return (_index(), Launch(signature=Signature("aten.add.Tensor", Entry.DISPATCHER, writes=(), constants={"other": 1}),
                                 calls=()))


@dataclass(frozen=True)
class DraftInputs:
    """A later draft pass's copy of its drafted tokens and hidden states into the next pass's inputs: pure wiring. The
    last pass's copies nothing (`_update_draft_inputs_kernel` returns at the last step), its output width 0."""

    def launches(self, invocation: Invocation, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        if configuration.drafting is None:
            raise Refused("kernel-missing", f"{invocation.module}: a draft pass's inputs, and the configuration drafts none")
        k, H = configuration.drafting.tokens, model.hidden
        copies = (Copied(source="hidden_states_ptr", into="next_input_hidden_states_ptr", rows=tokens(invocation)),)
        return (Launch(signature=Signature(SPECULATOR + "_update_draft_inputs_kernel", Entry.TRITON, writes=(
            "input_ids_ptr", "next_input_hidden_states_ptr", "output_draft_tokens_ptr", "positions_ptr",
            "sample_src_positions_ptr", "seq_lens_ptr"), constants={
                "ADVANCE_DRAFT_POSITIONS": True, "BLOCK_SIZE": 1024, "hidden_size": H, "hidden_states_stride": H,
                "max_model_len": int(configuration.engine["max_model_len"]), "next_input_hidden_states_stride": H,
                "num_speculative_steps": k, "output_draft_tokens_stride": k},
            warps=TRITON_WARPS, grid=(tokens(invocation),)), calls=(), copies=copies if invocation.features[1] else ()),)
