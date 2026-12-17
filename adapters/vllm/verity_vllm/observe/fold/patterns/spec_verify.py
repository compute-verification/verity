"""The greedy verify of a step's drafts: vLLM d9105ea80's `rejection_greedy_sample_kernel` (`v1/sample/rejection_sampler.py`), one
program a request.  Request b's drafts d[0..n) (n its logits rows less one) against the target's argmax a[0..n) of its draft rows:
slot p gets a[p] while every earlier draft equalled its argmax, the first slot whose draft differs gets a[p] and ends the loop, and
with no draft rejected slot n gets the bonus token, the argmax of the request's last logits row; the slots it never stores keep the
-1 of `torch.full(..., PLACEHOLDER_TOKEN_ID)`.  That is `spec.Accept_v1{K=n}` of (d, a ‖ bonus) in its `appended` output, whose
dead slots are -1; its verdicts and accepted count stay in registers.

The fold carries no value through an integer copy (`classify_transparent`), so the operands are read where values are: d[p] is
the step's input row at the request's position after its p-th logits row (the V1 runner's `input_ids[logits_indices]
[target_logits_indices + 1]`), a the argmax's own output, and the bonus id the int64 argmax output its int32 copy was made from."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from itertools import groupby

from verity.circuits.defs import bind

from verity_vllm.definitions.registry.spec import Accept
from verity_vllm.observe.events import REJECTED, TritonLaunch, ViewDesc
from verity_vllm.observe.fold.patterns.geometry import is_int
from verity_vllm.observe.fold.patterns.ops import bound_args, triton_name
from verity_vllm.observe.fold.patterns.resolutions import hint_of, unsupported
from verity_vllm.observe.fold.patterns.transparent import SCRATCH_INT_COPIES
from verity_vllm.observe.fold.resolver import (
    Compute,
    Group,
    PerRow,
    Pieces,
    Resolution,
    StepContext,
    Transparent,
)
from verity_vllm.observe.fold.tree import TreeNode
from verity_vllm.observe.fold.views import row_view

__all__ = ["REJECTION_GREEDY_KERNEL", "REJECTION_GREEDY_SRC_SHA", "RejectionGreedy", "drafts_per_request", "rejected_slot",
           "sampled_element"]

REJECTION_GREEDY_KERNEL = "rejection_greedy_sample_kernel"
#: sha256 of vLLM d9105ea80's `rejection_greedy_sample_kernel` source
REJECTION_GREEDY_SRC_SHA = "198432e64b92f2d5e04e356b3fdd355b3809d7d7d0ec320eecd2d1606bf247f5"


def drafts_per_request(ctx: StepContext) -> list[tuple[str, int, int]]:
    """(request, its first logits row's position, its drafts) of each request in the step's batch order: its logits rows less
    one, a count of the step's public rows."""
    return [(rid, rows[0][1], len(rows) - 1) for rid, rows in ((r, list(g)) for r, g in groupby(ctx.start.logits_rows, key=lambda x: x[0]))]


def _at(v: ViewDesc, offset: int, shape: tuple[int, ...], strides: tuple[int, ...]) -> ViewDesc:
    return ViewDesc(v.alloc, v.offset + offset, shape, strides, v.dtype, v.device)


def _int_source(view: ViewDesc, ctx: StepContext) -> ViewDesc:
    """The view an integer view was copied from, through every integer copy the step made (`SCRATCH_INT_COPIES`), as a
    contiguous [n]; ``view`` itself when it is no copy's destination."""
    copies, seen = ctx.scratch.get(SCRATCH_INT_COPIES, {}), set()
    while view.alloc in copies and view.alloc not in seen:
        seen.add(view.alloc)
        src, dst = copies[view.alloc]
        if src.numel != dst.numel or src.numel != view.numel:
            break
        view = src
    return _at(view, 0, (view.numel,), (view.strides[-1] if view.strides else 1,))


def _slot(logits_rows: list[tuple[str, int]], j: int) -> tuple[int, int]:
    """(request index in batch order, slot within its row) of logits row ``j``."""
    k, slot, prev = -1, 0, None
    for i, (rid, _) in enumerate(logits_rows[: j + 1]):
        k, slot, prev = (k + 1, 0, rid) if rid != prev or i == 0 else (k, slot + 1, prev)
    return k, slot


def sampled_element(view: ViewDesc, logits_rows: list[tuple[str, int]], j: int) -> ViewDesc:
    """Logits row ``j``'s element of the sampler's output: row j of a [R] or [R, 1] output, and of a step verifying drafts' [B, K+1]
    output its request's slot (`capture_draft.per_logits_row`), as a [1] view."""
    if view.rank < 2 or view.shape[1] == 1:
        return row_view(view, j)
    k, slot = _slot(logits_rows, j)
    return _at(view, k * view.strides[0] + slot * view.strides[1], (1,), (view.strides[1],))


def rejected_slot(logits_rows: list[tuple[str, int]], j: int, sampled: int) -> bool:
    """Whether logits row ``j`` is a slot past its request's first rejected draft: a draft row's slot (never a request's first,
    which `Accept_v1` keeps live) holding the sampler's -1."""
    return int(sampled) == REJECTED and _slot(logits_rows, j)[1] > 0


@dataclass
class RejectionGreedy:
    """The greedy rejection kernel → per request with n > 0 drafts `Compute(Accept_v1{K=n}, 1, (Pieces(d), Pieces(a ‖ bonus)),
    (None, None, PerRow(out[b, :n+1])))`, and with none the bonus token moved into slot 0.  With `is_greedy_ptr`, a batch that
    samples some requests, only the requests ``greedy`` gives (the profile's `seeded_sampler.greedy_requests`, those the run
    header records greedy): the kernel leaves the others' slots to the random one.  Refused: another source, the synthetic
    path (`SYNTHETIC_MODE`), `is_greedy_ptr` with no ``greedy``, or arguments off the step's logits rows."""

    name: str = "sample.rejection_greedy"
    greedy: Callable[[StepContext], frozenset[str]] | None = None

    def match(self, node: TreeNode, ctx: StepContext) -> Resolution | None:
        if not isinstance(node.enter, TritonLaunch) or triton_name(node) != REJECTION_GREEDY_KERNEL:
            return None
        if node.enter.src_sha != REJECTION_GREEDY_SRC_SHA:
            return unsupported(node, "greedy rejection source differs from vLLM d9105ea80's", src_sha=node.enter.src_sha)
        a = bound_args(node)
        mixed = a.get("is_greedy_ptr") is not None
        greedy = self.greedy(ctx) if mixed and self.greedy is not None else None
        if node.enter.constexprs.get("SYNTHETIC_MODE") is not False or mixed and not greedy:
            return unsupported(node, "greedy rejection of a batch that is not all greedy, or in synthetic mode",
                               synthetic=node.enter.constexprs.get("SYNTHETIC_MODE"), is_greedy=repr(a.get("is_greedy_ptr")))
        out, drafts, argmax, bonus = (a.get(k) for k in ("output_token_ids_ptr", "draft_token_ids_ptr", "target_argmax_ptr",
                                                          "bonus_token_ids_ptr"))
        if not all(isinstance(v, ViewDesc) and is_int(v) for v in (out, drafts, argmax, bonus)):
            return unsupported(node, "greedy rejection's output, drafts, argmax or bonus ids are not integer views")
        reqs, K1 = drafts_per_request(ctx), int(a.get("max_spec_len", -1)) + 1
        total = sum(n for _, _, n in reqs)
        if out.shape != (len(reqs), K1) or out.strides != (K1, 1) or drafts.shape != (total,) or argmax.shape != (total,) \
                or bonus.shape not in ((len(reqs),), (len(reqs), 1)) or any(n >= K1 for _, _, n in reqs) or not reqs:
            return unsupported(node, "greedy rejection's arguments differ from the step's logits rows", requests=len(reqs), drafts=total,
                               max_spec_len=K1 - 1, out=repr(out), draft_ids=repr(drafts), target_argmax=repr(argmax), bonus=repr(bonus))
        iv, row_of = ctx.start.input_ids_view, {rp: i for i, rp in enumerate(ctx.start.rows)}
        missing = [(rid, pos + 1 + p) for rid, pos, n in reqs for p in range(n) if (rid, pos + 1 + p) not in row_of]
        if iv is None or missing:
            return unsupported(node, "a draft is not one of the step's input rows", input_ids_view=repr(iv), missing=missing[:8])
        src = _int_source(bonus, ctx)
        if src.numel != len(reqs):
            return unsupported(node, "the bonus ids are not one a request", bonus=repr(bonus), source=repr(src))
        ams, bs = argmax.strides[0], src.strides[0]
        parts: list[Compute | Transparent] = []
        start = 0
        for b, (rid, pos, n) in enumerate(reqs):
            if greedy is not None and rid not in greedy:
                start += n
                continue
            bonus_b = _at(src, b * bs, (1,), (1,))
            if n == 0:
                parts.append(Transparent("move", (), src=PerRow(bonus_b), dst=PerRow(_at(out, b * K1, (1,), (1,))), rows=1,
                                         hint=hint_of(node, "bonus"), kernels=(REJECTION_GREEDY_KERNEL,), pattern=self.name, token=True))
                continue
            cand = tuple(row_view(iv, row_of[(rid, pos + 1 + p)]) for p in range(n))
            target = _at(argmax, start * ams, (n,), (ams,))
            parts.append(Compute(bind(Accept, K=n), 1, (Pieces((cand,)), Pieces(((target, bonus_b),))),
                                 (None, None, PerRow(_at(out, b * K1, (1, n + 1), (K1, 1)))), (),
                                 hint=hint_of(node, "accept"), kernels=(REJECTION_GREEDY_KERNEL,), attribution=((rid, pos),),
                                 pattern=self.name))
            start += n
        return Group(tuple(parts), (node.id,), hint=hint_of(node, "rejection_greedy"), pattern=self.name)
