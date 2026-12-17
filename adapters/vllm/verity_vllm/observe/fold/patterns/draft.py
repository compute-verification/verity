"""The draft passes of a step, as the rows each runs over: vLLM d9105ea80's padded proposer (`v1/spec_decode/eagle.py`), which
after a step's sample runs the draft layer once over the step's rows and then once more for each further token it drafts, over
one row a request.

The first pass's rows are the step's.  A later pass's row of a request continues from the request's last valid row of this
step, the row `eagle_prepare_inputs_padded_kernel` names: its last row less the drafts the sample rejected, which the step's
`SampleEnd` states (the ids past a request's first rejection are `REJECTED`).  Pass k's row is one position past pass k-1's
(`eagle_step_slot_mapping_metadata_kernel`), at that position's slot of the request's block table, and it reuses the keys the
first pass selected for the row it continues from.  Such a pass launches its row-wise kernels at the first pass's row count:
the rows past the requests are padding, whose slots are -1 and whose results nothing reads.

A step whose tokens fit a CUDA graph the served engine captured launches its row-wise kernels at that graph's size
(`StepStart.num_tokens_padded`), in its own forward and in its first draft pass alike: the leading rows are the step's, and
the rows past them padding too.

A pass after the first puts its rows in the context's `start`, so a row-wise pattern folds it as it folds the step's own rows.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from itertools import groupby

from verity_vllm.observe.events import REJECTED, StepStart, ViewDesc
from verity_vllm.observe.fold.patterns.resolutions import unsupported
from verity_vllm.observe.fold.resolver import StepContext, Unsupported
from verity_vllm.observe.fold.tree import TreeNode

__all__ = ["begin_pass", "continued_rows", "gathered_rows", "live_rows", "padded", "passes", "source_row", "token_ids"]

#: ctx.scratch key: the step's draft passes
SCRATCH_DRAFT = "draft"


@dataclass
class Draft:
    step: StepStart                              # the step's own rows, which the first pass runs over
    passes: int = 0
    continued: tuple[int, ...] | None = None     # per request, the step row its later passes continue from
    tokens: ViewDesc | None = None               # the last pass's drafted ids, where its token select wrote them


def _draft(ctx: StepContext) -> Draft:
    d = ctx.scratch.get(SCRATCH_DRAFT)
    if d is None:
        d = ctx.scratch[SCRATCH_DRAFT] = Draft(ctx.start)
    return d


def passes(ctx: StepContext) -> int:
    """How many draft passes of the step the fold has met."""
    d = ctx.scratch.get(SCRATCH_DRAFT)
    return d.passes if d is not None else 0


def continued_rows(ctx: StepContext) -> tuple[int, ...] | str:
    """Per request in batch order, the step row its later draft passes continue from, else why the step does not state it."""
    d = _draft(ctx)
    if d.continued is not None:
        return d.continued
    step, sample = d.step, ctx.sample
    if sample is None or len(sample.sampled_token_ids) != len(step.logits_rows):
        return "the step records no sampled id for each of its logits rows"
    last = {rid: i for i, (rid, _) in enumerate(step.rows)}
    out, j = [], 0
    for rid, group in groupby(step.logits_rows, key=lambda x: x[0]):
        n = len(list(group))
        valid = sum(1 for t in sample.sampled_token_ids[j:j + n] if int(t) != REJECTED)
        j += n
        s = last.get(rid, -1) - (n - valid if n > 1 else 0)
        if s < 0 or step.rows[s][0] != rid:
            return "a request's sampled ids name a row outside its rows of the step"
        out.append(s)
    d.continued = tuple(out)
    return d.continued


def begin_pass(node: TreeNode, ctx: StepContext, kernel_rows: int) -> int | Unsupported:
    """Begin the step's next draft pass at its first launch, of ``kernel_rows`` rows -> the rows of it that are the pass's.  A pass
    after the first puts its rows in ``ctx.start``."""
    d = _draft(ctx)
    d.passes += 1
    step = d.step
    if d.passes == 1:
        if kernel_rows not in (len(step.rows), step.num_tokens_padded) or kernel_rows < len(step.rows):
            return unsupported(node, "the step's first draft pass does not run over the step's rows", rows=kernel_rows,
                               step_rows=len(step.rows), padded=step.num_tokens_padded)
        return len(step.rows)
    cont = continued_rows(ctx)
    if isinstance(cont, str):
        return unsupported(node, f"a draft pass after the step's first, whose rows follow each request's rejected drafts: {cont}",
                           draft_pass=d.passes)
    if kernel_rows < len(cont):
        return unsupported(node, "a draft pass after the step's first launches fewer rows than the step has requests",
                           draft_pass=d.passes, rows=kernel_rows, requests=len(cont))
    rows = [(step.rows[s][0], int(step.rows[s][1]) + d.passes - 1) for s in cont]

    def slots(tables: dict, bs: int) -> list[int] | None:
        out = []
        for rid, p in rows:
            bt = tables.get(rid)
            if bt is None or p // bs >= len(bt):
                return None
            out.append(int(bt[p // bs]) * bs + p % bs)
        return out

    own = slots(step.block_tables, int(step.block_size))
    groups = step.kv_groups
    if groups and len(groups) > 1:
        groups = [{**g, "slot_mapping": slots(g["block_tables"], int(g["block_size"]))} for g in groups]
    if own is None or (groups and len(groups) > 1 and any(g["slot_mapping"] is None for g in groups)):
        return unsupported(node, "a draft pass's row is past its request's block table", draft_pass=d.passes,
                           positions=[p for _, p in rows][:8])
    ctx.start = dataclasses.replace(
        step, rows=rows, input_token_ids=[], positions=[p for _, p in rows], seq_lens={rid: p + 1 for rid, p in rows},
        slot_mapping=own, logits_rows=list(rows), logits_indices=list(range(len(rows))), num_tokens=len(rows),
        num_tokens_padded=kernel_rows, input_ids_view=None, positions_view=None, kv_groups=groups)
    return len(rows)


def gathered_rows(ctx: StepContext, rows: int) -> tuple[tuple[str, int], ...]:
    """(request, position) of each row of a launch of the step's first draft pass over one row a request, the rows its later
    passes continue from, where the pass's results are gathered (`continued_rows`); () for any other launch."""
    d = ctx.scratch.get(SCRATCH_DRAFT)
    if d is None or d.passes != 1:
        return ()
    cont = continued_rows(ctx)
    if isinstance(cont, str) or len(cont) != rows:
        return ()
    return tuple((str(d.step.rows[s][0]), int(d.step.rows[s][1])) for s in cont)


def live_rows(ctx: StepContext, kernel_rows: int) -> int:
    """The rows of a row-wise launch of ``kernel_rows`` rows that are its step's or its pass's: all of them, but a padded launch's
    (the step's at its graph's size, a draft pass after the first's), whose leading rows are."""
    d = ctx.scratch.get(SCRATCH_DRAFT)
    live = len(ctx.start.rows)
    later = d is not None and d.passes > 1
    return live if kernel_rows > live and (later or kernel_rows == ctx.start.num_tokens_padded) else kernel_rows


def padded(ctx: StepContext, kernel_rows: int) -> bool:
    """Whether a launch over `kernel_rows` rows is at the padded row count of its step (its graph's size) or of its draft pass (the
    first pass's row count), its rows past the step's or the pass's own padding."""
    return len(ctx.start.rows) <= kernel_rows == ctx.start.num_tokens_padded


def source_row(ctx: StepContext, row: int) -> tuple[int, int] | None:
    """(the step row a later draft pass's ``row`` continues from, the keys the first pass selected over for it), else None on
    the step's own rows and its first draft pass."""
    d = ctx.scratch.get(SCRATCH_DRAFT)
    if d is None or d.passes <= 1 or d.continued is None:
        return None
    s = d.continued[row]
    return s, int(d.step.rows[s][1]) + 1


def token_ids(ctx: StepContext, drafted: ViewDesc | None = None) -> ViewDesc | None:
    """The ids the step's last draft pass selected, where its token select wrote them; ``drafted`` records a pass's."""
    d = _draft(ctx)
    if drafted is not None:
        d.tokens = drafted
    return d.tokens
