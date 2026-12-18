"""What a capture is given and what it holds of one step: its configuration (`ObserverConfig`) and the step's events,
timings and views (`_Step`), which the capture buffers until it writes the step out.  `verity_vllm.observe.capture` reads
them and hands `ObserverConfig` on."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from verity_vllm.observe.events import Event, ViewDesc

__all__ = ["ObserverConfig"]


@dataclass
class ObserverConfig:
    mode: str = "record"                 # "none" (baseline timing only) | "empty" (EmptyMode) | "record"
    reenter: bool = True
    triton: bool = True
    module_hooks: bool = True
    write_log: bool = True               # False: build every event, discard the buffer at step end (the overhead ladder's rungs c-f)
    snapshot_steps: frozenset = frozenset()
    snapshot_dir: Path | None = None
    snapshot_max_bytes: int = 32 << 20
    snapshot_max_bytes_op: int | None = None   # limit at dispatcher-call events (None: snapshot_max_bytes); Triton launches keep the full limit
    snapshot_roots: bool = False         # the weight and buffer roots' bytes once, at the first snapshot step (event -1): a run without a checkpoint
    # None: every call's tensors, as above. Else only the views named are copied, with no byte limit and a root's too:
    # {event id: {the tensor's path at the event: [(offset, shape, strides, dtype) of a view of its storage]}}
    snapshot_wanted: Mapping[int, Mapping[str, Sequence[tuple]]] | None = None
    arena_bytes: int = 1 << 30
    # None: every step's calls are logged. Else those of these steps alone: another step writes its own records (its
    # rows, its tokens) and none of its calls, each of which still takes its id
    log_steps: frozenset | None = None
    # every step, logged or not, or with `digest_steps` those alone: the SHA-512 of each value its calls produce, kept
    # here (`capture`'s docstring)
    digest_dir: Path | None = None
    digest_steps: frozenset | None = None
    digest_max_bytes: int = 32 << 20
    draft: bool = False                  # "record" only: the speculator's `propose` as the step's phase "draft", its model's tensors as roots


@dataclass
class _Step:
    step: int
    events: list[Event] = field(default_factory=list)
    forward_s: float = 0.0
    sample_s: float = 0.0
    draft_s: float = 0.0
    awaiting_draft: bool = False         # sampled, held open for the speculator's propose (`ObserverConfig.draft`)
    t_wall0: float = 0.0
    wall_s: float = 0.0
    facts: dict = field(default_factory=dict)
    input_ids_view: ViewDesc | None = None
    positions_view: ViewDesc | None = None
    sampled_view: ViewDesc | None = None
    logits_view: ViewDesc | None = None
    sampled_shape: tuple[int, int] = (0, 0)
    event: Any = None
    n_snap: int = 0
    generators: dict[str, int] | None = None

