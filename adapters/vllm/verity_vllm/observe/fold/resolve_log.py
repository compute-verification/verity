"""Resolve a raw observation log against a pinned profile (torch-free): per step, `StepContext` (header, StepStart,
SampleEnd, StepLinks, Roots by allocation -- the weight/buffer Roots of the preamble plus the step's prompt-row Roots --, the
profile's C, the profile) and `resolve_step`'s resolutions, with the Roots and Notes the log states."""

from __future__ import annotations

import dataclasses
import importlib
import time
from pathlib import Path
from typing import Any

from verity_vllm.observe.events import (
    Event,
    Note,
    Root,
    RunHeader,
    StorageAlloc,
    ViewDesc,
)
from verity_vllm.observe.fold.patterns import (
    GEMM_TARGET_SCRATCH_KEY,
    X01_SCRATCH_KEY,
)
from verity_vllm.observe.fold.resolver import (
    Profile,
    Resolution,
    ResolutionError,
    StepContext,
    Unsupported,
    external_buffers,
    resolve_step,
)
from verity_vllm.observe.fold.tree import StepEvents, step_events
from verity_vllm.observe.log import read_log, split_steps

__all__ = ["StepResult", "collect_roots", "load_profile", "make_context", "resolve_log"]


def load_profile(name: str) -> tuple[Profile, Any]:
    mod_name = name if "." in name else f"verity_vllm.observe.fold.profiles.{name}"
    mod = importlib.import_module(mod_name)
    return mod.PROFILE, mod


@dataclasses.dataclass
class StepResult:
    step: int
    phase_hint: str
    rows: int
    roots: int
    events: int
    resolutions: list[Resolution]
    error: str | None = None
    seconds: float = 0.0
    target: dict | None = None                 # [X-01] per-step target-fact acceptances (patterns.X01_SCRATCH_KEY), None when none fired
    gemm_target: dict | None = None            # per-step registered GEMM target selection (patterns.GEMM_TARGET_SCRATCH_KEY)

    @property
    def unsupported(self) -> list[Unsupported]:
        return [r for r in self.resolutions if isinstance(r, Unsupported)]


def collect_roots(events: list[Event], into: dict[int, list[Root]]) -> None:
    for ev in events:
        if isinstance(ev, Root):
            into.setdefault(ev.view.alloc, []).append(ev)


def make_context(header: RunHeader, se: StepEvents, roots: dict[int, list[Root]], profile: Profile,
                 buffers: dict[str, ViewDesc] | None = None) -> StepContext:
    step_roots: dict[int, list[Root]] = {k: list(v) for k, v in roots.items()}
    collect_roots(se.other, step_roots)
    return StepContext(header, se.start, se.sample, list(se.links), step_roots, dict(profile.config), profile, buffers=buffers or {})


def resolve_log(path: str | Path, profile: Profile, only_step: int | None = None,
                on_step: Any = None) -> tuple[RunHeader | None, list[StepResult], dict[int, list[Root]], list[Note]]:
    header: RunHeader | None = None
    roots: dict[int, list[Root]] = {}
    notes: list[Note] = []
    results: list[StepResult] = []
    devices: dict[int, str] = {}
    buffers: dict[str, ViewDesc] = {}
    for pre, step in split_steps(read_log(path)):
        for ev in pre:
            if isinstance(ev, RunHeader):
                header = ev
            elif isinstance(ev, StorageAlloc):
                devices[ev.alloc] = ev.device
            elif isinstance(ev, Note):
                notes.append(ev)
                buffers.update(external_buffers(ev, lambda a: devices.get(a, "")))
        collect_roots(pre, roots)
        if not step:
            continue
        se = step_events(step)
        if only_step is not None and se.start.step != only_step:
            continue
        if header is None:
            header = RunHeader("?", "", "", {}, {}, {})
        ctx = make_context(header, se, roots, profile, buffers)
        t0 = time.perf_counter()
        n_events = sum(len(r.ids()) for r in se.roots)
        try:
            res = resolve_step(se, ctx)
            err = None
        except ResolutionError as e:
            res, err = [], str(e)
        sr = StepResult(se.start.step, se.start.phase_hint, len(se.start.rows), len(se.roots), n_events, res, err,
                        time.perf_counter() - t0, target=ctx.scratch.get(X01_SCRATCH_KEY), gemm_target=ctx.scratch.get(GEMM_TARGET_SCRATCH_KEY))
        results.append(sr)
        if on_step is not None:
            on_step(se, sr)
    return header, results, roots, notes
