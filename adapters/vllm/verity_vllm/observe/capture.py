"""Observe the in-process `GPUModelRunner`, V2 or V1 (`runner_kind`), step by step into the capture; build its header.

Step observation.  In the pinned wheel the worker calls `runner.execute_model(scheduler_output)` (input preparation
+ model forward; the result stays in `runner.execute_model_state`) and then `runner.sample_tokens(...)`, which on V2
calls `runner.sample(hidden_states, input_batch, grammar_output)` (lm_head GEMM, sampler) and on V1
`runner._sample(logits, spec_decode_metadata)` (the sampler; V1's lm_head GEMM ends execute_model and takes phase "sample").
Both are wrapped, each observed under its own phase, "forward" or "sample" (input preparation before the model's root
forward is "other" when module hooks are on); dummy / profile runs and empty steps pass through.
The drafts' propose, after the sample, is observed only under the opt-in draft phase (`capture_draft`).

Log order requires `StepStart` (whose facts are known only after input preparation) before the step's dispatch
events, and `SampleEnd` needs the sampled ids: the step's events are **buffered in memory**; the tiny per-step
buffers the model actually read (`input_ids`, `positions`, the first layer's slot mapping, `logits_indices`, the
gathered block table) and the sampled ids are copied D2H *asynchronously* into pinned host memory right after the
forward / after `sample`, behind a CUDA event, and the step is written out at the start of the next step (or at
close), after the runner has synchronised on its own output copy.  The observer synchronises only at the end of a
step with snapshots, and inside one each time its copies fill the pinned arena (which is written out and reused).

Roots: every `named_parameters()` / `named_buffers()` entry (`Root(role=weight|buffer)`, incl. the rotary
`cos_sin_cache`); the KV caches and input buffers, which the observed computation fills, are not roots but
`StorageAlloc(origin="external")` with a `Note` naming them.  A prompt row is `Root(role=prompt_token, values=[id])`
on its one-element view of input_ids; a decode row is `StepLink(step, row, request_id, src_step, value)`, `src_step`
the step whose `SampleEnd` produced the token.

Snapshots (evidence path, `--snapshot-steps`): after every recorded dispatcher call / Triton launch of a listed
step, every non-root tensor argument / output is copied D2H (async, pinned arena, stream-ordered right after the
call) as the raw bytes of the storage range the view spans; the files are content-addressed (sha256) under
`values/<step>/` with an index in `snapshots.json`.  Tensors larger than `snapshot_max_bytes` whose one dimension
equals the KV cache's page count are snapshotted per (leading index, page-in-use) sub-view; other oversize
tensors are listed as skipped, with the limit that applied.  `snapshot_max_bytes_op` (optional, lower) applies at
dispatcher-call events only, so a large buffer a Triton launch produces is copied once, at the launch, and not at
every aten view or custom-op call that touches it: one step's pinned copies are the capture's peak host memory.
With `snapshot_wanted` a listed step copies only the views it names, each by the call's id and the tensor's place among
the call's (the `path` of its index entry) as a view of the tensor's storage: a root's too, whatever its size, and
nothing else of the step.  A step of a full-size model has more tensors than a capture can keep; the calls a reader
names are few.

Digests (`digest_dir`): of every step, logged or not (or of `digest_steps` alone), the SHA-512 of each value its
calls produce, in the order they produce them: the tensors an aten call returns, unless it returns a view of what it
was given or memory it did not write (``empty``); every tensor another call (a custom op, a Python entry point, a
Triton launch) is handed or returns, which it may have written. Each is
copied as a snapshot is and hashed at the step's end, and nothing of it is kept but the digest: ``digests.bin`` holds
a record a value (`DIGEST`: the call's id, the tensor's path there, the bytes its view spans and their digest; a
weight or buffer has none, and one over `digest_max_bytes` or not readable on the host is listed without one), and
``digests.json`` each step's place in it, with the step's first call id and its signature: a hash of its calls' names
and of the shapes of what they produced, which two steps that ran the same calls share.

A step that is not logged (`log_steps`), hashed or listed for snapshots runs unobserved: its calls take no id, so a
call's id counts the calls of the observed steps before it, and its place in its own step is what two captures that
observe other steps share.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

from verity_vllm.engine import hooks
from verity_vllm.engine.build import Engine
from verity_vllm.observe import capture_draft, triton_adapter
from verity_vllm.observe.capture_draft import DRAFTER_PREFIX
from verity_vllm.observe.capture_types import ObserverConfig, _Step
from verity_vllm.observe.events import (
    Event,
    Note,
    Root,
    RunEnd,
    RunHeader,
    SampleEnd,
    StepEnd,
    StepLink,
    StepStart,
    StorageAlloc,
    ViewDesc,
)
from verity_vllm.observe.log import LogWriter
from verity_vllm.observe.observer import (
    PY_ENTRY_PATHS,
    EmptyMode,
    ModuleNamer,
    Observer,
    Recorder,
    py_entry,
)
from verity_vllm.observe.pinned import (
    DEVICE_BACKED,
    IDENTITY_ALIAS_OPS,
    PinnedArena,
    device_backed,
    spanned_bytes,
    storage_bytes_view,
    write_once,
)
from verity_vllm.observe.runners import (
    SAMPLE_METHOD,
    input_buffers,
    live_step,
    runner_kind,
    scheduled_block_rows,
)
from verity_vllm.observe.storage import StorageAdapter
from verity_vllm.records.schema_ids import CAPTURE_SNAPSHOTS_SCHEMA

__all__ = ["DIGEST", "Capture", "ObserverConfig", "read_digests", "runner_kind"]

#: a record of ``digests.bin``: the call's id, the tensor's path there (its number in ``digests.json``'s ``paths``),
#: whether it was hashed (0; 1: over the limit, 2: not readable on the host), its bytes and their SHA-512
DIGEST = np.dtype([("event", "<i8"), ("path", "<i4"), ("kind", "u1"), ("nbytes", "<i8"), ("digest", "u1", (64,))])
DIGESTS, DIGEST_INDEX = "digests.bin", "digests.json"
#: the calls that hand back memory they did not write, whose bytes are no value
UNWRITTEN = ("aten.empty", "aten.new_empty")
#: the threads a step's copies are hashed on
HASH_THREADS = 8


def read_digests(directory: Path) -> tuple[dict[str, Any], np.ndarray]:
    """A capture's digests in ``directory`` (the module's docstring): the index and the records."""
    directory = Path(directory)
    return json.loads((directory / DIGEST_INDEX).read_text()), np.fromfile(directory / DIGESTS, dtype=DIGEST)


class Capture:
    """Install with `install()`, run the workload, `close()`.  One instance per run."""

    drafter: torch.nn.Module | None = None  # the speculator's model, under the draft phase alone (`capture_draft.drafter_of`)

    def __init__(self, engine: Engine, *, header: RunHeader | None, log_path: str | Path | None,
                 config: ObserverConfig | None = None, log: Callable[..., None] = print) -> None:
        self.engine = engine
        self.runner = engine.runner
        self.runner_kind = runner_kind(self.runner)
        self.model = engine.model
        self.cfg = config or ObserverConfig()
        self.log = log
        self.header = header
        self.storage = StorageAdapter()
        self.writer: LogWriter | None = LogWriter(log_path) if (self.cfg.write_log and log_path is not None) else None
        self.rec = Recorder(self.storage, self._sink)
        self.mode = Observer(self.rec, reenter=self.cfg.reenter)
        self.namer: ModuleNamer | None = None
        self.root_allocs: set[int] = set()
        self.roots: list[Root] = []
        self._root_tensors: list[tuple[ViewDesc, torch.Tensor]] = []
        self.step_index = 0
        self._cur: _Step | None = None
        self._pending: _Step | None = None
        self._pending_token: dict[str, tuple[int, int, int]] = {}   # request -> (src_step, token, position it feeds)
        self.step_times: list[dict] = []
        self.sample_ids: dict[int, list[int]] = {}                   # step -> sampled ids
        self.step_rows: dict[int, list[tuple[str, int]]] = {}
        self.errors: list[dict] = []
        self.events_written = 0
        self.timing = {"flush_s": 0.0, "snapshot_s": 0.0, "sync_s": 0.0}
        self._hooks = hooks.Hooks()
        self._pin_cache: dict[str, torch.Tensor] = {}
        self._root_handles: list = []
        self._arena: PinnedArena | None = None
        self._snap_pending: list[dict] = []
        self._snap_index: list[dict] = []
        self._snap_bytes = 0
        self._snap_files: dict[str, str] = {}      # sha256 -> the file that holds these bytes (content-addressed across steps)
        self._kv_num_blocks: int | None = None
        self._kv_blocks_in_step: list[int] = []
        self._root_ptrs: set[int] = set()
        self._dig_arena: PinnedArena | None = None
        self._dig_pending: list[tuple[int, int, int, Any]] = []     # the call, the path, the bytes, their host copy (None: not hashed, its kind)
        self._dig_rows: list[tuple] = []
        self._dig_paths: dict[str, int] = {}
        self._dig_views: dict[str, bool] = {}
        self._dig_pool: ThreadPoolExecutor | None = None
        self._dig_steps: list[dict] = []
        self._dig_written = 0
        self._dig_sig: Any = None
        self._dig_first = 0
        self._dig_file: Any = None
        self.installed = False

    # ------------------------------------------------------------------ sinks

    def _sink(self, ev: Event) -> None:
        st = self._cur
        if st is not None:
            st.events.append(ev)
        elif self.writer is not None:
            self.writer.write(ev)
            self.events_written += 1

    def _write(self, ev: Event) -> None:
        if self.writer is not None:
            self.writer.write(ev)
            self.events_written += 1

    # ------------------------------------------------------------------ install / uninstall

    def install(self) -> None:
        if self.installed:
            return
        model, cfg = self.model, self.cfg
        if self.header is not None:
            self._write(self.header)
        self.drafter = capture_draft.drafter_of(self)
        self._install_roots()
        self._install_external_buffers()
        if cfg.mode == "record":
            if cfg.module_hooks:
                self.namer = ModuleNamer(self.rec, model)
                self._install_root_phase_hooks()
            if cfg.triton:
                triton_adapter.install(self.rec)
            self._install_py_entries()
            if cfg.snapshot_steps or cfg.digest_dir is not None:
                self.rec.after_call = self._after_call
                self.rec.after_launch = self._after_launch
            if cfg.digest_dir is not None:
                Path(cfg.digest_dir).mkdir(parents=True, exist_ok=True)
                self._dig_file = (Path(cfg.digest_dir) / DIGESTS).open("wb")
        self._wrap_runner()
        self.installed = True

    def _install_py_entries(self) -> None:
        for name, (site, attr) in PY_ENTRY_PATHS.items():
            self._hooks.at_import(site, lambda m, name=name, attr=attr: hasattr(m, attr) and self._hooks.wrap(
                m, attr, lambda fn, name=name: py_entry(self.rec, name, fn)))

    def uninstall(self) -> None:
        if not self.installed:
            return
        capture_draft.close_awaiting(self)
        self._finalize_pending()
        self._hooks.uninstall()
        if self.namer is not None:
            self.namer.remove()
            self.namer = None
        for h in getattr(self, "_root_handles", []):
            h.remove()
        self._root_handles = []
        if triton_adapter.is_installed():
            triton_adapter.set_recorder(None)
        self.rec.after_call = None
        self.rec.after_launch = None
        self.installed = False

    def close(self) -> dict:
        self.uninstall()
        stats = self.stats()
        if self.writer is not None:
            self._write(RunEnd(stats))
            self.writer.close()
        if self.cfg.snapshot_dir is not None and self.cfg.snapshot_steps:
            self._write_snapshot_index()
        if self._dig_pool is not None:
            self._dig_pool.shutdown()
            self._dig_pool = None
        if self._dig_file is not None:
            self._dig_file.close()
            self._dig_file = None
            (Path(self.cfg.digest_dir) / DIGEST_INDEX).write_text(json.dumps(
                {"paths": sorted(self._dig_paths, key=self._dig_paths.__getitem__), "max_bytes": self.cfg.digest_max_bytes,
                 "steps": self._dig_steps}, separators=(",", ":")))
        return stats

    def stats(self) -> dict:
        return {"steps": self.step_index, "events_written": self.events_written, "recorder": dict(self.rec.counts),
                "encode_s": self.rec.encode_s, "storage": dict(self.storage.stats), "timing": dict(self.timing),
                "snapshot_bytes": self._snap_bytes, "snapshot_files": len(self._snap_files), "errors": self.errors[:20],
                "digests": self._dig_written, "digest_bytes": sum(s["bytes"] for s in self._dig_steps),
                "roots": len(self.roots), "step_times": self.step_times}

    def _install_roots(self) -> None:
        """The model's parameters and buffers, then (`ObserverConfig.draft`) the drafter's, named under `DRAFTER_PREFIX`; a
        tensor the drafter shares with the model stays the model's one root."""
        seen: set[int] = set()
        for module, prefix in ((self.model, ""), *(((self.drafter, DRAFTER_PREFIX),) if self.drafter is not None else ())):
            for role, items, origin in (("weight", list(module.named_parameters()), "param"),
                                        ("buffer", list(module.named_buffers()), "buffer")):
                for name, t in items:
                    if not isinstance(t, torch.Tensor) or id(t) in seen:
                        continue
                    seen.add(id(t))
                    view = self.storage.view_of(t, origin=origin)
                    self.root_allocs.add(view.alloc)
                    self._root_ptrs.add(t.untyped_storage().data_ptr())
                    for e in self.storage.events_pending():
                        self._write(e)
                    r = Root(view, role, prefix + name)
                    self.roots.append(r)
                    if role in ("weight", "buffer"):
                        self._root_tensors.append((view, t))
                    self._write(r)

    def _install_external_buffers(self) -> None:
        named: dict[str, dict] = {}
        for name, t in input_buffers(self.runner, self.runner_kind):
            if isinstance(t, torch.Tensor) and t.numel():
                v = self.storage.view_of(t, origin="external")
                named[name] = {"alloc": v.alloc, "shape": list(v.shape), "dtype": v.dtype}
        kvs = getattr(self.runner, "kv_caches", None) or []
        layer_of_alloc: dict[int, list[str]] = {}
        modules = list(self.model.named_modules())
        if self.drafter is not None:
            modules += [(DRAFTER_PREFIX + name, mod) for name, mod in self.drafter.named_modules()]
        for name, mod in modules:
            kc = getattr(mod, "kv_cache", None)
            if isinstance(kc, torch.Tensor) and kc.numel():
                v = self.storage.view_of(kc, origin="external")
                layer_of_alloc.setdefault(v.alloc, []).append(name)
                named[f"kv_cache[{name}]"] = {"alloc": v.alloc, "shape": list(v.shape), "dtype": v.dtype, "offset": v.offset,
                                              "strides": list(v.strides)}
        for i, kc in enumerate(kvs):
            if isinstance(kc, torch.Tensor) and kc.numel():
                v = self.storage.view_of(kc, origin="external")
                named.setdefault(f"runner.kv_caches[{i}]", {"alloc": v.alloc, "shape": list(v.shape), "dtype": v.dtype})
        try:
            self._kv_num_blocks = int(self.runner.kv_cache_config.num_blocks)
        except (AttributeError, TypeError, ValueError):
            self._kv_num_blocks = None
        for e in self.storage.events_pending():
            self._write(e)
        try:
            block_size = int(self.runner.kv_cache_config.kv_cache_groups[0].kv_cache_spec.block_size)
        except (AttributeError, LookupError, TypeError, ValueError):
            block_size = None
        try:  # hybrid KV cache: the KV-cache groups (layer names, block size, spec kind) for the record
            groups_note = [{"layers": [str(x) for x in g.layer_names], "block_size": int(g.kv_cache_spec.block_size),
                            "spec": type(g.kv_cache_spec).__name__} for g in self.runner.kv_cache_config.kv_cache_groups]
        except (AttributeError, TypeError, ValueError):
            groups_note = None
        self._write(Note("external buffers (not roots): runner input buffers and KV caches",
                         {"buffers": named, "kv_num_blocks": self._kv_num_blocks, "block_size": block_size,
                          "kv_cache_groups": groups_note, "storage_weakref_frees": self.storage.use_weakrefs}))

    def _install_root_phase_hooks(self) -> None:
        rec = self.rec

        def pre(mod, args):
            if rec.active and rec.phase == "other":
                rec.phase = "forward"
                rec._root_forward = True

        def post(mod, args, out):
            if rec.active and getattr(rec, "_root_forward", False):
                rec.phase = "other"
                rec._root_forward = False

        self._root_handles = [self.model.register_forward_pre_hook(pre), self.model.register_forward_hook(post)]

    def _wrap_runner(self) -> None:
        runner, cap = self.runner, self
        sample_name = SAMPLE_METHOD[self.runner_kind]
        orig_execute, orig_sample = runner.execute_model, getattr(runner, sample_name)

        def execute_model(scheduler_output, *a, **kw):
            capture_draft.close_awaiting(self)
            dummy = bool(kw.get("dummy_run", False)) or (len(a) >= 2 and bool(a[1]))
            if dummy or getattr(scheduler_output, "total_num_scheduled_tokens", 0) == 0:
                return orig_execute(scheduler_output, *a, **kw)
            cap._finalize_pending()
            st = cap._begin_step(scheduler_output)
            t0 = time.perf_counter()
            try:
                out = cap._run_observed(lambda: orig_execute(scheduler_output, *a, **kw), phase="forward")
            finally:
                st.forward_s = time.perf_counter() - t0
            if cap.cfg.mode == "record":
                cap._after_forward(st)
            return out

        def sample(*a, **kw):
            st = cap._cur
            if st is None:
                return orig_sample(*a, **kw)
            t0 = time.perf_counter()
            try:
                res = cap._run_observed(lambda: orig_sample(*a, **kw), phase="sample")
            finally:
                st.sample_s = time.perf_counter() - t0
            if cap.cfg.mode == "record":
                cap._after_sample(st, res)
            else:
                cap._end_timing_only(st)
            return res

        self._hooks.patch(runner, "execute_model", execute_model)
        self._hooks.patch(runner, sample_name, sample)

        if self.drafter is not None:
            capture_draft.patch_propose(self)

        # the logits tensor is the return value of model.compute_logits (V2 runner: sample() -> compute_logits ->
        # sampler); record its ViewDesc only (no tensor reference is kept).  The V1 runner computes the logits at the end of
        # execute_model, so their launches take phase "sample" there, as V2's do inside sample().
        model, rec, v1 = self.model, self.rec, self.runner_kind == "v1"
        if hasattr(model, "compute_logits"):
            orig_cl = model.compute_logits

            def compute_logits(*a, **kw):
                prev = rec.phase
                if v1 and rec.active and prev != "draft":
                    rec.phase = "sample"
                try:
                    out = orig_cl(*a, **kw)
                finally:
                    rec.phase = prev
                st = cap._cur
                if st is not None and cap.cfg.mode == "record" and isinstance(out, torch.Tensor) and self.rec.phase != "draft":
                    try:
                        st.logits_view = cap.storage.view_of(out)
                    except Exception as e:  # noqa: BLE001
                        cap.errors.append({"where": "compute_logits", "step": st.step, "error": repr(e)[:200]})
                return out

            self._hooks.patch(model, "compute_logits", compute_logits)

    def _run_observed(self, fn: Callable[[], Any], *, phase: str) -> Any:
        cfg, rec = self.cfg, self.rec
        if cfg.mode == "none":
            return fn()
        if cfg.mode == "empty":
            with EmptyMode():
                return fn()
        st = self._cur
        if st is not None and rec.unlogged and self._dig_sig is None and st.step not in cfg.snapshot_steps:
            return fn()       # nothing is kept of the step's calls: it runs unobserved, and its calls take no id
        rec.active = True
        rec.phase = ("other" if (phase == "forward" and self.namer is not None) else phase)
        rec._root_forward = False
        rec.open.clear()
        rec.module_stack.clear()
        try:
            with self.mode:
                return fn()
        finally:
            rec.active = False
            rec.phase = "other"

    # ------------------------------------------------------------------ step lifecycle

    def _begin_step(self, scheduler_output: Any) -> _Step:
        st = _Step(self.step_index)
        st.t_wall0 = time.perf_counter()
        st.facts["sched_req_ids"] = list(getattr(scheduler_output, "num_scheduled_tokens", {}).keys())
        self.rec.step = st.step
        self.rec.unlogged = self.cfg.log_steps is not None and st.step not in self.cfg.log_steps
        self._cur = st
        if (self.cfg.digest_dir is not None and self.cfg.mode == "record"
                and (self.cfg.digest_steps is None or st.step in self.cfg.digest_steps)):
            if self._dig_arena is None:
                self._dig_arena = PinnedArena(self.cfg.arena_bytes)
            self._dig_sig, self._dig_first = hashlib.sha256(), self.rec.next_id
        if st.step in self.cfg.snapshot_steps and self.cfg.mode == "record":
            if self._arena is None:
                self._arena = PinnedArena(self.cfg.arena_bytes)
            self._arena.reset()
            self._snap_pending = []
            self._kv_blocks_in_step = []
            if self.cfg.snapshot_roots and self._root_tensors:
                self._snapshot_weights(st)
        return st

    def _snapshot_weights(self, st: _Step) -> None:
        """Every weight and buffer root's spanned bytes, written synchronously as event -1 (before every call), once."""
        assert self.cfg.snapshot_dir is not None
        t0 = time.perf_counter()
        from torch.utils._python_dispatch import _disable_current_modes
        with _disable_current_modes():
            for view, t in self._root_tensors:
                if t.numel():
                    off, nbytes = spanned_bytes(t)
                    sha, fname, wrote = write_once(Path(self.cfg.snapshot_dir), st.step,
                                                   storage_bytes_view(t, off, nbytes).cpu().numpy().tobytes(), self._snap_files)
                    self._snap_bytes += wrote
                    self._snap_index.append({"event": -1, "path": "root", "view": view.to_json(), "dtype": view.dtype,
                                             "shape": list(view.shape), "strides": list(view.strides), "byte_offset": off,
                                             "nbytes": nbytes, "layout": "spanned-storage-bytes", "sha256": sha, "file": fname,
                                             "step": st.step})
        self._root_tensors = []
        self.timing["snapshot_s"] += time.perf_counter() - t0

    def _pin(self, name: str, n: int, dtype: torch.dtype, shape: tuple[int, ...] | None = None) -> torch.Tensor:
        """A (cached, grow-only) pinned host buffer for the async D2H copies of the step facts."""
        shape = shape or (n,)
        need = max(int(np.prod(shape)), 1)
        t = self._pin_cache.get(name)
        if t is None or t.numel() < need or t.dtype != dtype:
            t = torch.empty(need, dtype=dtype, pin_memory=True)
            self._pin_cache[name] = t
        return t[:need].view(*shape)

    def _after_forward(self, st: _Step) -> None:
        """Host-side facts + async D2H copies of the buffers the model read (stream-ordered after the forward)."""
        try:
            live = live_step(self.runner, self.runner_kind)
            n, qsl, nct, req_ids, num_tokens = live.n, live.qsl, live.nct, live.req_ids, live.num_tokens
            nblocks = live.nblocks(0) if live.ngroups else [0] * n
            block_size = live.block_size(0)
            st.facts = {"n": n, "qsl": qsl, "nct": nct, "req_ids": req_ids, "num_tokens": num_tokens, "num_padded": live.num_padded,
                        "prompt_len": live.prompt_len, "nblocks": nblocks, "block_size": block_size,
                        "num_logits": int(live.logits_indices.numel())}
            st.input_ids_view = self.storage.view_of(live.input_ids)
            st.positions_view = self.storage.view_of(live.positions)
            # async D2H of the tiny buffers the model actually read
            ids = self._pin("input_ids", num_tokens, live.input_ids.dtype)
            ids.copy_(live.input_ids[:num_tokens], non_blocking=True)
            pos = self._pin("positions", num_tokens, live.positions.dtype)
            pos.copy_(live.positions[:num_tokens], non_blocking=True)
            li = self._pin("logits_indices", int(live.logits_indices.numel()), live.logits_indices.dtype)
            li.copy_(live.logits_indices, non_blocking=True)
            sm = live.slot_mappings
            if sm:
                first = next(iter(sm.values()))
                st.facts["slot_mapping_layer"] = next(iter(sm.keys()))
                slots = self._pin("slots", num_tokens, first.dtype)
                slots.copy_(first[:num_tokens], non_blocking=True)
            if live.ngroups and n:
                gathered = live.table(0)
                maxb = max(nblocks) if nblocks else 0
                if maxb:
                    bts = self._pin("block_tables", n * maxb, gathered.dtype, (n, maxb))
                    bts.copy_(gathered[:n, :maxb], non_blocking=True)
            # [r8 E-cleanup, hybrid KV cache] several KV-cache groups (vLLM hybrid KV-cache manager; Gemma-2: sliding-window
            # layers vs global layers): every group has its own block tables and slot mapping into the SAME physical KV
            # tensors, and the fields above are group 0's only.  Record every group (+ its layer names, so the fold can
            # address a layer's KV rows by ITS group).  Single-group runs record nothing extra (byte-identical logs).
            ngroups = live.ngroups
            if ngroups > 1 and n:
                try:
                    groups_meta = []
                    kv_groups = self.runner.kv_cache_config.kv_cache_groups
                    for g in range(ngroups):
                        layers = [str(x) for x in getattr(kv_groups[g], "layer_names", [])]
                        nb_g = live.nblocks(g)
                        maxb_g = max(nb_g) if nb_g else 0
                        if maxb_g:
                            gathered_g = live.table(g)
                            bts_g = self._pin(f"block_tables_g{g}", n * maxb_g, gathered_g.dtype, (n, maxb_g))
                            bts_g.copy_(gathered_g[:n, :maxb_g], non_blocking=True)
                        sm_layer = next((ln for ln in layers if sm and ln in sm), None)
                        if sm_layer is not None:
                            slots_g = self._pin(f"slots_g{g}", num_tokens, sm[sm_layer].dtype)
                            slots_g.copy_(sm[sm_layer][:num_tokens], non_blocking=True)
                        groups_meta.append({"layers": layers, "block_size": live.block_size(g),
                                            "nblocks": nb_g, "slot_layer": sm_layer})
                    st.facts["kv_groups"] = groups_meta
                except Exception as e:  # noqa: BLE001 - recorded, never silent: the StepStart then carries `ngroups` EMPTY
                    # groups, so every KV access of the step is Unsupported at resolve (REJECTED) instead of mis-addressed
                    self.errors.append({"where": "after_forward.kv_groups", "step": st.step, "error": repr(e)[:400]})
                    st.facts["kv_groups"] = [{"layers": [], "block_size": block_size, "nblocks": [0] * n, "slot_layer": None,
                                              "error": repr(e)[:400]} for _ in range(ngroups)]
            st.event = torch.cuda.Event()
            st.event.record()
        except Exception as e:  # noqa: BLE001
            self.errors.append({"where": "after_forward", "step": st.step, "error": repr(e)[:400]})
            st.facts.setdefault("error", repr(e)[:400])

    def _after_sample(self, st: _Step, res: Any) -> None:
        try:
            so = res[0] if isinstance(res, tuple) else res
            sampled = so.sampled_token_ids
            st.sampled_view = self.storage.view_of(sampled)
            s2 = sampled.reshape(sampled.shape[0], -1) if sampled.dim() != 2 else sampled
            st.sampled_shape = (int(s2.shape[0]), int(s2.shape[1]))
            host = self._pin("sampled", int(s2.numel()), s2.dtype, st.sampled_shape)
            host.copy_(s2, non_blocking=True)
            if st.event is None:
                st.event = torch.cuda.Event()
            st.event.record()
        except Exception as e:  # noqa: BLE001
            self.errors.append({"where": "after_sample", "step": st.step, "error": repr(e)[:400]})
        if self.drafter is not None:
            # held open for the speculator's propose; closed after it, or at the next execute_model or uninstall without it
            st.awaiting_draft = True
            return
        self._close_step(st)

    def _close_step(self, st: _Step) -> None:
        st.awaiting_draft = False
        st.wall_s = time.perf_counter() - st.t_wall0
        if self.cfg.digest_dir is not None and self.cfg.mode == "record":
            self._close_digests(st)
        if st.step in self.cfg.snapshot_steps and self.cfg.mode == "record":
            self._flush_snapshots(st)
        # the step is complete; it is written out at the next step start (or at close)
        self._cur = None
        self._pending = st
        self.step_index += 1
        # non-snapshot steps: the deferred write happens at the next execute_model; keep the buffer

    def _end_timing_only(self, st: _Step) -> None:
        """The overhead ladder's rungs (a)/(b): no facts, no events; only the per-step timing."""
        st.wall_s = time.perf_counter() - st.t_wall0
        self.step_times.append({"step": st.step, "forward_s": st.forward_s, "sample_s": st.sample_s, "wall_s": st.wall_s,
                                "num_reqs": len(st.facts.get("sched_req_ids", [])), "events": 0, "snapshots": 0})
        self._cur = None
        self.step_index += 1

    def _finalize_pending(self) -> None:
        st = self._pending
        if st is None:
            return
        self._pending = None
        t0 = time.perf_counter()
        try:
            if st.event is not None:
                st.event.synchronize()
            self._emit_step(st)
        except Exception as e:  # noqa: BLE001
            self.errors.append({"where": "finalize", "step": st.step, "error": repr(e)[:400]})
            # still write what we have so the log stays parseable
            self._write(Note("step finalisation failed", {"step": st.step, "error": repr(e)[:400]}))
            for ev in st.events:
                self._write(ev)
            self._write(StepEnd(st.step, st.forward_s, st.sample_s))
        st.events = []
        if self.writer is not None:
            self.writer.flush()
        self.timing["flush_s"] += time.perf_counter() - t0

    def _emit_step(self, st: _Step) -> None:
        f = st.facts
        if "n" not in f:
            raise RuntimeError(f"no step facts: {f.get('error')}")
        n, qsl, nct, req_ids = f["n"], f["qsl"], f["nct"], f["req_ids"]
        num_tokens = f["num_tokens"]
        ids = self._pin_cache["input_ids"][:num_tokens].tolist()
        pos_dev = self._pin_cache["positions"][:num_tokens].tolist()
        rows: list[tuple[str, int]] = []
        positions: list[int] = []
        for i in range(n):
            for k in range(int(qsl[i]), int(qsl[i + 1])):
                rows.append((req_ids[i], int(nct[i] + (k - qsl[i]))))
                positions.append(int(nct[i] + (k - qsl[i])))
        if pos_dev != positions:
            st.events.insert(0, Note("device positions differ from host-derived positions", {"step": st.step, "device": pos_dev[:8], "host": positions[:8]}))
            positions = [int(p) for p in pos_dev]
            rows = [(r, p) for (r, _), p in zip(rows, positions)]
        seq_lens = {req_ids[i]: int(nct[i] + (qsl[i + 1] - qsl[i])) for i in range(n)}
        num_computed = {req_ids[i]: int(nct[i]) for i in range(n)}
        nblocks = f["nblocks"]
        block_tables: dict[str, list[int]] = {}
        if max(nblocks, default=0) and "block_tables" in self._pin_cache:
            bt_host = self._pin_cache["block_tables"][: n * max(nblocks)].view(n, max(nblocks)).tolist()
            for i in range(n):
                block_tables[req_ids[i]] = [int(b) for b in bt_host[i][: nblocks[i]]]
        else:
            block_tables = {rid: [] for rid in req_ids}
        slot_mapping = self._pin_cache["slots"][:num_tokens].tolist() if "slots" in self._pin_cache and "slot_mapping_layer" in f else []
        nl = f["num_logits"]
        logits_indices = [int(x) for x in self._pin_cache["logits_indices"][:nl].tolist()]
        logits_rows = [(req_ids[i], int(nct[i] + (qsl[i + 1] - qsl[i]) - 1)) for i in range(n)]
        if len(logits_indices) != len(logits_rows):
            logits_rows = [rows[j] if 0 <= j < len(rows) else ("?", -1) for j in logits_indices]
        prompt_len = f["prompt_len"]
        phases = {"prefill" if p < prompt_len.get(r, 0) else "decode" for r, p in rows}
        phase_hint = phases.pop() if len(phases) == 1 else "mixed"
        kv_groups: list[dict] | None = None
        if f.get("kv_groups"):
            # [r8 E-cleanup, hybrid KV cache] one entry per KV-cache group (see `_after_forward`)
            kv_groups = []
            for g, meta in enumerate(f["kv_groups"]):
                nb_g = meta["nblocks"]
                tables: dict[str, list[int]] = {rid: [] for rid in req_ids}
                key = f"block_tables_g{g}"
                if max(nb_g, default=0) and key in self._pin_cache:
                    host: Any = self._pin_cache[key][: n * max(nb_g)].view(n, max(nb_g)).tolist()   # a list here, a tensor for the sampled ids
                    for i in range(n):
                        tables[req_ids[i]] = [int(b) for b in host[i][: nb_g[i]]]
                skey = f"slots_g{g}"
                sm_g = [int(s) for s in self._pin_cache[skey][:num_tokens].tolist()] if meta.get("slot_layer") and skey in self._pin_cache else []
                entry = {"layers": list(meta["layers"]), "block_size": int(meta["block_size"]), "block_tables": tables,
                         "slot_mapping": sm_g}
                if meta.get("error"):
                    entry["error"] = meta["error"]
                kv_groups.append(entry)
        start = StepStart(st.step, rows, [int(t) for t in ids], positions, seq_lens, num_computed, block_tables, f["block_size"],
                          [int(s) for s in slot_mapping], logits_rows, logits_indices, n, num_tokens, f["num_padded"],
                          st.input_ids_view, st.positions_view, phase_hint, kv_groups)
        # roots (prompt rows) and links (decode rows)
        roots: list[Root] = []
        links: list[StepLink] = []
        iv = st.input_ids_view
        for row, ((rid, p), tok) in enumerate(zip(rows, ids)):
            if p < prompt_len.get(rid, 0):
                if iv is not None:
                    rv = ViewDesc(iv.alloc, iv.offset + row * (iv.strides[0] if iv.strides else 1), (1,), (1,), iv.dtype, iv.device)
                    roots.append(Root(rv, "prompt_token", f"prompt[{rid}][{p}]", [int(tok)]))
            else:
                src = self._pending_token.get(rid)
                if src is not None and src[2] == p:
                    links.append(StepLink(st.step, row, rid, src[0], "eq", int(src[1])))
                    if int(src[1]) != int(tok):
                        st.events.insert(0, Note("StepLink value != input token", {"step": st.step, "row": row, "request_id": rid,
                                                                                  "link_value": int(src[1]), "input": int(tok)}))
                else:
                    st.events.insert(0, Note("decode row without a known source step", {"step": st.step, "row": row, "request_id": rid,
                                                                                         "position": p, "known": None if src is None else list(src)}))
        # sampled ids
        sampled_ids: list[int] = []
        if st.sampled_shape[0]:
            host = self._pin_cache["sampled"][: st.sampled_shape[0] * st.sampled_shape[1]].view(*st.sampled_shape)
            sampled_ids = capture_draft.per_logits_row(host.tolist(), logits_rows)
        sample_end = SampleEnd(st.step, st.logits_view, sampled_ids, st.sampled_view)
        for i, (rid, p) in enumerate(logits_rows):
            if i < len(sampled_ids) and sampled_ids[i] != capture_draft.REJECTED:
                self._pending_token[rid] = (st.step, sampled_ids[i], p + 1)
        self.sample_ids[st.step] = sampled_ids
        self.step_rows[st.step] = rows
        # write: pending StorageAllocs (views referenced by StepStart / SampleEnd), StepStart, roots, links, the
        # buffered events, then the pending StorageFrees (deaths of this step's temporaries observed after the
        # step's events were buffered -- they must follow the StorageAllocs inside the buffer), SampleEnd, StepEnd
        pending = self.storage.events_pending()
        for e in pending:
            if isinstance(e, StorageAlloc):
                self._write(e)
        self._write(start)
        for r in roots:
            self._write(r)
        for link in links:
            self._write(link)
        for ev in st.events:
            self._write(ev)
        for e in pending:
            if not isinstance(e, StorageAlloc):
                self._write(e)
        self._write(sample_end)
        self._write(StepEnd(st.step, st.forward_s, st.sample_s))
        self.step_times.append({"step": st.step, "num_tokens": num_tokens, "num_reqs": n, "forward_s": st.forward_s,
                                "sample_s": st.sample_s, "wall_s": st.wall_s, "events": len(st.events), "phase": phase_hint,
                                "snapshots": st.n_snap, **({"draft_s": st.draft_s} if self.drafter is not None else {})})

    # ------------------------------------------------------------------ snapshots

    def _after_call(self, eid: int, op: str, args: tuple, kwargs: dict, out: Any) -> None:
        st = self._cur
        if st is not None and self._dig_sig is not None:
            self._digest_call(st, eid, op, args, kwargs, out)
        if st is None or st.step not in self.cfg.snapshot_steps:
            return
        if op in IDENTITY_ALIAS_OPS:      # no new value: its tensors are snapshotted where they are produced or read
            return
        if self.cfg.snapshot_wanted is not None and eid not in self.cfg.snapshot_wanted:
            return
        try:
            from torch.utils._python_dispatch import _disable_current_modes

            cap = self.cfg.snapshot_max_bytes if self.cfg.snapshot_max_bytes_op is None else self.cfg.snapshot_max_bytes_op
            with _disable_current_modes():
                self._snap_struct(eid, "args", args, cap)
                for k, v in kwargs.items():
                    self._snap_struct(eid, f"kwargs.{k}", v, cap)
                self._snap_struct(eid, "outs", out, cap)
        except Exception as e:  # noqa: BLE001
            self.errors.append({"where": "snapshot", "step": st.step, "id": eid, "error": repr(e)[:300]})

    def _after_launch(self, eid: int, fn: str, bound: dict) -> None:
        st = self._cur
        if st is not None and self._dig_sig is not None:
            self._digest_call(st, eid, fn, (), {}, None, bound)
        if st is None or st.step not in self.cfg.snapshot_steps:
            return
        if self.cfg.snapshot_wanted is not None and eid not in self.cfg.snapshot_wanted:
            return
        try:
            from torch.utils._python_dispatch import _disable_current_modes

            with _disable_current_modes():
                for k, v in bound.items():
                    if isinstance(v, torch.Tensor):
                        self._snap_tensor(eid, f"args.{k}", v)
        except Exception as e:  # noqa: BLE001
            self.errors.append({"where": "snapshot-triton", "step": st.step, "id": eid, "error": repr(e)[:300]})

    def _snap_struct(self, eid: int, path: str, x: Any, cap: int | None = None) -> None:
        if isinstance(x, torch.Tensor):
            self._snap_tensor(eid, path, x, cap=cap)
        elif isinstance(x, (list, tuple)):
            for i, v in enumerate(x):
                if isinstance(v, (torch.Tensor, list, tuple)):
                    self._snap_struct(eid, f"{path}[{i}]", v, cap)

    def _snap_tensor(self, eid: int, path: str, t: torch.Tensor, sub: dict | None = None, cap: int | None = None) -> None:
        if self.cfg.snapshot_wanted is not None:
            for wanted in self.cfg.snapshot_wanted.get(eid, {}).get(path, ()):
                self._snap_view(eid, path, t, wanted)
            return
        if t.numel() == 0:
            return
        view = self.storage.view_of(t)
        if view.alloc in self.root_allocs:
            return
        full = self.cfg.snapshot_max_bytes
        cap = full if cap is None else cap
        off, nbytes = spanned_bytes(t)
        why = DEVICE_BACKED if device_backed(t) else None
        if why is None and nbytes > cap:
            nb = self._kv_num_blocks
            bdim = next((d for d, s in enumerate(t.shape) if nb and s == nb), None)
            if bdim is not None and sub is None:
                blocks = self._blocks_in_use()
                lead = [()] if bdim == 0 else [(k,) for k in range(int(t.shape[0]))] if bdim == 1 else None
                if lead is not None and blocks:
                    for leading in lead:
                        for b in blocks:
                            v = t
                            for k in leading:
                                v = v.select(0, k)
                            v = v.select(0, b)
                            self._snap_tensor(eid, path, v, sub={"dim": bdim, "index": list(leading) + [b]}, cap=cap)
                    return
            why = f"spanned bytes {nbytes} > snapshot_max_bytes {cap}"
            if cap != full:
                why += f" (snapshot_max_bytes_op: dispatcher-call event; Triton launch events keep {full})"
        if why is not None:
            self._snap_index.append({"event": eid, "path": path, "view": view.to_json(), "dtype": view.dtype, "shape": list(view.shape),
                                     "skipped": why})
            return
        self._copy(eid, path, t, view, off, nbytes, sub)

    def _snap_view(self, eid: int, path: str, t: torch.Tensor, wanted: Sequence) -> None:
        """Copy the bytes that one view of ``t``'s storage spans, ``wanted`` (`ObserverConfig.snapshot_wanted`): listed as
        that view, or as skipped where the storage does not hold it or the host cannot read it."""
        offset, shape, strides, dtype = wanted
        view = ViewDesc(self.storage.view_of(t).alloc, int(offset), tuple(shape), tuple(strides), str(dtype), str(t.device))
        off = view.offset * view.itemsize
        nbytes = (sum((n - 1) * s for n, s in zip(view.shape, view.strides)) + 1) * view.itemsize if view.numel else 0
        held = int(t.untyped_storage().nbytes())
        why = (DEVICE_BACKED if device_backed(t) else
               f"the view spans bytes {off} to {off + nbytes} of a storage of {held}" if not nbytes or off + nbytes > held else None)
        if why is not None:
            self._snap_index.append({"event": eid, "path": path, "view": view.to_json(), "dtype": view.dtype, "shape": list(view.shape),
                                     "skipped": why})
            return
        self._copy(eid, path, t, view, off, nbytes, None)

    def _copy(self, eid: int, path: str, t: torch.Tensor, view: ViewDesc, off: int, nbytes: int, sub: dict | None) -> None:
        """Copy bytes ``off`` to ``off + nbytes`` of ``t``'s storage to the host, to be written and listed as ``view``."""
        src = storage_bytes_view(t, off, nbytes)
        assert self._arena is not None
        if self._snap_pending and not self._arena.fits(nbytes):
            assert self._cur is not None
            self._flush_snapshots(self._cur)
        host = self._arena.take(nbytes)
        host.copy_(src, non_blocking=True)
        entry = {"event": eid, "path": path, "view": view.to_json(), "dtype": view.dtype, "shape": list(view.shape),
                 "strides": list(view.strides), "byte_offset": off, "nbytes": nbytes, "layout": "spanned-storage-bytes"}
        if sub is not None:
            entry["sub"] = sub
        self._snap_pending.append({"host": host, "entry": entry})
        if self._cur is not None:
            self._cur.n_snap += 1

    # ------------------------------------------------------------------ digests

    def _returns_view(self, op: str) -> bool:
        """Whether ``op`` names an aten call that returns a view of what it was given: no new value."""
        known = self._dig_views.get(op)
        if known is None:
            ns, name, overload = op.split(".", 2) if op.count(".") >= 2 else ("", "", "")
            try:
                known = ns == "aten" and bool(getattr(getattr(torch.ops.aten, name), overload).is_view)
            except (AttributeError, RuntimeError):
                known = False
            self._dig_views[op] = known
        return known

    def _digest_call(self, st: _Step, eid: int, op: str, args: tuple, kwargs: dict, out: Any, bound: dict | None = None) -> None:
        """Take the values call ``eid`` produced (the module's docstring) into the step's digests and its signature."""
        self._dig_sig.update(op.encode())
        if op in IDENTITY_ALIAS_OPS or op.startswith(UNWRITTEN) or self._returns_view(op):
            return
        try:
            from torch.utils._python_dispatch import _disable_current_modes

            with _disable_current_modes():
                if bound is not None:
                    for k, v in bound.items():
                        if isinstance(v, torch.Tensor):
                            self._digest_tensor(eid, f"args.{k}", v)
                    return
                if not op.startswith("aten."):
                    self._digest_struct(eid, "args", args)
                    for k, v in kwargs.items():
                        self._digest_struct(eid, f"kwargs.{k}", v)
                self._digest_struct(eid, "outs", out)
        except Exception as e:  # noqa: BLE001
            self.errors.append({"where": "digest", "step": st.step, "id": eid, "error": repr(e)[:300]})

    def _digest_struct(self, eid: int, path: str, x: Any) -> None:
        if isinstance(x, torch.Tensor):
            self._digest_tensor(eid, path, x)
        elif isinstance(x, (list, tuple)):
            for i, v in enumerate(x):
                if isinstance(v, (torch.Tensor, list, tuple)):
                    self._digest_struct(eid, f"{path}[{i}]", v)

    def _digest_tensor(self, eid: int, path: str, t: torch.Tensor) -> None:
        if t.numel() == 0 or t.untyped_storage().data_ptr() in self._root_ptrs:
            return
        off, nbytes = spanned_bytes(t)
        self._dig_sig.update(b"%s:%s:%s;" % (path.encode(), str(tuple(t.shape)).encode(), str(t.dtype).encode()))
        at = self._dig_paths.setdefault(path, len(self._dig_paths))
        kind = 2 if device_backed(t) else 1 if nbytes > self.cfg.digest_max_bytes else 0
        if kind:
            self._dig_pending.append((eid, at, nbytes, kind))
            return
        arena = self._dig_arena
        assert arena is not None
        if self._dig_pending and not arena.fits(nbytes):
            self._hash_digests()
        host = arena.take(nbytes)
        host.copy_(storage_bytes_view(t, off, nbytes), non_blocking=True)
        self._dig_pending.append((eid, at, nbytes, host))

    def _hash_digests(self) -> None:
        """Wait for the copies so far and hash them: at a step's end, and whenever they fill the pinned arena inside one."""
        t0 = time.perf_counter()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.timing["sync_s"] += (t1 := time.perf_counter()) - t0
        none = bytes(64)
        if self._dig_pool is None:
            self._dig_pool = ThreadPoolExecutor(HASH_THREADS)
        # hashlib hashes a buffer outside the interpreter's lock, so the copies are hashed on threads
        digests = self._dig_pool.map(lambda x: none if isinstance(x[3], int) else hashlib.sha512(x[3].numpy()).digest(),
                                     self._dig_pending)
        for (eid, at, nbytes, host), digest in zip(self._dig_pending, digests):
            self._dig_rows.append((eid, at, host if isinstance(host, int) else 0, nbytes, np.frombuffer(digest, np.uint8)))
        self._dig_pending = []
        assert self._dig_arena is not None
        self._dig_arena.reset()
        self.timing["digest_s"] = self.timing.get("digest_s", 0.0) + time.perf_counter() - t1

    def _close_digests(self, st: _Step) -> None:
        """Write the step's digests out and list the step: its place in the file, its call ids and its signature."""
        if self._dig_sig is None:
            return
        self._hash_digests()
        rows = np.array(self._dig_rows, dtype=DIGEST) if self._dig_rows else np.zeros(0, DIGEST)
        self._dig_file.write(rows.tobytes())
        self._dig_steps.append({"step": st.step, "at": self._dig_written, "n": len(rows), "first": self._dig_first,
                                "next": self.rec.next_id, "signature": self._dig_sig.hexdigest()[:32],
                                "unhashed": int((rows["kind"] != 0).sum()), "bytes": int(rows["nbytes"][rows["kind"] == 0].sum())})
        self._dig_written += len(rows)
        self._dig_rows, self._dig_sig = [], None

    def _blocks_in_use(self) -> list[int]:
        """The KV pages of every request scheduled in the current step (read once per snapshot step from the
        runner's block table, whose staged writes are applied at the start of execute_model; this read synchronises,
        which is allowed in snapshot steps only)."""
        if self._kv_blocks_in_step or self._cur is None:
            return self._kv_blocks_in_step
        try:
            blocks: set[int] = set()
            # [r8 E-cleanup, hybrid KV cache] the pages of EVERY KV-cache group: with several groups the physical tensors
            # are shared and a group-1 layer's rows live in group-1 pages (group 0 alone left them un-snapshotted)
            for table, count in scheduled_block_rows(self.runner, self.runner_kind, self._cur.facts.get("sched_req_ids", [])):
                if count:
                    blocks.update(int(b) for b in table[:count].cpu().tolist())
            self._kv_blocks_in_step = sorted(blocks)
        except Exception as e:  # noqa: BLE001
            self.errors.append({"where": "blocks_in_use", "error": repr(e)[:300]})
            self._kv_blocks_in_step = []
        return self._kv_blocks_in_step

    def _flush_snapshots(self, st: _Step) -> None:
        """Wait for the step's copies and write them out: at a snapshot step's end, and whenever they fill the pinned arena mid-step."""
        assert self._arena is not None and self.cfg.snapshot_dir is not None
        t0 = time.perf_counter()
        torch.cuda.synchronize()
        self.timing["sync_s"] += (t1 := time.perf_counter()) - t0
        for item in self._snap_pending:
            entry = item["entry"]
            sha, fname, wrote = write_once(Path(self.cfg.snapshot_dir), st.step, item["host"].numpy().tobytes(), self._snap_files)
            self._snap_bytes += wrote
            entry.update(sha256=sha, file=fname, step=st.step)
            self._snap_index.append(entry)
        self._snap_pending = []
        self._arena.reset()
        self.timing["snapshot_s"] += time.perf_counter() - t1

    def _write_snapshot_index(self) -> None:
        assert self.cfg.snapshot_dir is not None
        index = {"schema": CAPTURE_SNAPSHOTS_SCHEMA, "layout": "spanned-storage-bytes",
                 "note": "file = raw bytes of the storage range [byte_offset, byte_offset+nbytes) the view spans, "
                         "copied D2H stream-ordered right after the call; content-addressed (sha256) so identical "
                         "bytes share a file; 'sub' = sub-view (dim, index) of an oversize KV-cache tensor",
                 "steps": sorted(self.cfg.snapshot_steps), "total_bytes": self._snap_bytes, "snapshot_max_bytes": self.cfg.snapshot_max_bytes,
                 "snapshot_max_bytes_op": self.cfg.snapshot_max_bytes_op, "entries": self._snap_index}
        (Path(self.cfg.snapshot_dir) / "snapshots.json").write_text(json.dumps(index, separators=(",", ":")))

