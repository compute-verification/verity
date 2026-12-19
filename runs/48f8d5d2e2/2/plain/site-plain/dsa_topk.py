"""The DSA indexer's top-k at the integration's vLLM pin, made a function of its inputs: a vLLM general plugin (`register`,
entry point group ``vllm.general_plugins``, run in every process whose path holds the site `site` wrote) that, with
``VERITY_DSA_TOPK=canonical``, wraps vLLM's four indexer top-k ops (`OPS`) so that after each call's fast kernel the rows
past ``k`` keys are rewritten in their canonical form (`reference`), on the device, before attention reads them.

vLLM's kernels write a row of ``n <= k`` keys as ``0, 1, ..., n - 1`` and then ``-1``, the same every run, and this
leaves those rows untouched (no kernel runs when no row of the call can be longer than ``k``). A longer row's kernels
place the selected indices with shared-memory atomics, so their order varies run to run, and they admit the keys tied at
the k-th score in atomic order, so the set can vary too; the sparse attention then sums over the keys in that order.
The canonical row's selection is the registered relation's top-k set (`op_circuits.registry.dsa_topk`'s
``topk_set``, which ``DsaTopKLongRow`` checks), and its order is ascending:

- each score's key is the fast kernels' own, ``convert_to_uint32_v2`` of its 32 bits, here as the signed integer of the
  same order (`ordered`): ``-0`` below ``+0``, a positive NaN above ``+inf`` and a negative one below ``-inf``;
- the selection is the ``k`` first indices under (key descending, index ascending), so a tie at the k-th key goes to
  the smaller indices;
- the output is the selection in ascending index order, ``k`` indices, each relative to its row's first key.

The device pass of a call of at most two rows a multiprocessor (a decode step's, a prefill chunk's) is one launch
(``sort_row``). For a row past `EXACT_KEYS` keys it takes the fast kernel's selection ``S`` and ``tau``, the
smallest key in it, and counts the row's keys at or above ``tau`` in one read. When ``S`` is ``k`` distinct indices of
the row and that count is ``k``, ``S`` is exactly the keys at or above ``tau`` and every other key is below them: no tie
crosses the k-th key, ``S`` is the canonical selection, and the pass sorts it in place. It flags every other row:
those with a repeated or out-of-range index, a wrong set, or a tie across the k-th key, however the selector broke the
tie. A flagged row, a shorter row and every row of a larger call take the exact pass (in the same launch under
``sort_row``). The exact pass reads the row once more, writes the keys at
or above ``tau`` in ascending order and counts them, then checks the candidate (``#{key > tau} < k <= #{key >= tau}``):
with no tie across the k-th key the row stands as written; with one, the row is written again from the counts; a row
whose candidate fails (it isn't the k-th key) is selected again by bisection over the keys (or, with ``fast=False``,
refinement). Every way the output is the row's canonical one. Rows of
``n > k`` keys are a prefill's (``top_k_per_row_prefill``: keys ``[start, end)`` of the gathered row) or a decode's (the
three decode selectors: keys ``[0, length)``).

``VERITY_DSA_TOPK=canonical-ext`` with ``VERITY_DSA_TOPK_EXT=DIR`` runs, on a device ``DIR`` holds a build for, vLLM's
selectors made canonical (`extension`, built by ``build_ext.py``) in place of the prefill and decode selectors, with no
pass after them, and ``canonical`` elsewhere.

``VERITY_DSA_TOPK=stock-rebuilt`` with ``VERITY_DSA_TOPK_EXT=DIR`` is not canonical: it routes ``cooperative_topk`` alone,
on a device ``DIR`` holds a build for, to vLLM's own, unmodified, compiled for that device (``build_ext.py --stock``), and
wraps nothing else (`route_stock`): stock vLLM on a card the pin's wheel holds no ``cooperative_topk`` image for.

``VERITY_DSA_TOPK_LOG=DIR`` keeps, per process, ``DIR/dsa_topk.PID.json`` (`log_to`), from the plugin's load on and
whatever ends the process: each op's calls and canonicalizing launches as of its last call, and the rows rewritten,
those with a tie across the k-th key, and those bisected or refined, as its devices counted them when they were last read.
"""
from __future__ import annotations

import atexit
import json
import math
import os
import shutil
import struct
import types
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

ENV = "VERITY_DSA_TOPK"
LOG_ENV = "VERITY_DSA_TOPK_LOG"
#: the canonical selectors' build directory (`build_ext`), read under `EXT_MODE`
EXT_ENV = "VERITY_DSA_TOPK_EXT"
#: each mode gives the same output
MODES = {"canonical": {}, "canonical-refine": {"fast": False}, "canonical-bisect": {"fast": False, "refine": False},
         "canonical-ext": {}}
#: the mode whose prefill and decode selectors are the canonical selectors' own (`extension`) on a device they are
#: built for, and ``canonical``'s elsewhere
EXT_MODE = "canonical-ext"
#: the canonical selectors' op namespace and the ops of `OPS` they replace
EXT_NAME = "verity_dsa_topk"
#: the mode that routes ``cooperative_topk`` to vLLM's own rebuilt for the device (`route_stock`), and that build's
#: op namespace (``build_ext.py --stock``)
STOCK_MODE = "stock-rebuilt"
STOCK_NAME = "verity_dsa_topk_stock"
#: an op each build's library defines, by its namespace: whether the library is loaded
LIBRARY_OP = {EXT_NAME: "persistent_topk", STOCK_NAME: "cooperative_topk"}
EXT_OPS = ("top_k_per_row_prefill", "persistent_topk", "cooperative_topk")
#: `dsa_topk_kernels`' kernels `Canon.run` launches
KERNELS = ("sort_row", "canon_row", "count_seg", "emit_seg", "fix_find", "fix_count", "fix_emit")
#: the indexer's top-k ops at the pin, under ``torch.ops._C``
OPS = ("top_k_per_row_prefill", "top_k_per_row_decode", "persistent_topk", "cooperative_topk")
#: rows_bisected and rows_refined both count rows whose candidate failed; rows_flagged, the rows ``sort_row`` left to
#: the exact pass
STATS = ("rows_long", "rows_tied", "rows_bisected", "rows_refined", "rows_flagged")
#: `dsa_topk_kernels.HROW`
HIST_WORDS = 2048 + 1024 + 1
#: a segment of a row (a call of few rows splits each over programs) is at least this many keys
SEG_MIN_KEYS = 8192
#: keys a program reads at a time (32 to 2**14: canon_row reads 32-key words, and two block counts share an int32), and
#: its warps
BLOCK = 1024
NUM_WARPS = 8
#: a ``sort_row`` program's warps (its sort of k indices sets its time), and the keys it counts at a time
FAST_WARPS = 16
COUNT_BLOCK = 4096
#: under ``sort_row`` a row of at most this many keys takes the exact pass directly: one read costs less than a count
#: and a sort there
EXACT_KEYS = 16384
#: programs a multiprocessor should get before a row is split
FILL = 2
#: under `log_to`, the devices' counters are read (a device sync) once this many calls have passed since their last read
ROWS_EVERY = 4096
#: where `steps_to` keeps each step's counters
STEPS_ENV = "VERITY_DSA_TOPK_STEPS"
#: the model runners whose ``execute_model`` runs a step's forward on its rank, at the pin
RUNNERS = ("vllm.v1.worker.gpu_model_runner", "vllm.v1.worker.gpu.model_runner")
#: the compute capabilities the pin's CUDA 12.9 wheel holds a ``cooperative_topk`` image for: CMakeLists.txt builds it only
#: for arch-specific targets (9.0a, 10.0a, ...) in the wheel's arch list, and an arch-specific image runs on its own
#: capability alone.  vLLM still calls it on any capability 9.0 or above but 12.x (sparse_attn_indexer.py:617-623), where
#: it raises "no kernel image is available" (a B300, 10.3), so the wrapper calls ``persistent_topk`` there, as vLLM does
#: past that gate
COOPERATIVE_CCS = ((9, 0), (10, 0))

INT32_MIN = -(1 << 31)


def ordered(bits: int) -> int:
    """The signed key of a float32's bits (an int32 value): ``convert_to_uint32_v2``'s key minus ``2**31``."""
    return bits ^ 0x7FFFFFFF if bits < 0 else bits


def float_key(v: float) -> int:
    return ordered(struct.unpack("<i", struct.pack("<f", v))[0])


def reference(values: Sequence[float], k: int) -> list[int]:
    """The canonical top-k row of ``values`` (one row's keys, as float32): ``0..n-1`` then ``-1`` up to ``k`` for
    ``n <= k``, else the ``k`` first indices under (key descending, index ascending), in ascending order."""
    n = len(values)
    if n <= k:
        return list(range(n)) + [-1] * (k - n)
    return sorted(sorted(range(n), key=lambda i: (-float_key(values[i]), i))[:k])


def keys(logits: Any) -> Any:
    """`ordered` over a float32 tensor, in torch: an int64 tensor of the keys."""
    import torch

    bits = logits.contiguous().view(torch.int32).to(torch.int64)
    return torch.where(bits < 0, bits ^ 0x7FFFFFFF, bits)


def reference_rows(logits: Any, lo: Any, n: Any, k: int) -> Any:
    """`reference` for each row ``r`` of a float32 tensor (rows x columns) over its keys ``[lo[r], lo[r] + n[r])``
    (``n[r] <= 0``: none), in torch on the tensor's device: an int32 tensor of shape (rows, k)."""
    import torch

    dev = logits.device
    lo = torch.as_tensor(lo, dtype=torch.int64, device=dev).reshape(-1, 1)
    n = torch.as_tensor(n, dtype=torch.int64, device=dev).reshape(-1, 1).clamp(min=0)
    col = torch.arange(logits.shape[1], dtype=torch.int64, device=dev).reshape(1, -1)
    rel = col - lo
    inside = (rel >= 0) & (rel < n)
    comp = torch.where(inside, keys(logits) * (1 << 32) + (0xFFFFFFFF - rel), torch.iinfo(torch.int64).min)
    top = torch.topk(comp, min(k, logits.shape[1]), dim=1).values
    out = torch.full((logits.shape[0], k), -1, dtype=torch.int32, device=dev)
    out[:, :top.shape[1]] = (0xFFFFFFFF - (top & 0xFFFFFFFF)).sort(dim=1).values.to(torch.int32)
    short = torch.arange(k, dtype=torch.int64, device=dev).reshape(1, -1)
    return torch.where(n <= k, torch.where(short < n, short, -1).to(torch.int32), out)


_KERNELS: dict[str, Any] = {}


def kernels() -> dict[str, Any]:
    """The Triton kernels (`dsa_topk_kernels`, beside this file), imported on first use: importing this module needs
    no Triton."""
    if not _KERNELS:
        import importlib.util
        import sys

        spec = importlib.util.spec_from_file_location("dsa_topk_kernels", Path(__file__).with_name("dsa_topk_kernels.py"))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        _KERNELS.update({name: getattr(mod, name) for name in KERNELS})
    return _KERNELS


class Canon:
    """The device pass, and its counters: `run` rewrites the rows of ``out`` (int32, rows x k) longer than ``k`` keys of
    ``logits`` (float32, rows x columns) in place. With ``fast`` a call of at most `fill` rows a multiprocessor is one
    launch (``sort_row``): a row whose selection is exactly the keys at or above its smallest selected key is sorted in
    place, any other row selected again by the exact pass of one program. Any other call takes the exact pass on every
    row, split over segments in five launches when the call has few rows; ``refine=False`` then bisects every row whose
    candidate fails."""

    def __init__(self, seg_min_keys: int = SEG_MIN_KEYS, block: int = BLOCK, num_warps: int | None = None,
                 fill: int = FILL, refine: bool = True, fast: bool = True, count_block: int = COUNT_BLOCK,
                 exact_keys: int = EXACT_KEYS) -> None:
        if not 32 <= block < 1 << 15 or block & (block - 1):
            raise ValueError(f"block: a power of two from 32 to 2**14, not {block}")
        if count_block < 32 or count_block & (count_block - 1):
            raise ValueError(f"count_block: a power of two from 32, not {count_block}")
        self.seg_min_keys, self.block, self.fill = seg_min_keys, block, fill
        self.num_warps = num_warps
        self.refine, self.fast, self.count_block, self.exact_keys = refine, fast, count_block, exact_keys
        self._fine: dict[Any, Any] = {}
        self._ticks: dict[Any, Any] = {}
        self.calls = {op: 0 for op in OPS}
        self.launches: dict[str, int] = {op: 0 for op in OPS}
        #: ``cooperative_topk`` calls run as ``persistent_topk`` (`wrappers`)
        self.rerouted = 0
        #: each op's calls the canonical selectors ran (`extension`), with no pass after them
        self.ext = {op: 0 for op in EXT_OPS}
        #: each device's counters as last read (`read_rows`), and the calls made by then
        self.rows: dict[str, dict[str, int]] = {}
        self.rows_at = 0
        self._stats: dict[Any, Any] = {}
        self._sms: dict[Any, int] = {}
        self._ws: dict[Any, Any] = {}
        #: called at the end of every call, inside a CUDA graph's capture too, so it reads no device (`log_to`)
        self.on_call: Callable[[], None] | None = None

    def note(self, op: str) -> None:
        """Count a call of ``op``, at its end: its launch, if it made one, is counted by now. Under `on_call` the
        devices' counters are read first when `ROWS_EVERY` calls have passed since their last read, outside a CUDA
        graph's capture: a read that falls due inside one is made at the first call after it."""
        self.calls[op] += 1
        if self.on_call is None:
            return
        if sum(self.calls.values()) - self.rows_at >= ROWS_EVERY and not _capturing():
            self.read_rows()
        self.on_call()

    def stats(self, device: Any) -> Any:
        import torch

        if device not in self._stats:
            self._stats[device] = torch.zeros(len(STATS), dtype=torch.int32, device=device)
        return self._stats[device]

    def segments(self, device: Any, rows: int, ncols: int) -> int:
        """Programs per row: one when the rows alone give each multiprocessor `fill` programs, else enough to, each
        segment at least `seg_min_keys` keys."""
        import torch

        if device not in self._sms:
            self._sms[device] = torch.cuda.get_device_properties(device).multi_processor_count
        want = math.ceil(self.fill * self._sms[device] / max(rows, 1))
        return max(1, min(want, math.ceil(ncols / self.seg_min_keys)))

    def run(self, op: str, logits: Any, out: Any, k: int, mode: int, a: Any, b: Any = None, *, rows: int,
            ncols: int, ls0: int, ls1: int, next_n: int = 1) -> None:

        self.launches[op] = self.launches.get(op, 0) + 1
        K = kernels()
        dev = logits.device
        if out.stride(1) != 1:
            raise ValueError(f"{op}: the top-k output's rows must be contiguous, stride {tuple(out.stride())}")
        a = a.reshape(-1)
        b = a if b is None else b
        stats = self.stats(dev)
        seg = self.segments(dev, rows, ncols)
        args = (logits, ls0, ls1, out, out.stride(0), a, b, ncols, next_n)
        fast = self.fast and rows <= self.fill * self._sms[dev]
        const = dict(K=k, KP2=next_pow2(k), BLOCK=self.block, MODE=mode,
                     num_warps=self.num_warps or (FAST_WARPS if fast else NUM_WARPS))
        if fast:
            ticks = self.zeroed(self._ticks, dev, 2 * rows)
            K["sort_row"][(rows, seg)](*args, stats, ticks, seg, self.exact_keys, CB=self.count_block,
                                       HW=logits.is_cuda, **const)
            return
        if seg == 1:
            K["canon_row"][(rows,)](*args, stats, HW=logits.is_cuda, **const)
            return
        ws = self.workspace(dev, rows * (5 * seg + 4))
        fine = self.fine(dev, rows * HIST_WORDS) if self.refine else ws
        K["count_seg"][(rows, seg)](*args, ws, seg, **const)
        const.pop("KP2")
        K["emit_seg"][(rows, seg)](*args, ws, fine, stats, seg, SEGP2=next_pow2(seg), REFINE=self.refine, **const)
        if self.refine:
            for name in ("fix_find", "fix_count", "fix_emit"):
                K[name][(rows, seg)](*args, ws, fine, stats, seg, SEGP2=next_pow2(seg), **const)

    def _stream_key(self, device: Any) -> tuple[Any, int]:
        import torch

        return device, torch.cuda.current_stream(device).cuda_stream if device.type == "cuda" else 0

    def workspace(self, device: Any, words: int) -> Any:
        """An int32 scratch of at least ``words`` for the current stream, kept between calls (a call's kernels are
        ordered on its stream, and each stream has its own)."""
        import torch

        key = self._stream_key(device)
        ws = self._ws.get(key)
        if ws is None or ws.numel() < words:
            ws = self._ws[key] = torch.empty(max(words, 1 << 16), dtype=torch.int32, device=device)
        return ws

    def fine(self, device: Any, words: int) -> Any:
        """The current stream's window tables."""
        return self.zeroed(self._fine, device, words, 1 << 20)

    def zeroed(self, store: dict[Any, Any], device: Any, words: int, least: int = 1 << 16) -> Any:
        """The current stream's int32 table in ``store``, of at least ``words``. Every call leaves it zero, so none
        clears it first."""
        import torch

        key = self._stream_key(device)
        t = store.get(key)
        if t is None or t.numel() < words:
            t = store[key] = torch.zeros(max(words, least), dtype=torch.int32, device=device)
        return t

    def read_rows(self) -> None:
        """Read each device's counters (synchronizes it)."""
        self.rows = {str(d): dict(zip(STATS, s.tolist())) for d, s in self._stats.items()}
        self.rows_at = sum(self.calls.values())

    def record(self, read: bool = True) -> dict[str, Any]:
        """The counters: each op's calls (the times its wrapper ran on the host: a call a CUDA graph replays adds
        rows and no call) and launches, and each device's rows as it had counted them when the process had made
        ``rows_at`` calls. With ``read`` the devices are read first (`read_rows`)."""
        if read:
            self.read_rows()
        return {"pid": os.getpid(), "calls": dict(self.calls), "launches": dict(self.launches), "ext": dict(self.ext),
                "rerouted": self.rerouted, "rows": self.rows, "rows_at": self.rows_at}


def next_pow2(x: int) -> int:
    return 1 << max(int(x) - 1, 0).bit_length()


def _capturing() -> bool:
    import torch

    return bool(torch.cuda.is_current_stream_capturing())


_COOPERATIVE: dict[Any, bool] = {}


def cooperative_built(device: Any) -> bool:
    """Whether the pin's ``cooperative_topk`` has an image for ``device`` (`COOPERATIVE_CCS`); a CPU tensor's device has."""
    if device.type != "cuda":
        return True
    if device not in _COOPERATIVE:
        import torch

        _COOPERATIVE[device] = tuple(torch.cuda.get_device_capability(device)) in COOPERATIVE_CCS
    return _COOPERATIVE[device]


_EXT: dict[Any, Any] = {}


def extension(d: str, name: str = EXT_NAME) -> Callable[[Any], Any]:
    """The ops of build ``name`` (`build_ext`; the canonical selectors by default) for a device: the build of
    ``d/manifest.json`` for its compute capability, loaded on first use and checked by its sha256; None for a device
    none is built for. ValueError where the manifest enters another build's."""
    import hashlib

    manifest = Path(d) / "manifest.json"
    doc = json.loads(manifest.read_text()) if manifest.is_file() else {"name": name, "builds": {}}
    if doc.get("name", EXT_NAME) != name:
        raise ValueError(f"{manifest} enters {doc.get('name')} builds, not {name}")
    builds = doc["builds"]

    def ops(device: Any) -> Any:
        if device.type != "cuda":
            return None
        key = (d, device)
        if key not in _EXT:
            import torch

            major, minor = torch.cuda.get_device_capability(device)
            build = builds.get(f"cc{major}.{minor}")
            if build is None:
                _EXT[key] = None
            else:
                so = Path(d) / build["library"]
                if hashlib.sha256(so.read_bytes()).hexdigest() != build["sha256"]:
                    raise ValueError(f"{so}: not the build {manifest} names (sha256 {build['sha256']})")
                if not hasattr(torch.ops, name) or not hasattr(getattr(torch.ops, name), LIBRARY_OP[name]):
                    torch.ops.load_library(str(so))
                _EXT[key] = getattr(torch.ops, name)
        return _EXT[key]
    return ops


def wrappers(canon: Canon, reals: dict[str, Callable[..., Any]] | None = None,
             ext: Callable[[Any], Any] | None = None) -> dict[str, Callable[[Callable[..., Any]], Callable[..., Any]]]:
    """Each op's wrapper around its real op: the op, then `Canon.run` on its output when a row of the call can be
    longer than its ``k``, then `Canon.note`. ``cooperative_topk`` on a device with no image of it (`cooperative_built`)
    runs ``reals["persistent_topk"]`` at the logits' width instead, the call vLLM makes past its gate. Where ``ext``
    gives a device the canonical selectors' ops (`extension`), each of `EXT_OPS` runs theirs instead, ``persistent_topk``
    for ``cooperative_topk`` as above, with no pass after it. The ops' signatures are the pin's
    (csrc/libtorch_stable/torch_bindings.cpp)."""
    reals = reals or {}

    def own(name: str, logits: Any) -> Any:
        x = ext(logits.device) if ext is not None else None
        if x is not None:
            canon.ext[name] += 1
        return x

    def prefill(real: Callable[..., Any]) -> Callable[..., Any]:
        def top_k_per_row_prefill(logits, row_starts, row_ends, indices, num_rows, stride0, stride1, top_k):
            if (x := own("top_k_per_row_prefill", logits)) is not None:
                x.top_k_per_row_prefill(logits, row_starts, row_ends, indices, num_rows, stride0, stride1, top_k)
                canon.note("top_k_per_row_prefill")
                return
            real(logits, row_starts, row_ends, indices, num_rows, stride0, stride1, top_k)
            if num_rows > 0 and logits.shape[1] > top_k:
                canon.run("top_k_per_row_prefill", logits, indices, top_k, 0, row_starts, row_ends, rows=num_rows,
                          ncols=logits.shape[1], ls0=stride0, ls1=stride1)
            canon.note("top_k_per_row_prefill")
        return top_k_per_row_prefill

    def decode(real: Callable[..., Any]) -> Callable[..., Any]:
        def top_k_per_row_decode(logits, next_n, seq_lens, indices, num_rows, stride0, stride1, top_k):
            real(logits, next_n, seq_lens, indices, num_rows, stride0, stride1, top_k)
            if num_rows > 0 and logits.shape[1] > top_k:
                canon.run("top_k_per_row_decode", logits, indices, top_k, 1 if seq_lens.dim() == 2 else 2, seq_lens,
                          rows=num_rows, ncols=logits.shape[1], ls0=stride0, ls1=stride1, next_n=next_n)
            canon.note("top_k_per_row_decode")
        return top_k_per_row_decode

    def lengths(name: str, bound: Callable[[Any, int], int], hint: bool) -> Callable[..., Any]:
        # hint: the op's max_seq_len bounds every row's length (vLLM passes the batch's longest sequence), so a call
        # whose longest row is at most k keys launches nothing; never trusted while a CUDA graph captures
        def wrap(real: Callable[..., Any]) -> Callable[..., Any]:
            def op(logits, lengths, output, workspace, k, max_seq_len):
                if (x := own(name, logits)) is not None:
                    x.persistent_topk(logits, lengths, output, workspace, k,
                                      logits.shape[1] if name == "cooperative_topk" else max_seq_len)
                    canon.note(name)
                    return
                if name == "cooperative_topk" and not cooperative_built(logits.device):
                    reals["persistent_topk"](logits, lengths, output, workspace, k, logits.shape[1])
                    canon.rerouted += 1
                else:
                    real(logits, lengths, output, workspace, k, max_seq_len)
                ncols = bound(logits, max_seq_len)
                if logits.shape[0] > 0 and ncols > k and not (hint and max_seq_len <= k and not _capturing()):
                    canon.run(name, logits, output, k, 1, lengths, rows=logits.shape[0], ncols=ncols,
                              ls0=logits.stride(0), ls1=logits.stride(1))
                canon.note(name)
            op.__name__ = name
            return op
        return wrap

    return {
        "top_k_per_row_prefill": prefill,
        "top_k_per_row_decode": decode,
        # persistent_topk clamps each length to min(row stride, max_seq_len); vLLM passes the logits' width
        "persistent_topk": lengths("persistent_topk",
                                   lambda x, msl: min(x.shape[1], x.stride(0), max(int(msl), 0)), hint=False),
        "cooperative_topk": lengths("cooperative_topk", lambda x, msl: x.shape[1], hint=True),
    }


def install(ns: Any = None, canon: Canon | None = None, ext: Callable[[Any], Any] | None = None) -> Canon:
    """Wrap each of `OPS` on ``ns`` (default ``torch.ops._C``) with its `wrappers` entry (``ext`` its), which keeps the
    real op's overloads (``.default``) as attributes; an op already wrapped stays as it is, so installing twice wraps
    once. Returns the wrappers' `Canon`."""
    if ns is None:
        import torch

        import vllm._custom_ops  # noqa: F401  (loads the _C ops)

        ns = torch.ops._C
    present = [name for name in OPS if hasattr(ns, name)]
    for name in present:
        fn = getattr(ns, name)
        if isinstance(fn, types.FunctionType) and "dsa_topk_canon" in fn.__dict__:
            return fn.__dict__["dsa_topk_canon"]
    canon = canon or Canon()
    wraps = wrappers(canon, {name: getattr(ns, name) for name in present}, ext)
    for name in present:
        real = getattr(ns, name)
        fn = wraps[name](real)
        fn.dsa_topk_canon = canon  # type: ignore[attr-defined]
        fn.real = real  # type: ignore[attr-defined]
        # under a TorchDispatchMode, torch finds the op's Python overload as torch.ops._C.<name>.<overload>
        for o in getattr(real, "overloads", lambda: [])():
            setattr(fn, o, getattr(real, o))
        setattr(ns, name, fn)
    return canon


def route_stock(ext: Callable[[Any], Any], ns: Any = None) -> None:
    """``cooperative_topk`` on ``ns`` (default ``torch.ops._C``) runs ``ext``'s op of that name (`extension` of a
    ``--stock`` build) on a device it gives one for, and vLLM's own elsewhere; it keeps the real op's overloads as
    attributes. Nothing else is wrapped, and routing twice routes once."""
    if ns is None:
        import torch

        import vllm._custom_ops  # noqa: F401  (loads the _C ops)

        ns = torch.ops._C
    real = getattr(ns, "cooperative_topk", None)
    if real is None or getattr(real, "dsa_topk_stock", False):
        return

    def cooperative_topk(logits, lengths, output, workspace, k, max_seq_len):
        x = ext(logits.device)
        (real if x is None else x.cooperative_topk)(logits, lengths, output, workspace, k, max_seq_len)
    cooperative_topk.dsa_topk_stock = True  # type: ignore[attr-defined]
    cooperative_topk.real = real  # type: ignore[attr-defined]
    for o in getattr(real, "overloads", lambda: [])():
        setattr(cooperative_topk, o, getattr(real, o))
    setattr(ns, "cooperative_topk", cooperative_topk)


def log_to(canon: Canon, d: str) -> None:
    """Keep ``canon``'s record in ``d/dsa_topk.PID.json`` from now on, whatever ends the process: vLLM kills its
    workers, which then run no exit handler. The file is written here and again, in place, at the end of every call,
    by one ``os.pwrite`` of the whole record. Nothing syncs it to the disk: what a process wrote stays once the
    process is gone. So a process killed between two calls leaves its calls and launches as they were and its rows
    as last read (`Canon.note`), and one that exits in order reads the rows once more."""
    path = Path(d) / f"dsa_topk.{os.getpid()}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
    fmt, rows, slots, width = b"", None, 0, 0

    def write(read: bool = False) -> None:
        # the record's text but for its counts changes only with the rows and with an op's first launch: it is made
        # once for each (`fmt`), so that a call encodes its counts alone
        nonlocal fmt, rows, slots, width
        if read:
            canon.read_rows()
        counts = (*canon.calls.values(), *canon.launches.values(), *canon.ext.values())
        if rows is not canon.rows or slots != len(counts):
            rows, slots, rec = canon.rows, len(counts), canon.record(False)
            marks = {k: dict.fromkeys(rec[k], "<count>") for k in ("calls", "launches", "ext")}
            fmt = json.dumps({**rec, **marks}).replace("%", "%%").replace('"<count>"', "%d").encode()
        text = fmt % counts
        width = max(width, len(text))  # a shorter text must leave nothing of a longer one behind it
        os.pwrite(fd, text.ljust(width) + b"\n", 0)

    write()
    tmp.replace(path)  # the file is there only once it holds a record
    canon.on_call = write
    atexit.register(write, True)


class Steps:
    """Each step's counts on each of its devices, kept with no device sync: at a step's start and end a copy of each
    device's counters is queued on its stream (``queue``: the copy into pinned host memory and its event), and the
    step's line is written (``write``) once its end's copy has landed, at a later step's end or at `drain`. A line is
    ``{"step", "tokens", "device", **counts}``, each count named as in `STATS` and the step's own (its end's int32 less
    its start's, modulo 2**32), so work between steps counts in none; a killed process loses the lines of its last
    steps still queued."""

    def __init__(self, canon: Canon, write: Callable[[dict], None], queue: Callable[[Any], tuple[Any, Any]] | None = None) -> None:
        self.canon, self.write, self.queue = canon, write, queue or _queue
        self.step = 0
        self._start: dict[str, Any] = {}
        self._pending: list[tuple[int, int, str, Any, Any, Any]] = []

    def begin(self) -> None:
        """A step that `end` will count starts its forward on this rank."""
        self._start = {str(d): self.queue(s)[0] for d, s in self.canon._stats.items()}

    def end(self, tokens: int) -> None:
        """A step of ``tokens`` scheduled tokens has run its forward on this rank."""
        for device, stats in self.canon._stats.items():
            self._pending.append((self.step, tokens, str(device), self._start.get(str(device)), *self.queue(stats)))
        self._start = {}
        self.step += 1
        self.drain(wait=False)

    def drain(self, wait: bool = True) -> None:
        """Write each queued step's lines in order up to the first whose copy hasn't landed, or, with ``wait``, all."""
        while self._pending and (wait or self._pending[0][5].query()):
            step, tokens, device, start, host, done = self._pending.pop(0)
            if wait:
                done.synchronize()
            before = start.tolist() if start is not None else [0] * len(STATS)
            self.write({"step": step, "tokens": tokens, "device": device,
                        **{n: (b - a) % (1 << 32) for n, a, b in zip(STATS, before, host.tolist())}})


def _queue(stats: Any) -> tuple[Any, Any]:
    import torch

    host = torch.empty(stats.shape, dtype=stats.dtype, pin_memory=True)
    host.copy_(stats, non_blocking=True)
    done = torch.cuda.Event()
    done.record(torch.cuda.current_stream(stats.device))
    return host, done


def step_runner(execute: Callable[..., Any], steps: Steps,
                capturing: Callable[[], bool] = lambda: _capturing()) -> Callable[..., Any]:
    """A model runner's ``execute_model`` between `Steps.begin` and `Steps.end` on a step that scheduled tokens,
    outside a capture and a dummy run: the step's index is its place among them, as the step trace's
    (`verity_vllm.recorder.step_trace`)."""
    def execute_model(self: Any, scheduler_output: Any, *args: Any, **kwargs: Any) -> Any:
        tokens = int(getattr(scheduler_output, "total_num_scheduled_tokens", 0) or 0)
        counted = bool(tokens) and not kwargs.get("dummy_run") and not capturing()
        if counted:
            steps.begin()
        out = execute(self, scheduler_output, *args, **kwargs)
        if counted:
            steps.end(tokens)
        return out
    execute_model.dsa_topk_steps = steps  # type: ignore[attr-defined]
    return execute_model


def steps_to(canon: Canon, d: str, runners: Sequence[Any] | None = None) -> Steps:
    """Keep ``canon``'s counters at each step's end in ``d/dsa_topk_steps.PID.jsonl`` (`Steps`), from now on: a
    header line naming `STATS`, then one appended line a device a step. Each of ``runners`` (default `RUNNERS`' model
    runners that import) has its ``execute_model`` wrapped once (`step_runner`)."""
    import importlib

    path = Path(d) / f"dsa_topk_steps.{os.getpid()}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND)

    def write(line: Any) -> None:
        os.write(fd, json.dumps(line, separators=(",", ":")).encode() + b"\n")

    write({"pid": os.getpid(), "stats": list(STATS)})
    steps = Steps(canon, write)
    if runners is None:
        runners = [importlib.import_module(name).GPUModelRunner for name in RUNNERS if _importable(name)]
    for runner in runners:
        if not hasattr(runner.execute_model, "dsa_topk_steps"):
            runner.execute_model = step_runner(runner.execute_model, steps)
    atexit.register(steps.drain)
    return steps


def _importable(name: str) -> bool:
    import importlib.util

    parts = name.split(".")
    return all(importlib.util.find_spec(".".join(parts[:i])) is not None for i in range(1, len(parts) + 1))


def settings() -> tuple[str, str]:
    """The plugin's two variables, read here only: ``VERITY_DSA_TOPK`` and ``VERITY_DSA_TOPK_LOG`` ("" when unset)."""
    return os.environ.get(ENV, ""), os.environ.get(LOG_ENV, "")


def steps_setting() -> str:
    """``VERITY_DSA_TOPK_STEPS``, read here only ("" when unset)."""
    return os.environ.get(STEPS_ENV, "")


def ext_setting() -> str:
    """``VERITY_DSA_TOPK_EXT``, read here only ("" when unset)."""
    return os.environ.get(EXT_ENV, "")


def register() -> None:
    """The plugin: with ``VERITY_DSA_TOPK`` one of `MODES`, `install` that pass on ``torch.ops._C`` in this process
    (under `EXT_MODE`, with the canonical selectors of ``VERITY_DSA_TOPK_EXT``); with `STOCK_MODE`, `route_stock` to
    the stock build of ``VERITY_DSA_TOPK_EXT``."""
    mode, log = settings()
    if mode in ("", "0"):
        return
    if mode not in (*MODES, STOCK_MODE):
        raise ValueError(f"{ENV}: one of {', '.join(map(repr, (*MODES, STOCK_MODE)))} or unset, not {mode!r}")
    if mode in (EXT_MODE, STOCK_MODE) and not ext_setting():
        raise ValueError(f"{ENV}={mode} reads its build from {EXT_ENV}: set it "
                         f"(adapters/vllm/serving_kernels/dsa_topk/build_ext.py --out DIR"
                         f"{' --stock' if mode == STOCK_MODE else ''})")
    if mode == STOCK_MODE:
        route_stock(extension(ext_setting(), STOCK_NAME))
        return
    ext = extension(ext_setting()) if mode == EXT_MODE else None
    canon = install(canon=Canon(**MODES[mode]), ext=ext)
    if log:
        log_to(canon, log)
    if steps := steps_setting():
        steps_to(canon, steps)


def site(d: Path) -> Path:
    """Add this module to the site directory ``d`` as a vLLM general plugin: a server or replay with ``d`` on its
    ``PYTHONPATH`` (and ``VLLM_PLUGINS`` unset or naming ``verity_dsa_topk``) loads it in every process."""
    d = Path(d)
    info = d / "verity_dsa_topk-0.0.dist-info"
    info.mkdir(parents=True, exist_ok=True)
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: verity-dsa-topk\nVersion: 0.0\n")
    (info / "entry_points.txt").write_text("[vllm.general_plugins]\nverity_dsa_topk = dsa_topk:register\n")
    for name in ("dsa_topk.py", "dsa_topk_kernels.py"):
        shutil.copy(Path(__file__).with_name(name), d / name)
    return d


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 3 or sys.argv[1] != "site":
        raise SystemExit("usage: python dsa_topk.py site DIR")
    print(site(Path(sys.argv[2])))
