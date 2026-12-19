"""The engine's launches on one rank as observed: dispatcher ops, Triton launches and the build's Python entries."""

from __future__ import annotations

import functools
import importlib
import inspect
import weakref
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from types import TracebackType
from typing import Any

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from ..errors import Refused
from ..kernels.kernel import Entry
from ..recorder.hooks import HookSite
from .align import Observed, Storage, planned
from .torch_ops import ALLOCATIONS
from .values import Moment

_WORDS = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}
_UNNAMED = (torch.device, torch.layout, torch.memory_format)


@dataclass
class _Frame:
    """A launch in progress: its place among the launches, what it keeps of its arguments from before it ran, and
    whether a launch observed inside it stands for it."""

    index: int
    before: dict[str, np.ndarray] = field(default_factory=dict)
    inner: bool = False


class Observer:
    """While entered on rank ``rank``, records in order each launch that computes inside a phase of ``sites`` (one
    build's), marking each made outside every pass of ``sites`` (`Observed.outside`; with no pass site, a phase is
    one), and copies each argument at each moment ``keep`` names; ``triton`` is the module and attribute every
    direct Triton launch passes, with its arguments, grid and options. Refused ``hook-site-missing`` on entry where a
    site is not on the installed vLLM, before anything is wrapped.

    A dispatcher op is spelled ``namespace.name.overload``, a Triton launch by its function's module and qualified name,
    a Python entry by its site's module and attribute. An argument is named as the op's schema or the function's
    signature names it, a returned value ``return``, an item of a list, tuple or dict ``name.key``. Views,
    uninitialized allocations and ops that write no tensor are not observed; an op with a re-entry site is observed as
    the launches its registered body makes; a dispatcher op inside which a launch is observed is observed as that
    launch alone; inside a Python entry nothing but the entry is observed. A moment's launch counts only the observed
    operations that compute inside a pass (`align.planned`), so it is the index of the planned launch it aligns with."""

    def __init__(self, sites: Sequence[HookSite], triton: tuple[str, str], rank: int, keep: Collection[Moment]) -> None:
        self._sites, self._triton, self._rank, self._keep = sites, triton, rank, frozenset(keep)
        self._launches: list[Observed] = []
        self._computed = 0
        self._kept: dict[Moment, np.ndarray] = {}
        self._frames: list[_Frame] = []
        self._active = 0
        self._passes = 0
        self._whole = True
        self._entries = 0
        self._reenter: dict[str, Callable[..., Any]] = {}
        self._computes: dict[Any, bool] = {}
        self._allocations: dict[int, tuple[int, weakref.ref[Any]]] = {}
        self._numbered = 0
        self._restore: list[Callable[[], None]] = []

    def __enter__(self) -> Observer:
        sites = [s for s in self._sites if s.kind in ("phase", "pass", "entry", "reenter")]
        if not any(s.kind == "phase" for s in sites):
            raise Refused("hook-site-missing", "the build names no phase the replay observes")
        found = {(s.module, s.attribute): _resolve(s.module, s.attribute) for s in sites}
        self._whole = not any(s.kind == "pass" for s in sites)
        run_owner, run = _resolve(*self._triton)
        if not {"grid", "warmup"} <= set(inspect.signature(run).parameters):
            raise Refused("hook-site-missing", f"{'.'.join(self._triton)} takes no grid and warmup")
        for s in sites:
            owner, original = found[s.module, s.attribute]
            if s.kind == "reenter":
                self._reenter[s.role] = original
                continue
            wrapper = self._phase(original) if s.kind == "phase" else self._pass(original) if s.kind == "pass" else \
                self._entry(f"{s.module}.{s.attribute}", original)
            self._swap(owner, s.attribute.rpartition(".")[2], wrapper)
        self._swap(run_owner, self._triton[1].rpartition(".")[2], self._launch(run))
        return self

    def __exit__(self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None) -> None:
        while self._restore:
            self._restore.pop()()

    @property
    def keep(self) -> frozenset[Moment]:
        return self._keep

    def launches(self) -> tuple[Observed, ...]:
        return tuple(self._launches)

    def read(self, launch: int, argument: str, end: bool) -> np.ndarray:
        """Argument ``argument`` of launch ``launch`` as it was when the launch began (``end`` False) or ended: words of
        its element's width, in its shape. Refused ``values-unavailable`` for a moment not kept."""
        kept = self._kept.get((launch, argument, end))
        if kept is None:
            raise Refused("values-unavailable", f"rank {self._rank}: argument {argument} of launch {launch} at its "
                                        f"{'end' if end else 'start'} was not kept")
        return kept

    def storage(self, tensor: torch.Tensor) -> Storage:
        """``tensor`` as a view of its allocation, allocations numbered from 1 as this observer first sees each."""
        held = tensor.untyped_storage()
        seen = self._allocations.get(held.data_ptr())
        if seen is None or seen[1]() is not held:
            self._numbered += 1
            seen = (self._numbered, weakref.ref(held))
            self._allocations[held.data_ptr()] = seen
        return Storage(allocation=seen[0], offset=int(tensor.storage_offset()), shape=tuple(tensor.shape),
                       strides=tuple(tensor.stride()), dtype=str(tensor.dtype).removeprefix("torch."))

    def _swap(self, owner: Any, name: str, wrapper: Callable[..., Any]) -> None:
        original = owner.__dict__[name] if isinstance(owner, type) else getattr(owner, name)
        setattr(owner, name, wrapper)
        self._restore.append(lambda: setattr(owner, name, original))

    def _phase(self, original: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(original)
        def phase(*args: Any, **kwargs: Any) -> Any:
            if self._active:
                return original(*args, **kwargs)
            self._active += 1
            try:
                with _Mode(self):
                    return original(*args, **kwargs)
            finally:
                self._active -= 1
        return phase

    def _pass(self, original: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(original)
        def within(*args: Any, **kwargs: Any) -> Any:
            self._passes += 1
            try:
                return original(*args, **kwargs)
            finally:
                self._passes -= 1
        return within

    def _entry(self, symbol: str, original: Callable[..., Any]) -> Callable[..., Any]:
        signature = inspect.signature(original)

        @functools.wraps(original)
        def entry(*args: Any, **kwargs: Any) -> Any:
            if not self._active or self._entries:
                return original(*args, **kwargs)
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            self._entries += 1
            try:
                return self._observe(symbol, Entry.PYTHON, dict(bound.arguments), lambda: original(*args, **kwargs))
            finally:
                self._entries -= 1
        return entry

    def _launch(self, run: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(run)
        def launch(jit: Any, *args: Any, grid: Any, warmup: bool, **kwargs: Any) -> Any:
            if warmup or not self._active or self._entries:
                return run(jit, *args, grid=grid, warmup=warmup, **kwargs)
            signature = inspect.signature(jit.fn)
            bound = signature.bind(*args, **{k: v for k, v in kwargs.items() if k in signature.parameters})
            bound.apply_defaults()
            named = dict(bound.arguments)
            shape = grid(named) if callable(grid) else grid
            made: list[Any] = []
            self._observe(f"{jit.fn.__module__}.{jit.fn.__qualname__}", Entry.TRITON, named,
                          lambda: made.append(run(jit, *args, grid=grid, warmup=warmup, **kwargs)),
                          warps=lambda: _warps(made[0], kwargs),
                          grid=tuple(int(g) for g in (shape if isinstance(shape, list | tuple) else (shape,))))
            return made[0]
        return launch

    def _dispatch(self, func: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        if self._entries:
            return func(*args, **kwargs)
        name = f"{func.namespace}.{func._schema.name.split('::')[-1]}"
        body = self._reenter.get(name)
        if body is not None:
            with _Mode(self):
                return body(*args, **kwargs)
        if not self._computing(func, name):
            return func(*args, **kwargs)
        named = {a.name: v for a, v in zip(func._schema.arguments, args)} | kwargs
        return _defined(self._observe(f"{name}.{func._overloadname or 'default'}", Entry.DISPATCHER, named,
                                      lambda: func(*args, **kwargs)))

    def _computing(self, func: Any, name: str) -> bool:
        known = self._computes.get(func)
        if known is None:
            schema = func._schema
            writes = any(a.alias_info is not None and a.alias_info.is_write for a in schema.arguments)
            known = (not func.is_view and name not in ALLOCATIONS
                     and (writes or any("Tensor" in str(r.type) for r in schema.returns)))
            self._computes[func] = known
        return known

    def _observe(self, symbol: str, entry: Entry, named: Mapping[str, Any], run: Callable[[], Any],
                 warps: Callable[[], int | None] = lambda: None, grid: tuple[int, ...] = ()) -> Any:
        for outer in self._frames:
            outer.inner = True
        frame = _Frame(index=self._computed)
        outside = not self._whole and not self._passes
        before = dict(_tensors(named))
        frame.before = {a: _copy(t) for a, t in before.items() if (frame.index, a, False) in self._keep}
        self._frames.append(frame)
        try:
            out = run()
        finally:
            self._frames.pop()
        if frame.inner:
            return out
        tensors = before | dict(_tensors({"return": out}))
        observed = Observed(symbol=symbol, entry=entry, constants=dict(_constants(named)), warps=warps(), grid=grid,
                            arguments={a: self.storage(t) for a, t in tensors.items()}, outside=outside)
        self._launches.append(observed)
        if planned(observed):
            self._computed += 1
            for argument, words in frame.before.items():
                self._kept[frame.index, argument, False] = words
            for argument, tensor in tensors.items():
                if (frame.index, argument, True) in self._keep:
                    self._kept[frame.index, argument, True] = _copy(tensor)
        return out


class _Mode(TorchDispatchMode):
    def __init__(self, observer: Observer) -> None:
        super().__init__()
        self.observer = observer

    def __torch_dispatch__(self, func: Any, types: Any, args: tuple[Any, ...] = (),
                           kwargs: dict[str, Any] | None = None) -> Any:
        return self.observer._dispatch(func, args, kwargs or {})


def _resolve(module: str, attribute: str) -> tuple[Any, Any]:
    """The object holding ``attribute`` (dotted within ``module``) and its value. Refused ``hook-site-missing``."""
    try:
        owner: Any = importlib.import_module(module)
        *path, name = attribute.split(".")
        for part in path:
            owner = getattr(owner, part)
        return owner, getattr(owner, name)
    except (ImportError, AttributeError) as e:
        raise Refused("hook-site-missing", f"{module}.{attribute}: {e}") from e


def _items(name: str, value: Any) -> dict[str, Any] | None:
    if isinstance(value, list | tuple):
        return {f"{name}.{i}": v for i, v in enumerate(value)}
    if isinstance(value, dict):
        return {f"{name}.{k}": v for k, v in value.items()}
    return None


def _tensors(named: Mapping[str, Any]) -> Iterator[tuple[str, torch.Tensor]]:
    for name, value in named.items():
        items = _items(name, value)
        if isinstance(value, torch.Tensor):
            yield name, value
        elif items is not None:
            yield from _tensors(items)


def _constants(named: Mapping[str, Any]) -> Iterator[tuple[str, int | bool | str]]:
    """Every argument that is no tensor: an int, bool or str as it is, a float as its repr, a dtype by name, the items
    of a list, tuple or dict each by itself; a device, layout or memory format not at all; any other object by its
    type's name."""
    for name, value in named.items():
        if type(value).__name__ == "constexpr":
            value = value.value
        items = _items(name, value)
        if value is None or isinstance(value, (torch.Tensor, *_UNNAMED)):
            continue
        if isinstance(value, bool | int | str):
            yield name, value
        elif isinstance(value, float):
            yield name, repr(value)
        elif isinstance(value, torch.dtype) or type(value).__module__.startswith("triton"):
            yield name, str(value).removeprefix("torch.")
        elif items is not None:
            yield from _constants(items)
        else:
            yield name, f"<{type(value).__qualname__}>"


def _copy(tensor: torch.Tensor) -> np.ndarray:
    words = tensor.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().copy()
    return words.view(_WORDS[tensor.element_size()]).reshape(tuple(tensor.shape))


def _warps(kernel: Any, options: Mapping[str, Any]) -> int | None:
    warps = getattr(getattr(kernel, "metadata", None), "num_warps", options.get("num_warps"))
    return None if warps is None else int(warps)


def _defined(out: Any) -> Any:
    """A ``Tensor[]`` return with undefined slots reaches a dispatch mode as ``None``s, which the dispatcher cannot take
    back: each goes back as an empty tensor, which the caller discards."""
    if not (isinstance(out, list) and any(x is None for x in out) and any(isinstance(x, torch.Tensor) for x in out)):
        return out
    device = next(x.device for x in out if isinstance(x, torch.Tensor))
    return [torch.empty(0, device=device) if x is None else x for x in out]
