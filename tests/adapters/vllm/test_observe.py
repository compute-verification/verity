"""The observer on CPU tensors: which launches it records, how it names them and their arguments, what it keeps, and
that it refuses a missing hook site. A Triton launch needs a GPU and is not run here."""

from __future__ import annotations

import sys
import types
from typing import Any

import numpy as np
import pytest
import torch

from verity_vllm.errors import Refused
from verity_vllm.kernels.kernel import Entry
from verity_vllm.recorder.builds.v2_runner import V2Runner
from verity_vllm.recorder.hooks import HookSite
from verity_vllm.replay.observe import Observer

BUILD = "test-build"
MODULE = "verity_observe_fixture"


@torch.library.custom_op("verity_observe::twice", mutates_args=())
def twice(x: torch.Tensor) -> torch.Tensor:
    return x * 2


def _body(x: torch.Tensor) -> torch.Tensor:
    return torch.mul(x, 2)


def _entry(x: torch.Tensor, scale: float = 0.5) -> torch.Tensor:
    return torch.mm(x, x) * scale


@pytest.fixture
def fixture(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    module = types.ModuleType(MODULE)

    def forward(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        c = torch.mm(a, b)
        c.view(-1).add_(1.0)
        torch.empty(4)
        return module.entry(c) + twice(c)

    module.forward, module.entry, module.body = forward, _entry, _body
    monkeypatch.setitem(sys.modules, MODULE, module)
    return module


def site(role: str, attribute: str, kind: Any) -> HookSite:
    return HookSite(build=BUILD, role=role, module=MODULE, attribute=attribute, kind=kind)


SITES = (site("forward", "forward", "phase"), site("entry", "entry", "entry"), site("verity_observe.twice", "body", "reenter"))


def observer(keep: Any = (), sites: tuple[HookSite, ...] = SITES, triton: tuple[str, str] = V2Runner.triton) -> Observer:
    return Observer(sites, triton, 0, keep)


def test_launches_in_order_named_by_schema(fixture: types.ModuleType) -> None:
    """Views and an uninitialized allocation are not observed; a Python entry is one launch with nothing inside it
    observed; a re-entered op is observed as its body's launch; an in-place write names the storage it writes."""
    a, b = torch.ones(2, 3), torch.ones(3, 2)
    with observer() as o:
        fixture.forward(a, b)
    seen = o.launches()
    assert [(o.symbol, o.entry) for o in seen] == [
        ("aten.mm.default", Entry.DISPATCHER), ("aten.add_.Tensor", Entry.DISPATCHER),
        (f"{MODULE}.entry", Entry.PYTHON), ("aten.mul.Tensor", Entry.DISPATCHER), ("aten.add.Tensor", Entry.DISPATCHER)]
    mm, add, entry = seen[0], seen[1], seen[2]
    assert set(mm.arguments) == {"self", "mat2", "return"}
    assert add.arguments["self"].allocation == mm.arguments["return"].allocation
    assert add.arguments["self"].shape == (4,) and mm.arguments["return"].shape == (2, 2)
    assert entry.constants == {"scale": "0.5"} and set(entry.arguments) == {"x", "return"}


def test_keeps_the_moments_asked(fixture: types.ModuleType) -> None:
    """An in-place launch's argument is kept as it was before and after the launch, as words of its element's width."""
    a, b = torch.ones(2, 3), torch.ones(3, 2)
    with observer(((1, "self", False), (1, "self", True))) as o:
        fixture.forward(a, b)
    before, after = o.read(1, "self", False), o.read(1, "self", True)
    assert before.dtype == np.uint32 and before.shape == (4,)
    assert np.array_equal(before.view(np.float32), np.full(4, 3.0, np.float32))
    assert np.array_equal(after.view(np.float32), np.full(4, 4.0, np.float32))
    with pytest.raises(Refused, match="values-unavailable"):
        o.read(0, "return", True)


def test_an_address_taken_again_numbers_a_new_allocation() -> None:
    """Two empty storages share the null address; the allocation seen after them is a third, not the second again."""
    o = observer()
    a, b, c = torch.empty(0), torch.empty(0), torch.empty(4)
    assert [o.storage(t).allocation for t in (a, b, c)] == [1, 2, 3]


def test_launches_outside_every_pass_are_marked(fixture: types.ModuleType) -> None:
    """With a pass site, a launch of the phase outside it is marked outside and counts in no moment."""
    fixture.inner = lambda c: torch.mm(c, c)
    fixture.forward = lambda a, b: fixture.inner(torch.mm(a, b)) * 3

    with observer(((0, "self", False),), (*SITES, site("pass", "inner", "pass"))) as o:
        fixture.forward(torch.ones(2, 3), torch.ones(3, 2))
    assert [(x.symbol, x.outside) for x in o.launches()] == [
        ("aten.mm.default", True), ("aten.mm.default", False), ("aten.mul.Tensor", True)]
    assert o.read(0, "self", False).shape == (2, 2)


def test_outside_a_phase_nothing_is_observed_and_sites_are_restored(fixture: types.ModuleType) -> None:
    original = fixture.forward
    with observer() as o:
        torch.mm(torch.ones(2, 2), torch.ones(2, 2))
        fixture.entry(torch.ones(2, 2))
    assert o.launches() == ()
    assert fixture.forward is original


@pytest.mark.parametrize("sites, detail", [((*SITES, site("gone", "gone", "entry")), "gone"),
                                           (SITES[1:], "names no phase")])
def test_a_missing_site_is_refused_before_anything_is_wrapped(fixture: types.ModuleType, sites: Any,
                                                              detail: str) -> None:
    original = fixture.forward
    with pytest.raises(Refused, match=f"hook-site-missing: .*{detail}"):
        observer(sites=sites).__enter__()
    assert fixture.forward is original


def test_a_triton_run_without_grid_and_warmup_is_refused(fixture: types.ModuleType) -> None:
    fixture.Jit = type("Jit", (), {"run": lambda self, *args, **kwargs: None})
    with pytest.raises(Refused, match="hook-site-missing: .*takes no grid and warmup"):
        observer(triton=(MODULE, "Jit.run")).__enter__()


def test_detach_in_place_does_not_shift_the_next_kept_launch() -> None:
    """Replay dispatch explicitly because CPU autograd can handle detach_ above the dispatch mode."""
    o = observer(((0, "self", True),))
    x = torch.ones(2)
    o._dispatch(torch.ops.aten.detach_.default, (x,), {})
    o._dispatch(torch.ops.aten.add_.Tensor, (x, torch.ones(2)), {})
    assert [op.symbol for op in o.launches()] == ["aten.detach_.default", "aten.add_.Tensor"]
    assert np.array_equal(o.read(0, "self", True).view(np.float32), [2, 2])
