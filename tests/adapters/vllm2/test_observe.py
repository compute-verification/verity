"""The observer on CPU tensors: which launches it records, how it names them and their arguments, what it keeps, and
that it refuses a missing hook site. A Triton launch needs a GPU and is not run here."""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest
import torch

from verity_vllm2.errors import Refused
from verity_vllm2.kernels.kernel import Entry
from verity_vllm2.recorder import hooks
from verity_vllm2.replay.observe import Observer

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
    site = lambda role, attribute, kind: hooks.HookSite(build=BUILD, role=role, module=MODULE,  # noqa: E731
                                                        attribute=attribute, kind=kind)
    monkeypatch.setattr(hooks, "SITES", (site("forward", "forward", "phase"), site("entry", "entry", "entry"),
                                         site("verity_observe.twice", "body", "reenter")))
    return module


def test_launches_in_order_named_by_schema(fixture: types.ModuleType) -> None:
    """Views and an uninitialized allocation are not observed; a Python entry is one launch with nothing inside it
    observed; a re-entered op is observed as its body's launch; an in-place write names the storage it writes."""
    a, b = torch.ones(2, 3), torch.ones(3, 2)
    with Observer(BUILD, 0, ()) as observer:
        fixture.forward(a, b)
    seen = observer.launches()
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
    with Observer(BUILD, 0, ((1, "self", False), (1, "self", True))) as observer:
        fixture.forward(a, b)
    before, after = observer.read(1, "self", False), observer.read(1, "self", True)
    assert before.dtype == np.uint32 and before.shape == (4,)
    assert np.array_equal(before.view(np.float32), np.full(4, 3.0, np.float32))
    assert np.array_equal(after.view(np.float32), np.full(4, 4.0, np.float32))
    with pytest.raises(Refused, match="unsupplied"):
        observer.read(0, "return", True)


def test_outside_a_phase_nothing_is_observed_and_sites_are_restored(fixture: types.ModuleType) -> None:
    original = fixture.forward
    with Observer(BUILD, 0, ()) as observer:
        torch.mm(torch.ones(2, 2), torch.ones(2, 2))
        fixture.entry(torch.ones(2, 2))
    assert observer.launches() == ()
    assert fixture.forward is original


def test_a_missing_site_is_refused_before_anything_is_wrapped(fixture: types.ModuleType,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    original = fixture.forward
    monkeypatch.setattr(hooks, "SITES", (*hooks.SITES, hooks.HookSite(build=BUILD, role="gone", module=MODULE,
                                                                      attribute="gone", kind="entry")))
    with pytest.raises(Refused, match="hook-site-missing"):
        Observer(BUILD, 0, ()).__enter__()
    assert fixture.forward is original


def test_a_triton_run_without_grid_and_warmup_is_refused(fixture: types.ModuleType,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    import verity_vllm2.replay.observe as O

    fixture.Jit = type("Jit", (), {"run": lambda self, *args, **kwargs: None})
    monkeypatch.setattr(O, "TRITON", (MODULE, "Jit.run"))
    with pytest.raises(Refused, match="hook-site-missing: .*takes no grid and warmup"):
        Observer(BUILD, 0, ()).__enter__()
