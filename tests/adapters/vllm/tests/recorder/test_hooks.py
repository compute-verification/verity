"""`recorder.hooks`: every patch uninstalls to exactly what the owner held."""
from __future__ import annotations

import importlib
import sys
import types
from typing import Any

import pytest

from verity_vllm.recorder import hooks


class Runner:
    def execute_model(self, x):
        return ("runner", x)

    def sample(self, x):
        return ("sample", x)


class Settings:
    """Stores attributes outside its ``__dict__``, like torch's config proxies."""

    def __init__(self) -> None:
        object.__setattr__(self, "_store", {"level": "0"})

    def __getattr__(self, name):
        try:
            return self._store[name]
        except KeyError:
            raise AttributeError(name) from None

    def __setattr__(self, name, value) -> None:
        self._store[name] = value

    def __delattr__(self, name) -> None:
        del self._store[name]


def test_inherited_method_is_inherited_again() -> None:
    r = Runner()
    p = hooks.patch(r, "execute_model", lambda x: ("wrapped", x))
    assert r.execute_model(1) == ("wrapped", 1) and p.prior is hooks.ABSENT
    assert p.original.__func__ is Runner.execute_model
    p.uninstall()
    assert "execute_model" not in vars(r) and r.execute_model(1) == ("runner", 1)
    p.uninstall()                                            # idempotent
    assert "execute_model" not in vars(r)


def test_own_attribute_is_the_same_object_again() -> None:
    orig = Runner.sample
    mod: Any = types.ModuleType("fake_vllm_layer")
    fn = mod.tensor_model_parallel_all_reduce = lambda x: x
    with hooks.Hooks() as h:
        h.patch(Runner, "sample", lambda self, x: None)
        h.wrap(mod, "tensor_model_parallel_all_reduce", lambda o: (lambda x: o(x) * 2))
        assert mod.tensor_model_parallel_all_reduce(3) == 6 and Runner().sample(0) is None
        assert len(h.entries) == 2
    assert vars(Runner)["sample"] is orig and vars(mod)["tensor_model_parallel_all_reduce"] is fn
    assert h.entries == ()


def test_stacked_patches_unwind_to_the_original() -> None:
    r: Any = Runner()
    r.sample = own = lambda x: ("own", x)
    h = hooks.Hooks()
    h.wrap(r, "sample", lambda o: (lambda x: ("outer", o(x))))
    h.wrap(r, "sample", lambda o: (lambda x: ("outermost", o(x))))
    assert r.sample(1) == ("outermost", ("outer", ("own", 1)))
    h.uninstall()
    assert vars(r)["sample"] is own


def test_attribute_kept_outside_dict_is_set_back_by_value() -> None:
    s = Settings()
    p = hooks.patch(s, "level", "1")
    assert p.by_value and s.level == "1"
    p.uninstall()
    assert s.level == "0"
    q = hooks.patch(s, "fresh", 5)
    q.uninstall()
    assert not hasattr(s, "fresh")


def test_missing_attribute_is_missing_again() -> None:
    mod = types.ModuleType("m")
    with hooks.patched(mod, "_manager", object()):
        assert hasattr(mod, "_manager")
    assert not hasattr(mod, "_manager")


def test_patched_restores_on_error_and_live_lists_what_is_installed() -> None:
    before = hooks.live()
    r = Runner()
    with pytest.raises(RuntimeError), hooks.patched(r, "sample", None) as p:
        assert hooks.live() == (*before, p)
        raise RuntimeError
    assert "sample" not in vars(r) and hooks.live() == before


def test_appended_hook_leaves_the_list() -> None:
    def hook(name, t):
        return None

    other = [len]
    lst = [print, *other]
    with hooks.Hooks() as h:
        h.append(lst, hook)
        h.append(lst, hook)
        assert lst.count(hook) == 2
    assert lst == [print, *other]


def test_a_service_stops_before_the_patches_it_serves_and_keeps_its_counters() -> None:
    log: list[str] = []

    def start() -> int:
        log.append("start")
        return 7

    def stop(handle: int) -> dict[str, int]:
        log.append(f"stop {handle}")
        return {"answered": 3}

    r = Runner()
    before = hooks.live()
    with hooks.Hooks(tag="pous:band-chain/d12/v1") as h:
        h.wrap(r, "sample", lambda o: (lambda x: ("decoded", o(x))))
        s = h.service("responder", start, stop)
        assert log == ["start"] and s.handle == 7 and s.tag == h.tag
        assert hooks.live(h.tag) == (h.entries[0], s) and hooks.live("pouw:ncp-v1") == ()
        assert r.sample(1) == ("decoded", ("sample", 1))
    assert log == ["start", "stop 7"] and s.result == {"answered": 3} and "sample" not in vars(r) and hooks.live() == before
    s.uninstall()
    assert log == ["start", "stop 7"]


@pytest.fixture
def site(tmp_path, monkeypatch, request):
    """A module importable by name and not yet imported."""
    name = f"at_import_{request.node.name.removeprefix('test_')[:40]}"
    (tmp_path / f"{name}.py").write_text("VALUE = 1\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        yield name
    finally:
        sys.modules.pop(name, None)


def test_at_import_runs_once_when_the_module_is_imported_and_imports_nothing_itself(site) -> None:
    seen: list = []
    with hooks.Hooks(tag="at-import") as h:
        armed = h.at_import(site, lambda m: seen.append(m.VALUE))
        assert site not in sys.modules and seen == [] and sys.meta_path[0] is armed.finder
        assert hooks.live("at-import") == (armed,) and h.entries == (armed,)
        importlib.import_module(site)
        assert seen == [1] and not armed.installed and armed.finder not in sys.meta_path
        assert hooks.live("at-import") == ()
        del sys.modules[site]
        importlib.import_module(site)
        assert seen == [1]


def test_at_import_runs_now_for_an_imported_module_and_uninstall_disarms_one_still_waiting(site) -> None:
    module = importlib.import_module(site)
    seen: list = []
    assert hooks.at_import(site, seen.append) is None and seen == [module]
    del sys.modules[site]
    with hooks.Hooks(tag="at-import") as h:
        armed = h.at_import(site, seen.append)
    assert armed is not None and not armed.installed and armed.finder not in sys.meta_path
    assert hooks.live("at-import") == ()
    importlib.import_module(site)
    assert seen == [module]


def test_an_entry_that_fails_to_uninstall_does_not_keep_the_others() -> None:
    r = Runner()
    before = hooks.live()
    h = hooks.Hooks()
    h.wrap(r, "sample", lambda o: o)

    def stop(handle):
        raise RuntimeError("stuck")

    h.service("responder", lambda: None, stop)
    with pytest.raises(RuntimeError, match="stuck"):
        h.uninstall()
    assert "sample" not in vars(r) and h.entries == () and hooks.live() == before


def _tagged(tag: str):
    return lambda o: (lambda x: (tag, o(x)))


def test_an_inner_patch_refuses_to_come_off_under_another_components_patch() -> None:
    """The out-of-order uninstall that used to drop the outer wrapper silently (it stopped running while `live()` listed
    it) and bring the inner one back once both were off: it is refused, and nothing changes."""
    r = Runner()
    before = hooks.live()
    inner, outer = hooks.Hooks(tag="inner"), hooks.Hooks(tag="outer")
    pi = inner.wrap(r, "sample", _tagged("inner"))
    po = outer.wrap(r, "sample", _tagged("outer"))
    with pytest.raises(RuntimeError, match=r"refused to uninstall Hooks\(tag='inner'\): the patch of a Runner\.sample "
                                           r"\(value .*, tag 'outer'\) was installed on its patch of a Runner\.sample"):
        inner.uninstall()
    with pytest.raises(RuntimeError, match=r"refused to uninstall the patch of a Runner\.sample .*tag 'inner'.*tag 'outer'"):
        pi.uninstall()
    assert r.sample(1) == ("outer", ("inner", ("sample", 1)))
    assert pi.installed and inner.entries == (pi,) and hooks.live() == (*before, pi, po)
    outer.uninstall()
    assert r.sample(1) == ("inner", ("sample", 1)) and hooks.live() == (*before, pi)
    inner.uninstall()
    assert "sample" not in vars(r) and r.sample(1) == ("sample", 1) and hooks.live() == before


def test_a_refused_uninstall_leaves_every_entry_of_the_component_on() -> None:
    log: list[str] = []
    r, s = Runner(), Settings()
    a, b = hooks.Hooks(tag="a"), hooks.Hooks(tag="b")
    a.wrap(r, "execute_model", _tagged("a"))
    a.wrap(r, "sample", _tagged("a"))
    a.patch(s, "level", "1")
    a.service("responder", lambda: log.append("start"), lambda handle: log.append("stop"))
    b.patch(s, "level", "2")
    entries = a.entries
    with pytest.raises(RuntimeError, match=r"the patch of a Settings\.level \(value str, tag 'b'\)"):
        a.uninstall()
    assert a.entries == entries and log == ["start"] and s.level == "2"
    assert r.execute_model(1) == ("a", ("runner", 1)) and r.sample(1) == ("a", ("sample", 1))
    b.uninstall()
    a.uninstall()
    assert log == ["start", "stop"] and s.level == "0" and not vars(r) and a.entries == ()


def test_two_components_on_one_attribute_unwind_in_order() -> None:
    r = Runner()
    before = hooks.live()
    with hooks.Hooks(tag="inner") as inner:
        inner.wrap(r, "sample", _tagged("inner"))
        with hooks.Hooks(tag="outer") as outer:
            outer.wrap(r, "sample", _tagged("outer"))
            assert r.sample(1) == ("outer", ("inner", ("sample", 1))) and hooks.live() == (*before, *inner.entries, *outer.entries)
        assert r.sample(1) == ("inner", ("sample", 1)) and hooks.live() == (*before, *inner.entries)
    assert "sample" not in vars(r) and hooks.live() == before
