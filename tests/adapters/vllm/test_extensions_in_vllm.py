"""The plugin serves and replays the `Extensions` its settings name: a pin, a site and a build given from outside are
armed and hooked in vLLM's process, and a name that is no importable `Extensions` is refused before anything is armed."""

from __future__ import annotations

import dataclasses
import json
import os
import tomllib
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest

from verity_vllm import configuration as C
from verity_vllm.configuration import Configuration
from verity_vllm.errors import Refused
from verity_vllm.extensions import DEFAULT
from verity_vllm.pins import Pin
from verity_vllm.recorder import arming, plugin
from verity_vllm.recorder.api import Recording
from verity_vllm.recorder.builds.v2_runner import V2Runner
from verity_vllm.recorder.hooks import HookSite

BUILD = C.load(next(iter(tomllib.loads(C.SUPPORTED.read_text())))).build.vllm


class Thing:
    def pinned(self, x: int) -> int:
        return x + 1

    def recorded(self, x: int) -> int:
        return x + 1


def triple(configuration: Configuration) -> Mapping[str, Callable[[Any], Any]]:
    return {"toy-pin": lambda original: lambda self, x: 3 * original(self, x)}


class OutsideApi(V2Runner):
    """vLLM's V2 runner, recording at one site of this file's."""

    def wrappers(self, recording: Recording) -> Mapping[str, Callable[[Any], Any]]:
        return {"toy-record": lambda original: lambda self, x: 5 * original(self, x)}


PIN = Pin(name="toy", roles=("toy-pin",), environment=(), wrappers=f"{__name__}:triple", why="a stand-in")
OUTSIDE = dataclasses.replace(
    DEFAULT, pins=(PIN,), builds={BUILD: OutsideApi()},
    sites=(HookSite(build=BUILD, role="toy-pin", module=__name__, attribute="Thing.pinned", kind="pin"),
           HookSite(build=BUILD, role="toy-record", module=__name__, attribute="Thing.recorded", kind="around")))


def setting(store: Path, extensions: str) -> dict[str, str]:
    return {plugin.ENV: json.dumps({"configuration": next(iter(tomllib.loads(C.SUPPORTED.read_text()))),
                                    "store": str(store), "every_steps": 2, "extensions": extensions})}


def test_the_plugin_arms_and_hooks_the_extensions_its_setting_names(tmp_path: Path) -> None:
    stop = plugin.record(setting(tmp_path, f"{__name__}:OUTSIDE"))
    assert stop is not None
    try:
        assert (Thing().pinned(1), Thing().recorded(1)) == (6, 10)
    finally:
        stop()
    assert (Thing().pinned(1), Thing().recorded(1)) == (2, 2)


@pytest.mark.parametrize("name", ["no_such_module:X", f"{__name__}:MISSING", f"{__name__}:Thing", "no colon"])
def test_extensions_that_are_not_an_importable_extensions_are_refused(tmp_path: Path, name: str) -> None:
    with pytest.raises(Refused, match="configuration-malformed: VERITY_VLLM_RECORD: extensions"):
        plugin.record(setting(tmp_path, name))
    assert Thing().pinned(1) == 2


def test_a_second_engines_process_arms_the_extensions_its_setting_names_and_records_nothing(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    name = next(iter(tomllib.loads(C.SUPPORTED.read_text())))
    monkeypatch.setenv(arming.REPLAY, json.dumps({"configuration": name, "extensions": f"{__name__}:OUTSIDE"}))
    disarm = arming.replay(os.environ)
    assert disarm is not None
    try:
        assert (Thing().pinned(1), Thing().recorded(1)) == (6, 2)
        arming.replaying(os.environ, C.load(name), OUTSIDE)
        with pytest.raises(Refused, match="setting-mismatch: VERITY_VLLM_REPLAY names"):
            arming.replaying(os.environ, C.load(name), DEFAULT)
    finally:
        disarm()
    assert Thing().pinned(1) == 2 and arming.replay({}) is None
    monkeypatch.setenv(plugin.ENV, setting(tmp_path, f"{__name__}:OUTSIDE")[plugin.ENV])
    with pytest.raises(Refused, match="configuration-malformed: VERITY_VLLM_RECORD beside VERITY_VLLM_REPLAY"):
        plugin.register()
    assert Thing().pinned(1) == 2


@pytest.mark.parametrize("value", [None, 1, "false", []])
def test_deferred_requires_an_explicit_boolean(tmp_path: Path, value: Any) -> None:
    env = setting(tmp_path, f"{__name__}:OUTSIDE")
    env[plugin.ENV] = json.dumps(json.loads(env[plugin.ENV]) | {"deferred": value})
    with pytest.raises(Refused, match="configuration-malformed"):
        plugin.record(env)
