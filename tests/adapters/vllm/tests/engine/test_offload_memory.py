"""`engine.offload_memory`: where the driver refuses to register the offload's host memory, the memory stays pageable and
the engine starts; every other failure of vLLM's `pin_tensor` stands, and so does a registration that succeeds."""
from __future__ import annotations

import types

import pytest

from verity_vllm.engine import offload_memory as M


def _site(name: str, pinned: list, error: str | None = None) -> types.ModuleType:
    """A stand-in for one of vLLM's modules that pin the offload's host memory: its `pin_tensor` pins ``tensor`` or
    raises ``error`` as vLLM's does."""
    module = types.ModuleType(name)

    def pin_tensor(tensor):
        if error is not None:
            raise RuntimeError(error)
        pinned.append((name, tensor))

    module.pin_tensor = pin_tensor
    return module


@pytest.fixture
def clean():
    M.uninstall()
    yield
    M.uninstall()


def test_a_refused_registration_leaves_the_memory_pageable_in_both_sites(clean):
    pinned: list = []
    sites = [_site(s, pinned, "cudaHostRegister failed: cudaError.???") for s in M.SITES]
    originals = [s.pin_tensor for s in sites]
    assert not M.installed()
    M.install(sites)
    assert M.installed()
    for site in sites:
        assert site.pin_tensor("host memory") is None
    assert pinned == []
    M.uninstall()
    assert not M.installed() and [s.pin_tensor for s in sites] == originals
    with pytest.raises(RuntimeError, match="cudaHostRegister failed"):
        sites[0].pin_tensor("host memory")


def test_a_registration_the_driver_takes_is_vllms_own(clean):
    pinned: list = []
    sites = [_site(s, pinned) for s in M.SITES]
    M.install(sites)
    for site in sites:
        site.pin_tensor("host memory")
    assert pinned == [(s, "host memory") for s in M.SITES]


def test_any_other_failure_stands(clean):
    sites = [_site(s, [], "out of memory while cudaHostRegister failed") for s in M.SITES]
    M.install(sites)
    for site in sites:
        with pytest.raises(RuntimeError, match="out of memory"):
            site.pin_tensor("host memory")


def test_it_installs_once_a_process(clean):
    first = [_site(s, [], "cudaHostRegister failed: 1") for s in M.SITES]
    again = [_site(s, [], "cudaHostRegister failed: 1") for s in M.SITES]
    assert M.install(first) is M.install(again)
    with pytest.raises(RuntimeError):
        again[0].pin_tensor("host memory")
