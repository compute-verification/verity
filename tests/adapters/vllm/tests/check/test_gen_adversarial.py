"""Minimal failing tests for the holes found by mutating the fold's OUTPUT
through the patterns — the lever an untrusted adapter author holds — over the trusted record (the synthetic `consistent_toy`:
log + snapshots derived from the GENUINE Program + toy weights).

Every hole test is `xfail(strict=True)`: it fails today (that is the hole) and XPASSes — the suite reports it — when the
integrator closes it.  The premises (what the harness relies on) and the deterministic rejections are asserted positively.
Harness: `tests/replay/adversarial.py`.
"""
from __future__ import annotations

import pytest

from tests.replay import adversarial as G


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    rec = G.ToyRecord(tmp_path_factory.mktemp("adv_snaps"))
    try:
        rec.bake()
        yield rec
    finally:
        rec.restore()


def _mutated(rec, mid: str, **kw):
    mut = rec.catalogue()[mid]
    prof, state = G.mutate_profile(rec.profile, mut.target, mut.rewrite, weight_field=mut.weight_field)
    r = rec.fold(prof)
    assert G.hits(state) > 0 or mut.weight_field is not None, f"{mid}: the mutation never fired"
    return r, mut


# ---------------------------------------------------------------------------------------------------------
# premises
# ---------------------------------------------------------------------------------------------------------


def test_premise_mutating_pattern_is_an_ordinary_pattern(toy):
    """The hostile profile is a `Profile` whose patterns return ordinary `Group`s: nothing in the fold distinguishes it."""
    r, _ = _mutated(toy, "M01")
    assert r.errors == [] and len(r.instances) == len(toy.genuine.instances)
    assert r.digest != toy.genuine.digest                     # the Program changed


# ---------------------------------------------------------------------------------------------------------
# deterministic rejections (the report's premises)
# ---------------------------------------------------------------------------------------------------------


def test_swallowed_without_rewiring_is_an_unresolved_read(toy):
    mut = toy.catalogue()["M03b"]
    prof, _ = G.mutate_profile(toy.profile, mut.target, mut.rewrite)
    with pytest.raises(Exception, match="unresolved read"):
        toy.fold(prof)


def test_extra_operand_on_an_existing_spec_is_a_fold_error(toy):
    mut = toy.catalogue()["M04"]
    prof, _ = G.mutate_profile(toy.profile, mut.target, mut.rewrite)
    with pytest.raises(Exception, match="2 operands for 1 parameters"):
        toy.fold(prof)
