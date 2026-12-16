"""`predict.served_needs`: the served engine's decode step under MTP drafting, counted from the advice, against the fold of the
engine's logged calls (`fixtures/served_needs_decode.json`: steps of two and three decoding requests and of one request's first
row, at ranks 0 and 5, each with its advice-level rows and the fold's Calls of each Definition)."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from verity_vllm.engine.profiles.dense_generic import HF_CONFIG_DIR
from verity_vllm.program.frontend.target_profile import TargetProfile
from verity_vllm.program.predict.served_needs import Request, ServedNeeds

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "served_needs_decode.json").read_text())
FOLDS = FIXTURE["folds"]


@pytest.fixture(scope="module")
def needs():
    config = json.loads((HF_CONFIG_DIR / "GLM53.config.json").read_text())
    target = TargetProfile(card="b300-sxm-270gb", batch_invariant=False)
    return {rank: ServedNeeds(config, world=FIXTURE["world"], rank=rank, target=target, capture_sizes=FIXTURE["capture_sizes"],
                              k=FIXTURE["k"]) for rank in sorted({f["rank"] for f in FOLDS})}


def _requests(fold: dict, *, fold_kept: bool) -> list[Request]:
    return [Request(r["start"], r["rows"], r["drafts"], r["fold_kept"] if fold_kept and "fold_kept" in r else r["kept"])
            for r in fold["requests"]]


def _ids(need: Counter) -> Counter:
    return Counter({n.id: c for n, c in need.items() if not n.gap})


@pytest.mark.parametrize("fold", FOLDS, ids=[f"step{f['step']}-rank{f['rank']}" for f in FOLDS])
def test_a_folded_step_needs_what_the_fold_states(needs, fold):
    """Each Definition's Calls at the step's launch equal the fold's, with the kept rows of a finishing request taken from the fold
    where the advice does not state them."""
    S = needs[fold["rank"]]
    assert S.launch(sum(r["rows"] for r in fold["requests"])) == fold["launch"]
    got = S.step(_requests(fold, fold_kept=True), fold["launch"])
    assert [n for n in got if n.gap] == []
    want = Counter(fold["units"])
    mine = _ids(got)
    differ = sorted((k, mine.get(k, 0), want.get(k, 0)) for k in mine.keys() | want.keys() if mine.get(k) != want.get(k))
    assert differ == []


def test_a_finishing_requests_unstated_kept_rows_are_refused_in_place(needs):
    """A request finishing at a step emits fewer tokens than its draft passes continued from: from the advice alone, each later
    draft pass's selected rows of it are one refusal, and every other Call is the fold's."""
    fold = next(f for f in FOLDS if any("fold_kept" in r for r in f["requests"]))
    S, k = needs[fold["rank"]], FIXTURE["k"]
    got = S.step(_requests(fold, fold_kept=False), fold["launch"])
    r = next(r for r in fold["requests"] if "fold_kept" in r)
    assert {(n.route, n.id): c for n, c in got.items() if n.gap} == {
        ("dsa-sparse-mla-rows", f"row{{KEYS={r['start'] + 1}..{r['start'] + r['drafts'] + 1}}}"): k - 1}
    want = Counter(fold["units"])
    unstated = next(i for i in want if i.startswith(f"DsaButterflyRowsPad_v1{{T={r['start'] + r['fold_kept']},"))
    want[unstated] -= k - 1
    mine = _ids(got)
    differ = sorted((i, mine.get(i, 0), want.get(i, 0)) for i in mine.keys() | want.keys() if mine.get(i, 0) != want.get(i, 0))
    assert differ == []


def test_a_request_past_the_drafting_width_refuses_the_step(needs):
    """A prompt's chunk or a resume runs more rows than a drafting request; the step's launch-wide counts read them, so it needs
    nothing but the refusal of each such request."""
    S = needs[0]
    got = S.step([Request(44890, 6, 5, 3), Request(76480, 66, 0, 1)], S.launch(72))
    assert {(n.route, n.id, n.exists): c for n, c in got.items()} == {("served-prefill", "rows{ROWS=66,KEYS=76546}", "no"): 1}
    assert all(n.gap for n in got)
