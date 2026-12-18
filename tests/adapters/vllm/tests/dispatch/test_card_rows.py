"""Compiled for a card, the served step binds only that card's dispatch rows: every Definition a step binds that some row names is
named by a row of the card's own architecture, and every operation the card has no row for is a gap naming it."""
from __future__ import annotations

import json
from collections import defaultdict

import pytest

from verity_vllm.compiler.served_needs import Request, ServedNeeds
from verity_vllm.dispatch import dispatch
from verity_vllm.dispatch.cards import target_card, target_tokens
from verity_vllm.dispatch.target_profile import TargetProfile
from verity_vllm.models.dense_generic import HF_CONFIG_DIR

CONFIG = json.loads((HF_CONFIG_DIR / "GLM53.config.json").read_text())
#: a decode step of one request drafting three, and of two requests at a launch of eight
STEPS = ([Request(3000, 4, 3, 2)], [Request(3000, 4, 3, 2), Request(5000, 4, 3, 2)])


def _owners() -> dict[str, set[str]]:
    """Each Definition's name -> the architectures of the rows naming it."""
    owners: dict[str, set[str]] = defaultdict(set)
    for row in dispatch.ROWS:
        for name in (*row.calls, *row.variants):
            owners[dispatch.resolve(name).name].add(row.arch)
    return owners


@pytest.mark.parametrize("token", sorted(target_tokens()))
def test_a_cards_step_binds_its_own_rows_or_names_the_gap(token):
    tp = TargetProfile(card=target_card(token)["sku"], batch_invariant=False)
    needs = ServedNeeds(CONFIG, world=8, rank=0, target=tp, capture_sizes=(1, 2, 4, 8), k=3)
    owners, borrowed, unnamed = _owners(), [], []
    for requests in STEPS:
        for n in needs.step(requests, needs.launch(len(requests))):
            if n.gap:
                if "dispatch row" in n.gap and tp.sm_arch not in n.gap:
                    unnamed.append((n.route, n.gap))
            elif n.route in owners and not owners[n.route] & {tp.sm_arch, "*"}:
                borrowed.append((n.id, sorted(owners[n.route])))
    assert not borrowed, f"{token} ({tp.sm_arch}) binds other cards' rows: {borrowed}"
    assert not unnamed, f"{token} ({tp.sm_arch}) has gaps naming another architecture: {unnamed}"
