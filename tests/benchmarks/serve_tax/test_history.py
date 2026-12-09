"""The engine-history probe's comparison of an arm with the fresh engine's."""
from __future__ import annotations

import history as H


def pt(step, n, *layers):
    return {"after_step": step, "n_tokens": n,
            "layers": [{"name": name, "digest": "".join(blocks), "blocks": list(blocks)} for name, blocks in layers]}


def test_versus_names_the_first_differing_token_its_step_and_the_first_differing_layer_and_block():
    base = {"tokens": [1, 2, 3, 4], "logprobs": [[[1, -0.1]], [[2, -0.2]], [[3, -0.3]], [[4, -0.4]]],
            "emitted": [{"step": 1, "ids": [1]}, {"step": 2, "ids": [2, 3]}, {"step": 3, "ids": [4]}],
            "points": [pt(1, 640, ("l0", "ab"), ("l1", "cd")), pt(2, 641, ("l0", "ab"), ("l1", "cd"))]}
    arm = {"tokens": [1, 2, 9, 4], "logprobs": [[[1, -0.1]], [[2, -0.25]], [[9, -0.3]], [[4, -0.4]]],
           "emitted": [{"step": 1, "ids": [1]}, {"step": 2, "ids": [2, 9]}, {"step": 3, "ids": [4]}],
           "points": [pt(1, 640, ("l0", "ab"), ("l1", "cd")), pt(2, 641, ("l0", "ab"), ("l1", "cx"))]}
    v = H.versus(base, arm)
    assert (v["tokens_equal"], v["first_position"], v["first_step"], v["first_logprob_position"]) == (False, 2, 2, 1)
    assert [p["first"] for p in v["points"]] == [None, {"layer": "l1", "block": 1}]
    assert H.versus(base, base)["tokens_equal"] and H.versus(base, {**base, "tokens": [1, 2]})["first_position"] == 2


def test_points_at_another_token_count_are_not_compared():
    base = {"tokens": [1], "emitted": [], "points": [pt(1, 640, ("l0", "a"))]}
    arm = {"tokens": [1], "emitted": [], "points": [pt(1, 641, ("l0", "b"))]}
    assert H.versus(base, arm)["points"] == []
