"""The engine-history probe's comparison of an arm with the fresh engine's."""
from __future__ import annotations

from types import SimpleNamespace as NS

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
    assert v["first_emitted_count_step"] is None
    fewer = {**base, "emitted": [{"step": 1, "ids": [1]}, {"step": 2, "ids": [2]}, {"step": 3, "ids": [3, 4]}]}
    assert H.versus(base, fewer)["first_emitted_count_step"] == 2 and H.versus(base, fewer)["tokens_equal"]
    assert [p["first"] for p in v["points"]] == [None, {"layer": "l1", "block": 1}]
    assert H.versus(base, base)["tokens_equal"] and H.versus(base, {**base, "tokens": [1, 2]})["first_position"] == 2


def test_the_batch_is_the_first_request_and_those_that_arrived_before_it_finished():
    w = {"requests": [{"engine_id": "a", "before_step": 0}, {"engine_id": "b", "before_step": 2},
                      {"engine_id": "c", "before_step": 5}],
         "steps": [{"step": s, "finished": ["a"] if s == 3 else []} for s in range(7)]}
    assert [r["engine_id"] for r in H.mates(w)] == ["a", "b"]


class Engine:
    """Each request emits one token a step until its ``max_tokens``."""

    def __init__(self):
        self.left, self.got, self.added = {}, {}, []
        self.engine_core = NS(engine_core=NS(batch_queue=None))

    def add_request(self, rid, prompt, params):
        self.left[rid], self.got[rid] = params.max_tokens, []
        self.added.append((rid, len(self.added) and sum(len(v) for v in self.got.values())))

    def has_unfinished_requests(self):
        return bool(self.left)

    def step(self):
        out = []
        for rid in list(self.left):
            self.got[rid].append(len(rid))
            self.left[rid] -= 1
            done = not self.left[rid]
            if done:
                del self.left[rid]
            out.append(NS(request_id=rid, finished=done, outputs=[NS(token_ids=list(self.got[rid]), logprobs=None)]))
        return out


def test_serve_adds_each_mate_before_its_step_and_keeps_the_first_requests_tokens_by_step():
    eng = Engine()
    batch = [{"prompt_ids": [1], "params": NS(max_tokens=3), "at": 0},
             {"prompt_ids": [2], "params": NS(max_tokens=2), "at": 2}]
    got = H.serve(eng, NS(requests={}), batch, "arm", 64, False)
    assert got["tokens"] == [5, 5, 5] and [e["step"] for e in got["emitted"]] == [1, 2, 3]
    assert got["mates"] == {"1": {"tokens": [5, 5], "logprobs": []}} and [rid for rid, _ in eng.added] == ["arm-0", "arm-1"]


def test_points_at_another_token_count_are_not_compared():
    base = {"tokens": [1], "emitted": [], "points": [pt(1, 640, ("l0", "a"))]}
    arm = {"tokens": [1], "emitted": [], "points": [pt(1, 641, ("l0", "b"))]}
    assert H.versus(base, arm)["points"] == []
