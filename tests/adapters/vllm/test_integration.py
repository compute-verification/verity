"""`VerityVLLM` on a tiny random Llama. Needs vLLM built for the CPU."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

import pytest

pytest.importorskip("vllm")

from transformers import JambaConfig, JambaForCausalLM, LlamaConfig, LlamaForCausalLM, MistralConfig, MistralForCausalLM
from verity_vllm import Request, Room, VerityVLLM
from verity_vllm.errors import Refused
from verity_vllm.mirror.accounting import ForcedMatmul
from vllm import SamplingParams


@pytest.fixture(scope="module")
def arguments(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    folder = str(tmp_path_factory.mktemp("model"))
    LlamaForCausalLM(
        LlamaConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2, vocab_size=64, max_position_embeddings=16)
    ).save_pretrained(folder)
    return dict(model=folder, skip_tokenizer_init=True, dtype="float32", max_model_len=16, block_size=32, max_num_batched_tokens=16,
                max_num_seqs=2, num_gpu_blocks_override=9, enable_prefix_caching=False, gpu_memory_utilization=0.1)


@pytest.fixture(scope="module")
def model(arguments: dict[str, Any]) -> VerityVLLM:
    return VerityVLLM(arguments, Room(requests=2))


def ask(**changes: Any) -> Request:
    return Request([5, 6, 7], SamplingParams(**{"temperature": 0, "max_tokens": 3, "detokenize": False, **changes}))


def test_serves_and_keeps_its_program(model: VerityVLLM) -> None:
    program = model.program
    one, two = model.serve([ask()]), model.serve([ask(), ask(max_tokens=5)])
    assert model.program is program
    assert len(one.outputs[0]) == 3 and [len(o) for o in two.outputs] == [3, 5]
    assert two.outputs[0] == one.outputs[0] == two.outputs[1][:3]
    assert len(one.advice) == 3 * 6  # each token is one of 64


@pytest.mark.parametrize("changes", [
    {"temperature": 1.0}, {"logprobs": 2}, {"logit_bias": {3: 1.0}}, {"presence_penalty": 1.0},  # no room was made
    {"allowed_token_ids": [4]}, {"bad_words": ["x"]}, {"stop_token_ids": [8, 9, 10, 11, 12]},  # not expressed
])
def test_refuses_what_the_program_does_not_express(model: VerityVLLM, changes: dict[str, Any]) -> None:
    with pytest.raises(Refused):
        model.serve([ask(**changes)])


def test_refuses_more_requests_than_it_has_room_for(model: VerityVLLM) -> None:
    with pytest.raises(Refused):
        model.serve([ask()] * 3)


def test_a_request_may_leave(model: VerityVLLM) -> None:
    stays, leaves = ask(max_tokens=6), ask(max_tokens=6)
    leaves.leaves = 2
    run = model.serve([stays, leaves])
    assert [len(o) for o in run.outputs] == [6, 2] and run.outputs[0][:2] == run.outputs[1]


def test_refuses_leaving_without_room(arguments: dict[str, Any]) -> None:
    small = VerityVLLM(arguments, Room(requests=2, leave=False))
    leaves = ask()
    leaves.leaves = 1
    for request in (leaves, ask(stop=["a"], detokenize=True)):
        with pytest.raises(Refused):
            small.serve([request])


def test_refuses_an_engine_setting(arguments: dict[str, Any]) -> None:
    with pytest.raises(Refused):
        VerityVLLM({**arguments, "async_scheduling": True}, Room(requests=2))


def test_a_live_server_starts_a_new_run_when_the_program_is_full(model: VerityVLLM, arguments: dict[str, Any]) -> None:
    with model.listen() as server:

        def post(**changes: Any) -> list[int]:
            body = {"model": arguments["model"], "prompt": [5, 6, 7], "max_tokens": 3, "temperature": 0, "return_token_ids": True, **changes}
            asked = urllib.request.Request(server.address + "/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
            with urllib.request.urlopen(asked, timeout=60) as answer:
                return json.load(answer)["choices"][0]["token_ids"]

        answers = [post() for _ in range(3)]
        with pytest.raises(urllib.error.HTTPError) as refused:
            post(presence_penalty=1.0)
        assert refused.value.code == 400
    assert [len(r.outputs) for r in server.runs] == [2, 1]
    assert answers == [o for r in server.runs for o in r.outputs] and answers[0] == answers[2]


def test_a_layer_with_a_state(arguments: dict[str, Any], tmp_path: Any) -> None:
    """vLLM gives such a layer blocks of its own, which the program does not count. So they must not be able to run out."""
    JambaForCausalLM(
        JambaConfig(hidden_size=16, intermediate_size=16, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, attn_layer_period=2,
                    attn_layer_offset=1, num_experts=1, num_experts_per_tok=1, mamba_d_state=4, mamba_dt_rank=4, vocab_size=64)
    ).save_pretrained(tmp_path)
    jamba = {**arguments, "model": str(tmp_path)}
    run = VerityVLLM(jamba, Room(requests=2)).serve([ask(), ask(max_tokens=5)])
    assert run.outputs[0] == run.outputs[1][:3]
    for changes in ({"num_gpu_blocks_override": 4}, {"enable_prefix_caching": True}):
        with pytest.raises(Refused):
            VerityVLLM({**jamba, **changes}, Room(requests=2))
    with pytest.raises(Refused):
        VerityVLLM(jamba, Room(requests=2), [ForcedMatmul()])


def test_replays_past_a_sliding_window(arguments: dict[str, Any], tmp_path: Any) -> None:
    """The copy of the cache holds more than the window, and a replayed token finds only the window."""
    MistralForCausalLM(
        MistralConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, vocab_size=64,
                      max_position_embeddings=16, sliding_window=4)
    ).save_pretrained(tmp_path)
    model = VerityVLLM({**arguments, "model": str(tmp_path)}, Room(requests=2), [ForcedMatmul()])
    run = model.serve([ask(max_tokens=8), ask(max_tokens=2)], lambda step: [step + 1] * model.mirror.challenge)
    for t, step in enumerate(run.steps):
        for row, (_, _, tokens) in enumerate(step["rows"]):
            for call in (0, 5):
                part = run.replay([("step", t), ("row", row), ("token", tokens - 1), ("forced matmul", call)])
                assert part.answered and part.outputs[-len(part.answered):] == part.answered
