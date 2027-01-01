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
from verity_vllm.mirror.accounting import BOTH, MULTIPLIES, ROWS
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
    assert len(one.tokens[0]) == 3 and [len(o) for o in two.tokens] == [3, 5]
    assert two.tokens[0] == one.tokens[0] == two.tokens[1][:3]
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
    assert [len(o) for o in run.tokens] == [6, 2] and run.tokens[0][:2] == run.tokens[1]


def test_refuses_leaving_without_room(arguments: dict[str, Any]) -> None:
    small = VerityVLLM(arguments, Room(requests=2, leave=False))
    leaves = ask()
    leaves.leaves = 1
    for request in (leaves, ask(stop=["a"], detokenize=True)):
        with pytest.raises(Refused):
            small.serve([request])


def test_refuses_reads_of_a_weight_that_is_not_one_word(arguments: dict[str, Any]) -> None:
    with pytest.raises(Refused, match="bfloat16"):
        VerityVLLM(arguments, Room(requests=2), BOTH)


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
    assert [len(r.tokens) for r in server.runs] == [2, 1]
    assert answers == [o for r in server.runs for o in r.tokens] and answers[0] == answers[2]


def test_a_layer_with_a_state(arguments: dict[str, Any], tmp_path: Any) -> None:
    """vLLM gives such a layer blocks of its own, which the program does not count. So they must not be able to run out."""
    JambaForCausalLM(
        JambaConfig(hidden_size=16, intermediate_size=16, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, attn_layer_period=2,
                    attn_layer_offset=1, num_experts=1, num_experts_per_tok=1, mamba_d_state=4, mamba_dt_rank=4, vocab_size=64)
    ).save_pretrained(tmp_path)
    jamba = {**arguments, "model": str(tmp_path)}
    run = VerityVLLM(jamba, Room(requests=2)).serve([ask(), ask(max_tokens=5)])
    assert run.tokens[0] == run.tokens[1][:3]
    for changes in ({"num_gpu_blocks_override": 4}, {"enable_prefix_caching": True}):
        with pytest.raises(Refused):
            VerityVLLM({**jamba, **changes}, Room(requests=2))
    with pytest.raises(Refused):
        VerityVLLM(jamba, Room(requests=2), MULTIPLIES)


def test_replays_past_a_sliding_window(arguments: dict[str, Any], tmp_path: Any) -> None:
    """The copy of the cache holds more than the window, and a replayed token finds only the window."""
    MistralForCausalLM(
        MistralConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, vocab_size=64,
                      max_position_embeddings=16, sliding_window=4)
    ).save_pretrained(tmp_path)
    model = VerityVLLM({**arguments, "model": str(tmp_path), "dtype": "bfloat16"}, Room(requests=2), BOTH)
    run = model.serve([ask(max_tokens=8), ask(max_tokens=2)], lambda step, answers: [step + 1] * model.mirror.challenge)
    products, reads = run.kernels("forced_matmul"), run.kernels("forced_read")
    values = dict(zip(products + reads, run.materialize(products + reads), strict=True))
    for t, (step, (receipts, checkpoints)) in enumerate(zip(run.steps, run.responses, strict=True)):
        # A read takes a key, an encoding as long, its challenge and a zero. Its receipt comes after the weight, and a product's
        # checkpoint after the product. Both are what was answered.
        made = [values[call] for call in reads if call[0] == ("step", t)]
        assert receipts == [w for given, out in made for w in out[(len(given) - ROWS - 1) // 2 :]]
        said = [out[len(out) // 2 :] for call, (_, out) in values.items() if call in products and call[0] == ("step", t)]
        assert checkpoints == [w for out in said for w in out] and len(said) == 8 * sum(n for *_, n in step["rows"])


def test_replays_a_request_that_starts_with_anothers_entries(arguments: dict[str, Any], tmp_path: Any) -> None:
    """Two requests share a block and arrive together, so the second reads entries computed in its own first step. Its values are
    those of a run where it computes every token itself."""
    LlamaForCausalLM(
        LlamaConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2, vocab_size=64, max_position_embeddings=48)
    ).save_pretrained(tmp_path)
    shared, last = [3 + 7 * i % 61 for i in range(33)], []
    for cached in (True, False):
        longer = {**arguments, "model": str(tmp_path), "max_model_len": 48, "max_num_batched_tokens": 80, "enable_prefix_caching": cached}
        run = VerityVLLM(longer, Room(requests=2)).serve([Request([*shared, n], ask(max_tokens=3).sampling) for n in (12, 14)])
        rows = [[n for _, n, _ in s["rows"]] for s in run.steps]
        assert rows[0] == ([0, 32] if cached else [0, 0])
        for t, step in enumerate(run.steps):
            _, _, count = step["rows"][1]
            at = ("step", t), ("row", 1), ("token", count - 1)
            last.append(run.materialize([c for c in run.kernels() if c[:3] == at]))
    half = len(last) // 2
    assert last[:half] == last[half:]
