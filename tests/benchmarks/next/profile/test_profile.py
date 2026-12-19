"""The profile's reading of a Program: unregistered input on a toy whose answer is counted by hand, the division and its
refusal, the advice an epoch plans, the policy check's instance, and the whole benchmark on the seven-layer GLM-5.3."""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.next import bench as B
from benchmarks.next.profile import benchmark as P
from verity.circuits.census import census
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.ops.argmax import U16Add
from verity.circuits.program import Program
from verity.circuits.types import Array, Value
from verity_vllm.configuration import load

U16 = Value(16)
GLM = "glm53-7l-fp8-b300-tp1-mtp5"
CONFIG = Path(__file__).resolve().parents[3] / "adapters/vllm/fixtures/configs/GLM53-7l-tp1.config.json"


def toy() -> Program:
    """Root nodes 0 to 2 are the inputs: a prompt of two words, two registered weights and an advice word. Block 0 is
    nodes 3 and 4, each a prompt word plus a weight; block 1 is node 5, node 3 plus the advice, and node 6, node 5 plus
    node 4."""
    params = (("prompt/0", Array(2, U16)), ("w", Array(2, U16)), ("advice/16", Array(1, U16)))

    def body(B, S, prompt, w, advice):
        a, b = B.call(U16Add, prompt[0], w[0]), B.call(U16Add, prompt[1], w[1])
        return B.call(U16Add, B.call(U16Add, a, advice[0]), b)

    return Program(bind(CompositeDefinition("ProfileToy", 1, (), lambda S: (params, U16), body, register=False)),
                   registered=("w",))


def applied(*blocks: tuple[int, int, int]) -> SimpleNamespace:
    """Applications at (root node, member), in replay block and step ``block``."""
    return SimpleNamespace(applications=[SimpleNamespace(path=((k, m),), replay_block=b, call=SimpleNamespace(step=b))
                                         for k, m, b in blocks])


def test_unregistered_input_is_what_a_block_reads_outside_itself_and_the_registered_inputs() -> None:
    """Block 0 reads the prompt's 32 bits and the weights (θ); block 1 the advice's 16 bits and nodes 3 and 4's 32,
    which block 0 holds. Each crosses a boundary once: 80 bits, and Γ = 2 gates at α = 48 / 2."""
    p = toy()
    owner = P.owners(applied((3, 0, 0), (4, 0, 0), (5, 0, 1), (6, 0, 1)), 3, p.root.body.nodes, "replay-block")
    assert owner == [None, None, None, 0, 0, 1, 1]
    got = P.profile(p, owner, census(p))
    assert got["blocks"] == [{"nodes": 2, "gates": 2, "unregistered_bits": {"prompt": 32}},
                             {"nodes": 2, "gates": 2, "unregistered_bits": {"advice": 16, "blocks": 32}}]
    assert got["worst"] == {"block": 1, "unregistered_bits": {"advice": 16, "blocks": 32}, "total": 48}
    assert (got["gamma"], got["alpha"]) == (2, [24, 1])
    assert got["crossing_bits"] == {"advice": 16, "blocks": 32, "prompt": 32}


def test_a_node_of_no_application_is_its_readers_and_one_holding_two_blocks_is_refused_by_name() -> None:
    nodes = toy().root.body.nodes
    assert P.owners(applied((4, 0, 0), (5, 0, 1), (6, 0, 1)), 3, nodes, "step") == [None, None, None, 0, 0, 1, 1]
    with pytest.raises(B.Refused, match="division-inexpressible: root node 5, a primitive of 1 over U16Add_v1, holds "
                                        r"the applications of replay-blocks \[0, 1\]"):
        P.owners(applied((3, 0, 0), (4, 0, 0), (5, 0, 0), (5, 1, 1), (6, 0, 1)), 3, nodes, "replay-block")


def test_the_planned_advice_prefills_then_verifies_drafts_and_serves_the_accepted_ones() -> None:
    """Step 0 serves each prompt's next token; each later step its accepted drafts and one more."""
    c = load(GLM)
    advice = P.records(c, requests=2, prompt_tokens=4, steps=3, accepted=3, every_steps=2)
    steps = [r for r in advice if type(r).__name__ == "Step"]
    assert [[(s.start, s.length) for s in r.spans] for r in steps] == [[(0, 4)] * 2, [(4, 6)] * 2, [(8, 6)] * 2]
    assert [r.launch_tokens for r in steps] == [8, 12, 12]
    assert [r.before_step for r in advice if type(r).__name__ == "Boundary"] == [0, 2]
    assert P.served(advice) == 2 * (1 + 4 + 4)


def test_the_instance_is_the_checks_the_program_a_string_and_an_owner_a_root_node() -> None:
    assert json.loads(P.instance(b'{"root":"R_v1"}', [None, 0, 1], [0], 2, [24, 1])) == {
        "program": '{"root":"R_v1"}', "theta": [0], "owner": ["input", 0, 1], "gamma": 2, "alpha": [24, 1]}


@pytest.mark.slow
def test_the_seven_layer_step_profiles_and_writes_the_checks_instance(tmp_path: Path) -> None:
    """The benchmark whole on the adapter's own Program, one prefill step: what no toy has, the planner, the
    census at a served model's size and the instance of a Program of hundreds of nodes. About a minute."""
    (tmp_path / "ck").mkdir()
    shutil.copy(CONFIG, tmp_path / "ck" / "config.json")
    r = B.run("profile", P.BENCHMARK, GLM, {"checkpoint": str(tmp_path / "ck"), "steps": 1}, tmp_path / "out")
    assert r.guard.held, r.guard.checked
    parts = json.loads((tmp_path / "out" / "parts.json").read_text())
    assert parts["worst"]["unregistered_bits"] == {"prompt": 4 * 32} and len(parts["blocks"]) == 1
    assert {v.name: v.value for v in r.numbers} == {"unregistered_input_bits": 128,
                                                    "description_bytes_per_token": parts["description"]["bytes"]}
    assert parts["description"]["growth"]["steps"]["at"] == [1, 2]
    instance = json.loads((tmp_path / "out" / "instance.json").read_text())
    assert instance["owner"].count("input") == len(instance["theta"]) + 1 and set(instance["owner"]) == {"input", 0}
