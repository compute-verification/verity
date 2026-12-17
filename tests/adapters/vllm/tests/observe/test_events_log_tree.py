"""Contract tests for the torch-free half: event (de)serialisation, log round trip, event trees."""

from __future__ import annotations

import dataclasses

import pytest

from verity_vllm.observe.events import (
    DTYPE_BYTES,
    DispatchEnter,
    DispatchExit,
    Root,
    RunHeader,
    SampleEnd,
    StepEnd,
    StepLink,
    StepStart,
    StorageAlloc,
    TritonLaunch,
    ViewDesc,
    from_json,
    to_json,
    views_in,
)
from verity_vllm.observe.fold.tree import build_trees, op_histogram, step_events
from verity_vllm.observe.log import (
    LogWriter,
    read_log,
    split_steps,
)


def _view(a=1, off=0, shape=(4, 576), strides=(576, 1), dtype="bfloat16"):
    return ViewDesc(a, off, shape, strides, dtype, "cuda:0")


def _sample_events():
    hdr = RunHeader("verity-capture/log/v1", "2026-09-16T00:00:00Z", "pid", {"vllm": "d9105ea80"}, {"repo": "SmolLM2"},
                    {"requests": [{"request_id": "r0", "prompt_token_ids": [1, 2, 3], "max_tokens": 2}]})
    w = _view(a=7, shape=(960, 576))
    evs = [hdr,
           StorageAlloc(7, 0x1000, 960 * 576 * 2, "cuda:0", 0, "param"),
           Root(w, "weight", "model.layers.0.self_attn.qkv_proj.weight"),
           StorageAlloc(1, 0x9000, 4 * 576 * 2, "cuda:0", 0, "op"),
           StepStart(0, [("r0", 0), ("r0", 1), ("r0", 2)], [1, 2, 3], [0, 1, 2], {"r0": 3}, {"r0": 0}, {"r0": [0]}, 16,
                     [0, 1, 2], [("r0", 2)], [2], 1, 3, 3, _view(a=3, shape=(3,), strides=(1,), dtype="int32"), None, "prefill"),
           DispatchEnter(10, None, 0, "forward", "vllm.unified_attention_with_output.default", "sig", [_view()], {"k": None}, 7, "layers.0.self_attn"),
           DispatchEnter(11, 10, 0, "forward", "_C.reshape_and_cache_flash.default", "sig", [_view(), _view(a=2)], {}, 7),
           DispatchExit(11, None),
           TritonLaunch(12, 10, 0, "forward", "vllm.model_executor.layers.batch_invariant.matmul_kernel_persistent", "abc",
                        {"a_ptr": _view(), "BLOCK_K": 32}, {"BLOCK_K": 32}, [4, 1, 1], 8, 3, 7),
           DispatchExit(10, [_view(a=1, shape=(3, 9, 64), strides=(576, 64, 1))]),
           DispatchEnter(13, None, 0, "sample", "aten.argmax.default", "sig", [_view(a=5, shape=(1, 49152), strides=(49152, 1))], {"dim": -1}, 7),
           DispatchExit(13, _view(a=6, shape=(1,), strides=(1,), dtype="int64")),
           SampleEnd(0, _view(a=5, shape=(1, 49152), strides=(49152, 1)), [42]),
           StepEnd(0, 0.01, 0.001),
           StepStart(1, [("r0", 3)], [42], [3], {"r0": 4}, {"r0": 3}, {"r0": [0]}, 16, [3], [("r0", 3)], [0], 1, 1, 1, None, None, "decode"),
           StepLink(1, 0, "r0", 0, "eq", 42),
           StepEnd(1)]
    return evs


def test_json_roundtrip_every_event():
    for ev in _sample_events():
        assert from_json(to_json(ev)) == ev


def test_a_step_that_states_no_generators_encodes_as_an_older_logs():
    """`StepStart.generators` is in a log only where its capture stated it, so a log from before the field encodes to the bytes
    it was read from (a recorded fixture is a fixed point of its cutter); one that states it reads back."""
    start = next(ev for ev in _sample_events() if isinstance(ev, StepStart))
    assert "generators" not in to_json(start) and "kv_groups" in to_json(start)
    stated = dataclasses.replace(start, generators={"r0": 8})
    assert to_json(stated)["generators"] == {"r0": 8} and from_json(to_json(stated)) == stated


def test_viewdesc_helpers():
    v = _view()
    assert v.numel == 4 * 576 and v.itemsize == 2 and v.bits == 16 and v.byte_offset == 0
    with pytest.raises(ValueError):
        ViewDesc(1, 0, (2, 3), (3,), "bfloat16", "cuda:0")
    with pytest.raises(ValueError):
        ViewDesc(1, 0, (2,), (1,), "weird", "cuda:0")
    assert list(views_in([v, {"x": [None, v]}, 3])) == [v, v]


def test_dtype_bytes_are_torchs():
    """Every served parameter is a capture root, so a dtype missing here fails the install (DSV4's Marlin `b_scales` are UE8M0)."""
    torch = pytest.importorskip("torch")
    assert "float8_e8m0fnu" in DTYPE_BYTES
    for name, n in DTYPE_BYTES.items():
        assert getattr(torch, name).itemsize == n, name


def test_log_roundtrip_file(tmp_path):
    evs = _sample_events()
    p = tmp_path / "log.jsonl.gz"
    with LogWriter(p) as w:
        for ev in evs:
            w.write(ev)
        assert w.count == len(evs)
    back = list(read_log(p))
    assert back == evs


def test_split_steps_and_trees():
    evs = _sample_events()
    groups = list(split_steps(evs))
    assert len(groups) == 2
    pre, s0 = groups[0]
    assert [type(e).__name__ for e in pre] == ["RunHeader", "StorageAlloc", "Root", "StorageAlloc"]
    se = step_events(s0)
    assert se.start.step == 0 and se.sample.sampled_token_ids == [42] and se.end is not None
    assert [r.op for r in se.roots] == ["vllm.unified_attention_with_output.default", "aten.argmax.default"]
    attn = se.roots[0]
    assert [c.op for c in attn.children] == ["_C.reshape_and_cache_flash.default",
                                             "vllm.model_executor.layers.batch_invariant.matmul_kernel_persistent"]
    assert attn.children[1].is_triton and attn.ids() == {10, 11, 12}
    assert [v.alloc for v in attn.output_views()] == [1]
    assert op_histogram(se.roots)["_C.reshape_and_cache_flash.default"] == 1
    pre1, s1 = groups[1]
    se1 = step_events(s1)
    assert se1.links[0].value == 42 and se1.roots == []


def test_a_node_gives_the_launch_or_the_call_it_is_and_refuses_the_other():
    """`verity_vllm.observe.fold.tree.TreeNode.triton` and `.dispatch`: a node's event under its own type."""
    attn = step_events(next(iter(split_steps(_sample_events())))[1]).roots[0]
    cache, launch = attn.children
    assert launch.triton is launch.enter and launch.triton.num_warps == 8 and launch.triton.constexprs == {"BLOCK_K": 32}
    assert attn.dispatch is attn.enter and cache.dispatch.schema == "sig"
    with pytest.raises(TypeError, match=r"event 12 is the Triton launch \S+matmul_kernel_persistent, not a dispatcher call"):
        _ = launch.dispatch
    with pytest.raises(TypeError, match=r"event 11 is the dispatcher call _C\.reshape_and_cache_flash\.default, not a Triton launch"):
        _ = cache.triton


def test_a_tree_renders_a_line_a_node_down_to_the_depth_asked():
    attn = step_events(next(iter(split_steps(_sample_events())))[1]).roots[0]
    lines = attn.render().split("\n")
    assert len(lines) == 3 and lines[0].startswith("vllm.unified_attention_with_output.default  in=[")
    assert lines[0].endswith(f" out={[repr(v) for v in attn.output_views()]}")
    assert lines[1] == f"  _C.reshape_and_cache_flash.default  in={[repr(_view()), repr(_view(a=2))]} out=[]"
    assert lines[2] == "  Triton vllm.model_executor.layers.batch_invariant.matmul_kernel_persistent grid=[4, 1, 1] const={'BLOCK_K': 32}"
    assert attn.render(max_depth=0) == lines[0] and attn.children[1].render(depth=2) == "  " + lines[2]


def test_build_trees_rejects_dangling_parent():
    from verity_vllm.observe.fold.tree import TreeError
    with pytest.raises(TreeError):
        build_trees([DispatchEnter(5, 99, 0, "forward", "aten.mm.default", "s", [], {}, 0)])
