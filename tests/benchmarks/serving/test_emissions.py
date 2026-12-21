"""A client completion must be the sequence the replay verified, even with concurrent arrivals."""
from pathlib import Path

import pytest

from benchmarks.serving.emissions import bind, token_digest, verify
from verity_vllm.store import Layout, emitted_pairs


@pytest.fixture
def epoch(tmp_path: Path):
    layout = Layout(tmp_path)
    layout.prompt(0).parent.mkdir()
    layout.emitted(0).parent.mkdir()
    for i, prompt in enumerate(([1], [20, 21], [10], [1])):
        layout.write_prompt(i, prompt)
    layout.emitted(0).write_bytes(emitted_pairs(0, [7]))
    layout.emitted(1).write_bytes(emitted_pairs(1, [8, 9]))
    layout.emitted(2).write_bytes(emitted_pairs(1, [6]) + emitted_pairs(2, [5]))
    layout.emitted(3).touch()
    return layout


def test_reverse_arrival_order_matches_only_its_own_completion(epoch: Layout) -> None:
    requests = [{"prompt": [10]}, {"prompt": [20, 21]}]
    outputs = [token_digest([[6, 5]]), token_digest([[8, 9]])]
    assert bind(epoch, requests, outputs, 1) == [2, 1]
    with pytest.raises(ValueError, match="emitted IDs"):
        bind(epoch, requests, outputs[::-1], 1)
    with pytest.raises(ValueError, match="prompt"):
        bind(epoch, requests[1:] + [{"prompt": [11]}], outputs[::-1], 1)
    with pytest.raises(ValueError, match="ambiguous"):
        bind(epoch, requests[:1] * 2, outputs, 1)


def test_duplicate_prompt_and_identical_completion_retain_multiplicity(epoch: Layout) -> None:
    epoch.write_prompt(2, [20, 21])
    epoch.emitted(2).write_bytes(epoch.emitted(1).read_bytes())
    ids = bind(epoch, [{"prompt": [20, 21]}] * 2, [token_digest([[8, 9]])] * 2, 1)
    assert sorted(ids) == [1, 2]


def test_offline_checks_no_private_prompt_needed(epoch: Layout) -> None:
    record = dict(boundary_tokens=1, recorded_requests=[2, 1], served={"requests": 2},
                  outputs=[token_digest([[6, 5]]), token_digest([[8, 9]])])
    counts = {0: 1, 1: 3, 2: 1, 3: 0}
    epoch.prompt(0).parent.rename(epoch.directory / "private")
    verify(epoch.directory, record, counts)
    for ids in (None, [1, 1], [2, 0], [1, 2], []):
        with pytest.raises(ValueError):
            verify(epoch.directory, record | {"recorded_requests": ids}, counts)
    with pytest.raises(ValueError, match="step counts"):
        verify(epoch.directory, record, {0: 1, 1: 2, 2: 2})
    for number, corrupt in ((0, emitted_pairs(1, [7])), (1, emitted_pairs(1, [9, 8])), (2, b"bad"),
                            (2, emitted_pairs(2, [6]) + emitted_pairs(1, [5])),
                            (3, emitted_pairs(2, [9]))):
        path = epoch.emitted(number)
        original = path.read_bytes()
        path.write_bytes(corrupt)
        with pytest.raises(ValueError):
            verify(epoch.directory, record, counts)
        path.write_bytes(original)


def test_crossing_is_per_completion_and_excludes_the_control(epoch: Layout) -> None:
    record = dict(boundary_tokens=1, recorded_requests=[2, 1], served={"requests": 2},
                  outputs=[token_digest([[6, 5]]), token_digest([[8, 9]])])
    # Request 2 crosses a boundary, but request 1 emits both tokens in one step.
    with pytest.raises(ValueError, match="request 1 emitted tokens in only one"):
        verify(epoch.directory, record, {0: 1, 1: 3, 2: 1}, resume_every=2)
    epoch.emitted(1).write_bytes(emitted_pairs(1, [8]) + emitted_pairs(2, [9]))
    verify(epoch.directory, record, {0: 1, 1: 2, 2: 2}, resume_every=2)
