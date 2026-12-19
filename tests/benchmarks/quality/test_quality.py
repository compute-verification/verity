"""The quality benchmark on a CPU: its refusals, the windows it reads from an input dataset, and its measure on a small
causal model, with the Pearl-C kernel faked as a product that rounds its operands."""
from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from benchmarks import bench as B
from benchmarks.quality import benchmark as Q

DATASET = "llama32_1b_fixed_4_27_2"
VOCAB = 128256


class Small(torch.nn.Module):
    """A causal model of the shape the benchmark reads: logits a position, the loss with ``labels``, an output
    embedding the path leaves as shipped."""

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.embed = torch.nn.Embedding(VOCAB, 8)
        self.up, self.down = torch.nn.Linear(8, 16), torch.nn.Linear(16, 8, bias=False)
        self.head = torch.nn.Linear(8, VOCAB, bias=False)
        self.device = torch.device("cpu")

    def get_output_embeddings(self) -> torch.nn.Module:
        return self.head

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None) -> SimpleNamespace:
        h = self.embed(input_ids)
        logits = self.head(h + self.down(torch.relu(self.up(h))))
        loss = None if labels is None else torch.nn.functional.cross_entropy(logits[0, :-1], labels[0, 1:])
        return SimpleNamespace(logits=logits, loss=loss)


def rounded(m: torch.nn.Module, p: object) -> Q.Product:
    w = m.weight.to(torch.bfloat16)
    return lambda x: (x.to(torch.bfloat16) @ w.T).to(x.dtype)


PARAMETERS = {"checkpoint": "/ck", "dataset": DATASET, "cubin": "/no/cubin", "windows": 4, "context": 16,
              "repetitions": 2}


@pytest.mark.parametrize(("configuration", "parameters", "refusal"), [
    ("fp8", {}, "--configuration fp8: one of pearl-c"),
    ("pearl-c", {}, "--checkpoint"),
    ("pearl-c", {"checkpoint": "/ck", "dataset": ""}, "--dataset"),
    ("pearl-c", {"checkpoint": "/ck", "dataset": DATASET}, "--cubin: Pearl-C's sm_90a cubin"),
    ("pearl-c", {**PARAMETERS, "windows": 0}, "--windows: a positive integer"),
    ("pearl-c", {**PARAMETERS, "windows": 5}, "--windows 5: the dataset holds 4 records"),
    ("pearl-c", {**PARAMETERS, "dataset": "nothing"}, "--dataset nothing: no input dataset"),
])
def test_a_missing_or_wrong_input_is_refused_by_name(tmp_path: Path, configuration: str, parameters: dict,
                                                      refusal: str) -> None:
    with pytest.raises(B.Refused, match=refusal):
        B.run("quality", Q.BENCHMARK, configuration, parameters, tmp_path)
    assert not (tmp_path / "result.json").exists()


def test_a_machine_without_the_kernels_gpu_is_refused_by_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(B.Refused, match="an H100 or H200"):
        B.run("quality", Q.BENCHMARK, "pearl-c", PARAMETERS, tmp_path)


def test_windows_are_a_records_token_ids_cut_to_the_context() -> None:
    assert Q.windows([[1, 2, 3], {"prompt": [4, 5, 6, 7]}], 2, 3) == [[1, 2, 3], [4, 5, 6]]
    with pytest.raises(B.Refused, match="not token ids"):
        Q.windows([{"prompt": "text"}], 1, 3)
    with pytest.raises(B.Refused, match=r"records \[1\] hold fewer than two tokens"):
        Q.windows([[1, 2], [3]], 2, 3)


def test_a_text_dataset_is_one_stream_cut_into_windows_each_led_by_the_bos() -> None:
    encode = lambda s: [ord(c) for c in s]  # noqa: E731
    assert Q.cut(["ab", {"text": "cd"}], 2, 3, encode, 1) == [[1, 97, 98], [1, 10, 10]]
    assert Q.cut(["abcd"], 2, 2, encode, None) == [[97, 98], [99, 100]]
    with pytest.raises(B.Refused, match="--windows 3: the dataset's text holds 2 windows of 2 tokens"):
        Q.cut(["abcd"], 3, 2, encode, None)
    with pytest.raises(B.Refused, match="a string or an object"):
        Q.cut([{"prompt": [1]}], 1, 2, encode, None)


def test_measure_reads_a_text_dataset_through_the_dataset_library(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import hashlib

    import input_datasets

    data = json.dumps(["the first line", "", "the second line"] * 8).encode()
    (tmp_path / "lines.json").write_bytes(data)
    (defs := tmp_path / "definitions").mkdir()
    (defs / "lines.toml").write_text(f'kind = "text"\n[recorded]\nsource = "art:00"\npath = "lines.json"\n'
                                     f'sha256 = "{hashlib.sha256(data).hexdigest()}"\nformat = "json"\n')
    monkeypatch.setattr(input_datasets, "DEFINITIONS", defs)
    monkeypatch.setattr(input_datasets, "CACHE", tmp_path)
    monkeypatch.setattr(Q, "tokenizer", lambda checkpoint: ((lambda s: [ord(c) % VOCAB for c in s]), 0))
    monkeypatch.setattr(Q, "load", lambda checkpoint: Small())
    monkeypatch.setattr(Q, "pearl_c", rounded)
    r = B.run("quality", Q.BENCHMARK, "pearl-c", {**PARAMETERS, "dataset": "lines"}, tmp_path / "out")
    parts = json.loads((tmp_path / "out" / "parts.json").read_text())
    assert r.guard.held and r.dataset == parts["dataset"] and r.dataset.startswith("recorded:sha256=")
    assert (parts["windows"], parts["tokens"]) == (4, 4 * 15)


def test_the_negative_log_likelihood_scores_each_token_after_the_first() -> None:
    logits = torch.log(torch.tensor([[0.5, 0.5], [0.25, 0.75], [1.0, 1.0]]))
    s, n = Q.nll(logits, torch.tensor([0, 1, 0]))
    assert n == 2 and s == pytest.approx(-math.log(0.5) - math.log(0.25))


def test_measure_reports_the_paths_perplexity_over_the_stock_models_and_restores_the_model(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = Small()
    monkeypatch.setattr(Q, "load", lambda checkpoint: model)
    monkeypatch.setattr(Q, "pearl_c", rounded)
    r = B.run("quality", Q.BENCHMARK, "pearl-c", PARAMETERS, tmp_path)
    parts = json.loads((tmp_path / "parts.json").read_text())
    assert r.guard.held, r.guard.checked
    assert parts["stock"] == pytest.approx(parts["reference"], rel=1e-6) and parts["tokens"] == 4 * 15
    assert parts["states"] == [{"calls": 2 * 4, "not_finite": 0}] * 2
    (v,) = r.numbers
    assert (v.name, v.n) == ("perplexity_ratio", 2) and v.value == pytest.approx(parts["path"][0] / parts["stock"])
    assert v.value != 1.0 and Q.linears(model) == [model.up, model.down]
    assert all("forward" not in vars(m) for m in Q.linears(model))


def test_a_path_that_is_not_finite_or_a_stock_arm_off_the_models_own_loss_fails_the_guard(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Q, "load", lambda checkpoint: Small())
    monkeypatch.setattr(Q, "pearl_c", lambda m, p: lambda x: torch.full((x.shape[0], m.out_features), math.nan))
    r = B.run("quality", Q.BENCHMARK, "pearl-c", PARAMETERS, tmp_path)
    assert not r.guard.held and r.numbers == () and "8 not finite" in r.guard.checked
    assert not Q.guard(10.0, 10.1, 1e-3, [], 0).held
    assert not Q.guard(10.0, 10.0, 1e-3, [{"calls": 7, "not_finite": 0}], 8).held
