"""The GLM-5.3 V1 token-path capture without a GPU: its argmax rule is CPU torch's `argmax` on every crafted row, in f32 and bf16,
and `TokenSelectNanFirst_v1`'s token at the full vocabulary on the tie and NaN rows (through its combine, each chunk's partial the
rule's); its accept rule on agreements of every length (the GPU run is `tests/properties/glm53_v1_token_path_capture_gpu.py`)."""
from __future__ import annotations

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation import evaluate

from tests.properties import glm53_v1_token_path_capture_gpu as X
from verity_vllm.definitions.registry import b1
from verity_vllm.definitions.registry import dead_free as DF
from verity_vllm.definitions.registry import token_select_nan_first as N

torch = pytest.importorskip("torch")
SEED = 20261209


@pytest.fixture(scope="module")
def named() -> dict[str, np.ndarray]:
    return X.rows(SEED)


def test_the_rule_is_cpu_torchs_argmax_on_every_crafted_row(named) -> None:
    for name, w in named.items():
        x = torch.from_numpy(w.view(np.int16)).view(torch.bfloat16)
        want = X.torch_argmax_rule(w)
        for t in (x, x.to(torch.float32)):
            assert np.array_equal(t.argmax(dim=-1).numpy(), want), name


def _token(row: np.ndarray) -> int:
    best, idx, nan = [], [], []
    for lo, hi in b1.chunks(X.V, DF.CHUNK):
        c = row[lo:hi]
        i = int(X.torch_argmax_rule(c[None])[0])
        none = not X.is_nan(c).any() and bool((c == X.NEG_INF).all())
        best.append(X.NEG_INF if none else int(c[i]))
        idx.append(0 if none else i)
        nan.append(int(X.is_nan(c).any()))
    return int(evaluate(bind(N.TokenSelectNanFirstCombine, V=X.V, C=DF.CHUNK), int(row[0]), best, idx, nan)[0])


def test_the_definition_at_the_full_vocabulary_is_the_rule_on_the_tie_and_nan_rows(named) -> None:
    for name in ("ties", "nan", "signed_zero", "all_neg_inf"):
        w = named[name]
        assert [_token(r) for r in w] == X.torch_argmax_rule(w).tolist(), name


def test_the_accept_rule_takes_the_target_through_the_first_disagreement_and_the_bonus_after_k() -> None:
    target = np.array([5, 6, 7, 8, 9])
    for agree in range(X.K + 1):
        draft = target.copy()
        if agree < X.K:
            draft[agree] += 1
        want = [*target[:agree + 1].tolist(), *[-1] * (X.K - agree)] if agree < X.K else [*target.tolist(), 42]
        assert X.accept_rule(draft, target, 42) == want
