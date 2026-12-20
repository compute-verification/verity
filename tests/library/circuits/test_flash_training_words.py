"""`flash_training_words`: each captured row of torch's flash attention forward on cc 12.0 (`fixtures/fa2_train_sm120.npz`) is
its row Definition's words, on rows that tell the kernels' roundings apart."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from verity.circuits.defs import bind
from verity.circuits.evaluation.reference import evaluate

from operations.attention import flash_training_words as W

FIXTURE = Path(__file__).parent / "fixtures" / "fa2_train_sm120.npz"


def _rows():
    d = np.load(FIXTURE)
    for case in sorted({k.rsplit("/", 1)[0] for k in d.files}):
        BN = 256 if case.startswith("s/") else 128
        k, v = d[f"{case}/k"], d[f"{case}/v"]
        for i, r in enumerate(d[f"{case}/rows"].tolist()):
            n = (r // BN + 1) * BN
            pad = np.zeros((max(0, n - len(k)), k.shape[1]), np.uint16)
            yield (case, r, BN, d[f"{case}/q"][i], np.concatenate([k, pad])[:n], np.concatenate([v, pad])[:n],
                   d[f"{case}/o"][i].tolist(), int(d[f"{case}/lse"][i]))


def test_each_row_is_the_captured_kernels_words() -> None:
    """Keys past a row's diagonal are zeros here: none is read as a key, and a masked key's V row meets a probability of +0."""
    seen = set()
    for case, r, BN, q, k, v, o, lse in _rows():
        D = q.shape[0]
        if case.startswith("s/"):
            row = bind(W.FlashTrainingSplitRow, D=D, BN=BN, NS=r // BN + 1, NVIS=r % BN + 1)
        else:
            row = bind(W.FlashTrainingRow, D=D, BN=BN, NB=r // BN + 1, NVIS=r % BN + 1)
        out = [int(x) for x in evaluate(row, [int(x) for x in q], [int(x) for x in k.ravel()], [int(x) for x in v.ravel()])]
        assert out[:D] == o, (case, r)
        assert out[D] == lse, (case, r, hex(out[D]), hex(lse))
        seen.add(case)
    assert seen == {"m/ex2sub", "m/tinyv", "m/wide", "s/expsub", "s/tinyv"}


def test_launch_binds_the_captured_shapes() -> None:
    assert W.launch(2, 8, 1024, 64).id == "FlashTrainingSplitHead_v1{T=1024,D=64,BN=256}"
    assert W.launch(2, 12, 1024, 64).id == "FlashTrainingHead_v1{T=1024,D=64,BN=128}"
    assert "whole blocks" in W.FlashTrainingHead.refuse({"T": 100, "BN": 128})
