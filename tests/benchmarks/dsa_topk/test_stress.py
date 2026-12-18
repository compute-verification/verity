"""`stress.py definition` holds the plugin to the registered relation's top-k set as it reads it from the registry's
source: what it reads is that set."""
import random
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "benchmarks" / "dsa_topk"))


@pytest.mark.parametrize("seed", range(3))
def test_stress_definition_runs_the_registered_relation(seed):
    pytest.importorskip("torch")
    import stress
    from op_circuits.registry import dsa_topk as T

    D, rng = stress.definition_code(), random.Random(seed)
    for _ in range(20):
        row = [rng.choice([float("nan"), -0.0, 0.0, float("inf"), float(rng.randrange(4)), rng.gauss(0, 1)])
               for _ in range(rng.randrange(1, 40))]
        words = [struct.unpack("<I", struct.pack("<f", v))[0] for v in row]
        for k in {1, 6, len(words)} & set(range(1, len(words) + 1)):
            assert D["topk_set"](words, k) == T.topk_set(words, k)
            assert D["canonical_ok"](words, sorted(T.topk_set(words, k)), k) == 1
