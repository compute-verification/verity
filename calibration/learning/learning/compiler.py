"""Small-instance reference checks."""

import sys
from pathlib import Path


def imports():
    root = Path(__file__).resolve().parents[3]
    paths = [str(root / p) for p in (".", "integrations/jax", "library/circuits")]
    sys.path[:0] = [p for p in paths if p not in sys.path]


def reference_values(program, inputs):
    """Small-instance oracle for integration tests."""
    from verity.circuits.evaluation.reference import evaluate_region
    from verity.circuits.layout import resolve

    circuit = program.circuit
    values = {}
    for i, words in enumerate(inputs):
        refs = program.input_coll(i).refs
        for ref, v in zip(refs, words, strict=True):
            values[resolve(circuit.root_scope, ref)] = v
    return evaluate_region(circuit, circuit[:], values)
