"""FA-tap exactness without a GPU: the sealed record's digest and verdict, the words a launch must write, and that the cases reach
every geometry the hidden sources declare (the GPU run is `tests/properties/fa_tap_exactness_gpu.py --so ... --out ...` on a pod)."""
from __future__ import annotations

import functools
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


from tests.properties import fa_tap_exactness as X

TESTS_ROOT = Path(__file__).resolve().parents[2]  # tests/adapters/vllm, where `tests` imports from

#: argv[1], the property's module, is imported alone, then `ir_guard` is called: the modules of the reference evaluator and of the
#: Definitions that are loaded after each, and the Definitions the call brings to the table
CHILD = ("import importlib, json, sys\n"
         "from verity.circuits.defs import REGISTRY\n"
         "def loaded():\n"
         "    return sorted(m for m in sys.modules if m.startswith(('verity.circuits.evaluation', 'op_circuits')))\n"
         "X = importlib.import_module(sys.argv[1])\n"
         "at_import, held = loaded(), set(REGISTRY.defs)\n"
         "X.ir_guard(0x3F800000)\n"
         "print(json.dumps({'at_import': at_import, 'after_a_call': loaded(), 'entered_with_a_call': sorted(set(REGISTRY.defs) - held)}))\n")


@functools.cache
def _loaded() -> dict[str, Any]:
    """A process of its own that imports the property's module and then calls `ir_guard`: what is loaded after each, and the
    Definitions that enter the table with the call."""
    child = subprocess.run([sys.executable, "-c", CHILD, X.__name__], capture_output=True, text=True, check=True, cwd=TESTS_ROOT)
    return json.loads(child.stdout.splitlines()[-1])


def test_importing_the_property_loads_no_definition_and_no_evaluator():
    """A Definition enters the Definition table (`verity.circuits.defs.REGISTRY`) as its module loads, and a reader of the table by id
    (`verity.commitments.periods.interface.resolve`) answers for it from then on.  With the evaluator and the Definitions imported
    at the module's head they are in the table from the import on, in a process that has checked no word.  The import runs in a
    process of its own: this one has loaded the Definitions for its other tests."""
    assert _loaded()["at_import"] == []


def test_the_definitions_enter_the_table_with_the_first_ir_call():
    """`ir_guard` is what loads them, so the test above holds something."""
    got = _loaded()
    assert "op_circuits.registry.prims" in got["after_a_call"] and got["entered_with_a_call"]


def test_quick_is_a_subset():
    for v in (2, 3):
        names = [c["name"] for c in X.cases(v, quick=True)]
        assert names and set(names) <= set(X.QUICK) and set(names) <= {c["name"] for c in X.cases(v)}


def test_the_edge_cases_name_query_tokens_of_their_own_launch():
    for v in (2, 3):
        edge = [c for c in X.cases(v) if c.get("special")]
        assert {c["name"] for c in edge} == ({"edge_rows", "g2_edge_rows_softcap"} if v == 2 else {"edge_rows"})
        for c in edge:
            toks = [t for ts in c["special"].values() for t in ts]
            assert len(set(toks)) == len(toks) and max(toks) < sum(c["seqlens_q"])


