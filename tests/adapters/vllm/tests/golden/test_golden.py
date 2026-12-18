"""The compiler's and the fold's outputs on fixed inputs are the ones `fixtures/outputs.json` records (`outputs.py`).

It runs for about a minute: it compiles every row of record and every scenario of the compiler's own tests through the
whole epoch compiler, so a change anywhere in the adapter that changes a compiled circuit, a refusal or a fold fails here
by input name, where each piece's own tests see only the inputs they were written for."""

from __future__ import annotations

import json
import sys

import pytest

if __name__ == "__main__":
    import outputs as O  # run as a script (`--write`): its own directory is first on sys.path
else:
    from tests.golden import outputs as O

COMMAND = "uv run python tools/check/pins.py --write tests/adapters/vllm/tests/golden/fixtures/outputs.json"


@pytest.mark.slow
@pytest.mark.parametrize("tier", O.TIERS)
def test_outputs_are_the_recorded_ones(tier):
    want = json.loads(O.RECORD.read_text())[tier]
    got = O.digests(tier)
    differ = sorted(k for k in got.keys() | want.keys() if got.get(k) != want.get(k))
    assert not differ, (f"{tier}: these inputs' outputs differ from the recorded ones (or are new or gone): {differ}; "
                        f"run `{COMMAND}` if the change is intended")


if __name__ == "__main__" and sys.argv[1:] == ["--write"]:
    O.write()
