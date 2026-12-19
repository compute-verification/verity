"""circuit-check's bindings of `operations.sample.nucleus`: a stats block that carries its slice's words, and the combine's
keep count."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.sample import nucleus as N

    return [bind(N.SampleNucleusHead, lanes=8, first=False), bind(N.SampleNucleusKeepCount)]
