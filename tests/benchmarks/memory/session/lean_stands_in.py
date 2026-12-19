"""Stand-in for the Lean answer the memory verdicts don't have yet (`coins.UNWRITTEN`): the served session's LMS verify.
Each agrees with the Python it is held to, so a test of what follows an accept runs; `unwritten` takes the real
interfaces back, under which each of those is undecided."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from verity.protocols.accounting.memory.poub.verifier.poub_session import verifier_process as VP

REAL = {(VP, "lms_answer"): VP.lms_answer}


def agree(monkeypatch) -> None:
    """Each interface stood in through ``monkeypatch`` by an answer equal to the Python's."""
    monkeypatch.setattr(VP, "lms_answer", lambda key, message, signature: True)


def unwritten(monkeypatch) -> None:
    """The real interfaces back, through ``monkeypatch``: each raises `NotImplementedError` with the goal's id."""
    for (m, name), f in REAL.items():
        monkeypatch.setattr(m, name, f)
