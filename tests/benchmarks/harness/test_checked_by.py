"""Who ran a check our benchmarks print or store (`kit_report.CHECKED_BY`): proofs' words for the developer's piece and
no word of our own, and `not recorded` for a result that predates the field."""

from __future__ import annotations


import pytest

from verity_bench import kit_report as K


def test_the_words_name_the_runner_or_say_not_recorded_and_refuse_any_other():
    assert K.checked_by("piece") == "checked by: piece (run by the developer's piece; no auditor-side entry runs it)"
    assert K.checked_by("lean") == ("checked by: lean (recomputed by the Lean verifier in the run's own job, on the "
                                    "developer's node)")
    assert K.checked_by(None) == "checked by: not recorded"
    with pytest.raises(ValueError, match="'verified': one of 'piece', 'lean'"):
        K.checked_by("verified")
    assert K.checked_by_of([{"checked_by": "piece"}, {"checked_by": "piece"}]) == "piece"
    assert K.checked_by_of([{"checked_by": "piece"}, {}]) is None and K.checked_by_of([]) is None


