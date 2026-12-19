"""`verity_bench.settings`: every environment variable the harness reads declared once (a type, a role, a doc), the point's record
of the value settings, the refusal of a ``VERITY_BENCH_*`` variable nothing reads, and the ratchet on direct environment uses."""
from __future__ import annotations

import re
from pathlib import Path

import pytest
from verity_bench import settings
from verity_config.settings import UnknownSetting, direct_uses

MEMBER = (Path(__file__).resolve().parents[3] / "benchmarks" / "harness")
REGISTRY_FILE = "verity_bench/settings.py"
#: The files of this member that still use the environment directly, and how often (`direct_uses`).  It only shrinks.
BASELINE: dict[str, int] = {}


def test_the_variables_and_the_result_form_the_harness_shares_with_research_are_researchs() -> None:
    from research import result
    from verity_bench import kit

    assert {result.ENV_RUN_ID, result.ENV_RUN_DIR, result.ENV_SOURCE_SHA} <= settings.SETTINGS.keys()
    assert kit.RESULT_SCHEMA == result.RESULT_SCHEMA


def test_an_unknown_verity_bench_variable_is_refused_by_name() -> None:
    assert settings.unknown({"VERITY_BENCH_VENV": "/v", "VERITY_BENCH_FULL": "1", "VERITY_RETAIN": "none", "PATH": "/b"}) == []
    with pytest.raises(UnknownSetting, match="unknown setting VERITY_BENCH_VNEV: nothing in the tree reads it"):
        settings.validate({"VERITY_BENCH_VNEV": "/v"}, of_record=False)


def test_every_prefixed_name_the_member_spells_is_declared() -> None:
    """Python and shell alike: a script sets what the harness reads, and the harness forwards what a script reads."""
    names: dict[str, set[str]] = {}
    for p in sorted(MEMBER.rglob("*")):
        rel = p.relative_to(MEMBER)
        if p.suffix in (".py", ".sh", ".md") and not {"__pycache__", "tests"} & set(rel.parts):
            for n in re.findall(r"\bVERITY_BENCH_[A-Z0-9_]*[A-Z0-9]\b", p.read_text()):
                names.setdefault(n, set()).add(str(rel))
    bad = {n: sorted(f) for n, f in names.items() if not settings.REGISTRY.known(n)}
    assert not bad, f"declare it in {REGISTRY_FILE}, or name it as read elsewhere: {bad}"
    assert {"VERITY_BENCH_VENV"} <= set(names)


def test_direct_environment_uses_only_shrink() -> None:
    found = {}
    for p in sorted(MEMBER.rglob("*.py")):
        rel = str(p.relative_to(MEMBER))
        if "__pycache__" not in p.parts and rel != REGISTRY_FILE and (uses := direct_uses(p.read_text())):
            found[rel] = len(uses)
    grown = {f: n for f, n in found.items() if n > BASELINE.get(f, 0)}
    assert not grown, (f"read and write the environment through {REGISTRY_FILE} (declare the variable there; a vLLM variable "
                       f"through verity_vllm.recorder.env's apply_target), not os.environ: {grown}")
    shrunk = {f: found.get(f, 0) for f, n in BASELINE.items() if found.get(f, 0) < n}
    assert not shrunk, f"fewer direct uses than BASELINE allows: lower it in tests/test_settings.py to {shrunk}"
