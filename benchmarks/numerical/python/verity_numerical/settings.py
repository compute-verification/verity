"""Every environment variable ``verity_numerical`` reads, declared once in `REGISTRY` and read only through it: as an
attribute of this module (``settings.RESEARCH_RUN_ID``) or by name (`get`), its value parsed from the environment at that
read, or its default when the variable is unset or empty.  ``tools/config/verity_config/verity_settings.py`` says what a `Setting` and its roles are.

The registry is built on ``tools/config/verity_config/verity_settings.py`` alone: a pod's job runs this package with the repository's root and
``benchmarks/numerical/python`` on its path and no other distribution of the workspace, so the variables research's runner
sets are declared here rather than read from ``verity_config.settings.SHARED``.  It owns no prefix.
"""
from __future__ import annotations

from typing import Any

from verity_config.verity_settings import VALUE, WHERE, EnvSettings, Setting, present

__all__ = ["REGISTRY", "get"]

RECORD_SCHEMA = "verity-numerical/settings/v1"
S = Setting
REGISTRY = EnvSettings(
    __file__, (),
    # ---- research's runner sets these for a run
    S("RESEARCH_RUN_ID", str, None, WHERE, "the research run's id: a result and a generated set's provenance name it; unset, "
                                           "no result.json is written"),
    S("RESEARCH_RUN_DIR", str, None, WHERE, "the research run's directory, where its result.json and reports go"),
    S("RESEARCH_SOURCE_COMMIT", str, None, WHERE, "the commit a caller names for a generated set's provenance; unset, the "
                                                  "checkout's HEAD"),
    # ---- data
    S("VERITY_CENSUS", str, None, VALUE, "the census directory (hardware.json, workloads.json, ...) when it is not the "
                                         "repository's calibration/census/"),
    # ---- which tests run
    S("VERITY_BENCH_FULL", present, False, WHERE, "set, tests/bench/test_instances.py rechecks every instance of the built "
                                                  "dataset (minutes): which tests run, never what one computes"),
    schema=RECORD_SCHEMA)
del S

get = REGISTRY.get


def __getattr__(name: str) -> Any:
    if name in REGISTRY.settings:
        return get(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted([*globals(), *REGISTRY.settings])
