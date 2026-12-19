"""A point's results: the schema and identity, its metrics and their units, validate, tables and intervals."""
from __future__ import annotations



from verity_bench.vllm import result as result_format
from verity_bench.vllm.runner import (
    METRICS,
    OPTIONAL_METRICS,
)


def test_every_metric_a_point_measures_has_a_unit():
    """`record` reads each metric's unit from `UNITS`, so a metric the runner measures without one would fail the
    record mid-write, after the run."""
    assert set(result_format.UNITS) == {*METRICS, *OPTIONAL_METRICS}


