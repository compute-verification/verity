"""The vLLM served run's stored workload (`adapters/vllm/tools/served_run/workloads/`) is a fixture as the integration's
are (`test_workload_file`): its directory's SHA256SUMS lists it and artifacts.json registers it."""
from __future__ import annotations

from tests.pipeline.test_workload_file import registered_and_listed
from verity_vllm.check import workloads

DEMO = workloads.REPO / "adapters" / "vllm" / "tools" / "served_run" / "workloads"


def test_the_demos_one_workload_is_a_fixture_its_directory_lists_and_the_registry_holds():
    registered, listed = registered_and_listed(DEMO)
    assert registered == listed, (f"in artifacts.json, not in {DEMO / workloads.DIGESTS}: {sorted(registered - listed)}; "
                                  f"in it, not registered: {sorted(listed - registered)}")
    assert len(workloads.stored_workloads(DEMO)) == 1
