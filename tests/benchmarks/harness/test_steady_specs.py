"""The lease tool a steady-state point's node side names."""

from __future__ import annotations

from pathlib import Path


from verity_bench import steady_node as N

ROOT = Path(__file__).resolve().parents[3]
def test_the_lease_tool_a_node_without_gpu_lease_is_told_to_install_is_the_trees():
    """The refusal of a node that can't run `gpu-lease` names a script of the tree: it is there, and it is the tool the
    kit's lease calls."""
    script = ROOT / N.LEASE_SOURCE
    assert script.is_file(), f"{N.LEASE_SOURCE} is gone: name the lease tool's script where it is now"
    assert "gpu-lease N [--wait]" in script.read_text(), "the script is the lease tool: its usage names it `gpu-lease`"


# ---- the setup under the launcher ------------------------------------------------------------------------------------------

