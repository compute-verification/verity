# Jobs 7 and 8 at 9f2ac2cf564b: neither started; `uv sync --all-packages` fails at this commit

- **Ran:** `9f2ac2cf564b`, unpatched, jobs 7 (1x8x2) and 8 (4x64x16) side by side. r20261219-113327-31a9 and r20261219-113344-ddd0, 3 s each.
- **Stopped at:** the job's environment, before `session.sh`: `error: Failed to build verity-commitments-benchmarks @ .../tests/benchmarks/commitments / cause: Failed to parse entry: research / cause: research references a workspace in tool.uv.sources (e.g., research = { workspace = true }), but is not a workspace member`, then `uv sync --all-packages --extra torch failed`.
- **Reproduces off the node:** `uv sync --all-packages --extra torch --dry-run` in a clean checkout of `9f2ac2cf564b` prints the same error (uv 0.14.0 on the node). `03ce3dd1be62` syncs. New between the two: `tests/benchmarks/pyproject.toml` (from `b36e3b70437`) and about twenty deleted member `pyproject.toml` files.

Nothing ran on a card. I resubmit both as soon as REQUEST.md names a commit that syncs, when the node is free.
