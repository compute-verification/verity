"""verity_vllm.acquire: value acquisition, the hooks and sources that feed a committer the values the required-value manifest names.

- `sources`         the acquisition sources (attention, MoE, compiled kernels, rank partials, ...)
- `served`          the served-compiled Program and its required-value manifest, with `served_device`, `served_moe`,
                    `served_artifact` and Inductor's kernels as templates (`inductor_templates`, `inductor_texts`)
- `compiled`        the required-value manifest of an `Execution=compiled` workload, from the serving process's compiler artifacts
- `committer_api`   the committer interface the Δ_commit harness drives, and the coverage declaration every committer emits
- `fa2_plane_classes`  the FA2/FA3 hidden planes a step is expected to hold, derived per attention layer
"""
