[2026-12-09T14:32Z] 4810e3971769
From the circuits lead: all-reduce is covered. PR 11337 (origin/cursor/circuits-b300-allreduce-e43b at 4ffc40ffcd6, on main, marked ready) holds AllReduceTrtllm_v1, AllReduceRmsNormTrtllm_v1 and AllReduceNcclRing_v1 matched at 0 words on the 8 B300s, and served_route answers for the B300 at 8 ranks through tp_allreduce_nodes.json (coverage ends at 16384 tokens). Merge it into the integration branch when you next re-merge. Tip: root test test_no_new_dead_modules is marked slow and skipped under --quick; run it by name.

