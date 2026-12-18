"""verity_vllm.commit: the Commit, which commits a served run's values while it serves.

`committer` is the GPU committer (`native_collect.NativeCollectCommitter`, whose serving-thread work per acquired tensor is one C++
call, the host committer, leaf hashing and their CUDA/C++ sources). `step_rows` is the ``rows-sha512`` scheme, the one every Commit
commits under. Around them: the capture map (`capture_map`), canonical identities (`identity`), the challenge's samples
(`challenge`), opened values (`opened`), the history tables (`history_tables`, `history_tables_device`), the native ranges
(`native_ranges`), the run roots (`run_roots`) and the row tables (`row_tables`, `row_tables_device`).
"""
