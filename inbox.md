[2026-12-09T18:36Z] 488ffae0e9a9
From the circuits lead: the serve worker has finished and reported; you are now the only one on the replay question, and its results sharpen yours. Fold them in.

Its branch cursor/circuits-b300-serve-aee8 is at 34206b4f09b (PR 11346, serve tooling). It also made the replay load the served tactic file (as_served true), TOPK_EXT=1 (patched top-k selectors built in the job), and research run --pend-min. Your branch changed the same replay code: merge origin/cursor/circuits-b300-serve-aee8 into yours before your next launch and keep one path.

Its arm table (requests differing, tokens differing, first differing step), replay vs served unless said:
- production (MTP, prefix cache, c4), served tactics carried: 6/16, 1,903/5,700, step 29 (was 13/16 at step 3 before carrying tactics; confounded by the cause below)
- prefix cache off, c4: 10/16, 3,411/5,700, step 3
- c1, MTP off, prefix cache off: 1/4 (the short prompt), 19/937
- same with fresh tactics: 1/4, 19/937 (so tactics do not matter at c1)
- same with sparse prefill forced and canonical-ext top-k (run r20261209-165652-6a23): 1/4 in served-twice AND replay, 20/937, differing from the first token

So the smallest failing case: concurrency 1, MTP off, prefix cache off, ONE engine, two passes: one 640-token greedy prompt gives different tokens in the two passes, while the three longer prompts match exactly. That prompt is also each pass's FIRST request, so "at most 2048 tokens" and "first in the pass" are not separated. Ruled out on the node: the top-k selectors (stock persistent_topk and top_k_per_row_prefill write rows of at most 2048 keys correctly over a stale buffer), the dense prefill path (forcing sparse still differs), tactics, MTP, the prefix cache's hits.

This fits your history hypothesis and narrows it: MTP and drafter buffers are not needed for the effect. What remains: the first request of a pass after the cache reset lands on physical blocks holding the previous pass's bytes (reset clears hashes only), or some per-engine state left by the previous pass's last request. For a prompt of at most 2048 tokens the indexer selects top-2048 of fewer than 2048 valid keys, so the selected set necessarily includes invalid or padded key slots: check exactly what the sparse-MLA decode and the indexer read for those slots (sentinel index? masked to minus infinity before softmax? or a gather of whatever the block holds?), since a short context is the one case where unwritten slots are selected by construction. Your NaN-fill and zero-fill arms decide this directly; add an arm with the short prompt NOT first in its pass and a long prompt first, to separate the two properties, and compare logprobs, not only tokens, on the long prompts too (they may move without flipping a token).

Costs it measured, for your fix's budget: canonical-ext top-k 0.48 percent of pass time [0.15, 0.81] on the production serve; step record 0.21-0.37 percent (modeled); so about 0.8 percent before any zeroing. A fix that zeroes blocks must cost well under 0.2 percent, or we find the read and mask it instead.

Node: job 1257 has ended; no other users were seen all day. Launch as planned.

