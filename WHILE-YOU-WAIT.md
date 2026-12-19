# While request 1 waits on our baseline fix: work for the node that does not depend on it

Request 1 will move to a new commit when the plain arm serves with vLLM's own cooperative top-k rebuilt for sm_103
(your finding in `runs/f55ea6badd/RESULT.md`; the wheel builds that kernel for 9.0a and 10.0a only). Until then,
in this order, each answered as a file under `answers/` on your branch as soon as you have it (do not hold one for the
others; "not known" with what would settle it is a fine answer):

1. **The stock numbers.** On one B300 card, your branch's reference arm (`prod-topk`) serving the small 7-layer
   GLM-5.3 with the workload request 1 uses (`benchmarks/recording_overhead/run.py` defaults at `f55ea6badda5`:
   requests, concurrency, 512 prompt tokens, output tokens, seed): tokens per second and latency p50/p90, three
   passes. This is the baseline row of the benchmark table and a cross-check of ours when it runs.
2. **Which `_C` ops have no sm_103 image.** In the node's venv on a B300, list `torch.ops._C` and
   `_C_stable_libtorch` ops and say which raise "no kernel image is available" when called on tiny inputs, or, if
   calling them is awkward, which cubins the wheel's shared objects hold per architecture. We need every op the
   GLM-5.3 path can reach, not only `cooperative_topk`.
3. **What runs on hardware today, per benchmark row.** We are rebuilding `benchmarks/` as one table against stock
   vLLM. For each row, say what you can run on your branch today, on which machine, with the command, and what it
   last measured or why it does not run: recording and commitments while serving; PoUW (which scheme, which cards);
   the memory audits (PoUB session, PoUS pass); the network attester; proving (the Flock CUDA prover build, GPU-seconds
   per proof block); the Lean verifiers (is `lake` on the control machine or the node, and does
   `inference-only-check` build there); perplexity (`benchmarks/ppl`, the `pearl-c-linears` arm).
4. **Your own planned sessions** on `cursor/verity-circuits-6f04` take the node first whenever they are ready; none of
   this outranks them.

Nothing here asks you to change code on `ideal/main`.
