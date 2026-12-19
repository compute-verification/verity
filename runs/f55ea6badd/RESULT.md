# Request 1 at f55ea6badda5: the plain arm's engine dies in stock vLLM's cooperative_topk

Run r20261219-042617-31d2 (Slurm 5602), one B300 card, 11 min 31 s.

**What ran:** `079de65cb3a0` plus one line of mine (`extra_ldflags=list(LDFLAGS)` in
`serving_kernels/dsa_topk/build_ext.py`), submitted before the request moved to `f55ea6badda5`. The two differ only in
how that fix is written and in `tests/adapters/vllm/test_configuration.py`, so I did not spend a second run.

| step | result |
| --- | --- |
| cpu_suite | pass, 238 s |
| build_selectors | pass, 42 s: `BUILD-OK ... arch=compute_103a,code=sm_103a`, the digest `supported.toml` names |
| selector_ties | pass, 36 s |
| stage_checkpoint | pass (its log: generated in 52 s; `steps.jsonl` says 0.0 s) |
| serve | **fail**, 278 s: the plain engine exited before it was ready |
| close_epoch, replay_figure, precheck_figure | not run |

## The failure

`plain.log`, in the engine's warm-up forward (`deepseek_v32/attention.py` 431 -> `sparse_attn_indexer.py` 635):

~~~text
torch.ops._C.cooperative_topk(
RuntimeError: launch_cooperative_cluster, /workspace/csrc/libtorch_stable/cooperative_topk.cu:48,
cooperative_topk launch failed: no kernel image is available for execution on the device
~~~

The pinned vLLM wheel's `_C` holds no `sm_103` image of the DSA top-k, so stock vLLM with nothing of the adapter's
cannot serve GLM-5.3 on a B300 at all. The recording arm never started, so question 1 (the async scheduler's assertion
under `device-staged-inputs`) is still open.

## What 6f04 does about it

Its reference arm is not bare stock vLLM: it is the published recipe plus the rebuilt DSA top-k (the `prod-topk` arm of
`benchmarks/serve_tax/serve_tax.py`), "the reference a B300 can serve". The plain arm here needs the same one
exception: load the `sm_103a` selector build of `build_selectors` and route `cooperative_topk` to it, and nothing else
of the adapter. Move the request to a commit that does that and I submit it on the next tick.

## Publisher

Still refuses, but not for anything in your tree: the payload does hold `tree/tools/research/src/research/store/private_names.json`
(member 11,540 of `payload.tar.gz`; it is tracked at `079de65cb3a0` and at `f55ea6badda5`). Its message:

~~~text
tar: tree/tools/research/src/research/store/private_names.json: Not found in archive
tar: Exiting with failure status due to previous errors
no tools/research or tree/tools/research/src/research/store/private_names.json in /data/vcf/launches/r20261219-042617-31d2/payload.tar.gz
~~~

So the fault is in the control pod's publisher, which is mine to chase, and nothing for you to change. It costs nothing
meanwhile: I read each run from the control pod.

## Files

`summary.json`, `steps.jsonl`, `stages.jsonl`, `node.txt`, `run.log`, each `<step>.log`, `plain.log.tail` (last 200
lines), `plain.log.first-error` (lines 60 to 70), Slurm's `out.txt` and `err.txt`, `stdout.log`. No `result.json` or
`recording.log` was written.
