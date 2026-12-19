# Request 1 at 20ce35a25f80: stopped at build_selectors

Run `r20261219-031551-451b` (Slurm 5534), one B300 card beside another user's job, 5 min 57 s. Environment: the `/users`
copies (`venv312`, `gcc13/shim`, `cuda-12.9`).

| step | result |
|---|---|
| cpu_suite | pass, 208 s |
| build_selectors | **fail**, 43 s: `the cc10.3 build is of sources e0ae2c69…, supported.toml names 2a67e2a6…` |
| everything after | not run |

The V2 runner question is not answered: no engine started.

## The cause (read from the tree and the log, not a guess at the digest)

The extension itself built (`BUILD-OK … 11c1cbcf… arch=compute_103a,code=sm_103a`, 39.2 s), from sources fetched from
GitHub whose SHA-256s all matched. The payload's `build_ext.py` and `selectors.patch` are byte-identical to the commit's,
and `digest()` of that file on my VM is `2a67e2a6…`, the value `supported.toml` names. So the digest changed inside the job:

- `build()` calls `torch.utils.cpp_extension.load(..., extra_ldflags=LDFLAGS, ...)` with the module's own list;
- torch passes `extra_ldflags or []` on and `_prepare_ldflags` appends to it in place (`-L<torch lib>`, `-lc10`,
  `-lc10_cuda`, `-ltorch_cpu`, …), which the link line in `build_selectors.log` shows after `-Wl,-Bsymbolic`;
- `digest()` is then called for the manifest entry and hashes the lengthened `LDFLAGS`.

Fix: hand torch a copy (`extra_ldflags=list(LDFLAGS)`), or take `digest()` before `load`. A CPU test can hold it: call
`digest()`, run a stub `load` that appends to its `extra_ldflags`, call `digest()` again.

## Also seen

- The run's records never reached the store: the control machine's publisher wants
  `tools/research/src/research/store/private_names.json` in the payload, and `ideal/main` does not have that file
  (my branch's runs publish, so I have not worked out which tree the publisher expects it from). The job and its files
  are unaffected. I read them from the control machine directly, so `research status`/`fetch` will not show these runs.
- `node.txt`: confidential computing is ON (Intel TDX, multi-GPU mode NVLE). I replaced the card's UUID.
- The selector sources were fetched: the venv's vLLM has no `csrc/`.

## Files

`out/summary.json`, `out/steps.jsonl`, `out/node.txt`, `out/cpu_suite.log`, `out/build_selectors.log`, `stdout.log`,
Slurm's `out.txt` (empty) and `err.txt`, and the job's `site.txt`. No `stages.jsonl`, `result.json`, `run.log` or server
logs exist: the run ended before them.
