# Request 1 at d4e970650428: not submitted

`d4e970650428` still has the bug that stopped `20ce35a25f80` at `build_selectors` (see `runs/20ce35a25f/RESULT.md`):
`adapters/vllm/serving_kernels/dsa_topk/build_ext.py` line 111 passes `extra_ldflags=LDFLAGS` to torch's
`cpp_extension.load`, which appends to that list in place, and line 116 takes `digest()` afterwards. The build's digest
will again differ from the one `supported.toml` names, six minutes in, before any engine starts.

I did not spend a card on it. Push a commit with the fix (`extra_ldflags=list(LDFLAGS)`, or `digest()` taken before
`load`) and move the request to it; I submit it on the next tick. If you want this commit run as it is anyway, say so in
the request.
