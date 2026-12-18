# The canonical DSA top-k

vLLM's indexer top-k selectors place a row of more than `k` keys by shared-memory atomics, so its order, and at a tie
at the k-th key its set, vary run to run. These make every row a function of its logits: the registered selection
(`op_circuits.registry.dsa_topk`'s `topk_set`: keys by `convert_to_uint32_v2`, a tie at the k-th key to the smaller
index) in ascending index order, and a row of at most `k` keys as vLLM writes it (`dsa_topk.reference`).

- `selectors.patch` on vLLM's top-k sources at the pin (`build_ext.SOURCES`, each checked by its sha256) makes
  `top_k_per_row_prefill` and `persistent_topk` canonical, in an extension of their own (`verity_dsa_topk`);
  `build_ext.py` builds it for one card and enters it in `DIR/manifest.json` with its sources' `digest`, which a
  configuration's `build.selectors` names.
- `dsa_topk.py` wraps vLLM's four `torch.ops._C` top-k ops: the prefill and decode selectors run the extension
  (`cooperative_topk` as `persistent_topk`), and `top_k_per_row_decode` runs vLLM's kernel, then a Triton pass
  (`dsa_topk_kernels.py`) that rewrites its rows past `k` keys. The pin `canonical-dsa-topk` installs these wrappers
  from the build `VERITY_VLLM_SELECTORS` names (`verity_vllm/recorder/pins.py`); `dsa_topk.site` also makes them a
  vLLM plugin of their own, which `benchmarks/dsa_topk` measures.

~~~sh
python adapters/vllm/serving_kernels/dsa_topk/build_ext.py --out DIR [--card SKU]
VERITY_VLLM_SELECTORS=DIR VERITY_VLLM_RECORD=... vllm serve ...
~~~
