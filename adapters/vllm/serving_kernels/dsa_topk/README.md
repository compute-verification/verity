# The canonical DSA top-k

Makes the indexer's top-k of DeepSeek Sparse Attention (DSA) a function of its logits.

vLLM's selectors place a row of more than `k` keys by shared-memory atomics, so its order varies run to run, and at a
tie at the k-th key so does its set. These write the registered selection (`operations.select.topk`'s `TopK_v1`) in
ascending index order, with a tie going to the smaller index. A row of at most `k` keys stays as vLLM writes it.

~~~sh
python adapters/vllm/serving_kernels/dsa_topk/build_ext.py --out DIR [--card SKU]
VERITY_VLLM_SELECTORS=DIR VERITY_VLLM_RECORD=... vllm serve ...
~~~

| file | what it is |
| --- | --- |
| `selectors.patch` | vLLM's top-k sources at the pinned build, made canonical |
| `build_ext.py` | builds them as an extension of their own and records its sources' `digest` in `DIR/manifest.json` |
| `dsa_topk.py` | wraps vLLM's four top-k ops with the extension; `reference` is the definition in Python |
| `dsa_topk_kernels.py` | the Triton pass that rewrites decode rows past `k` keys |
| `stock_bindings.cpp` | binds vLLM's own `cooperative_topk`, unpatched, for `build_ext.py --stock`: the image a card the pinned wheel lacks one for (a B300) needs for stock vLLM to serve (`VERITY_DSA_TOPK=stock-rebuilt`) |

A configuration names its build by that digest (`build.extensions`, under the pin's name, in `supported.toml`). The pin `canonical-dsa-topk`
installs the wrappers and refuses a missing build (`pin-missing`) or another digest (`build-mismatch`).

Not yet: the extension has never been built or run on a GPU from this location.
