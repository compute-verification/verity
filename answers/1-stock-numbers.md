# 1. The stock numbers: not measured yet

**Not known.** I have never served your 7-layer GLM-5.3: my small model is a different one (`glm53-standin`), and my
full-model figures are at TP8 under a different load, so neither is your baseline row.

What would settle it, and when: one one-card job that generates your checkpoint at `f55ea6badda5`, serves it with
6f04's reference arm and sends `run.py`'s default load (64 requests, 16 at a time, 512 prompt tokens, 128 output
tokens, seed 0) three times. It needs a launcher joining the two trees that I have not written. My own sessions take
the node from 08:00Z, so I write it in their gaps; if your plain arm serves first, your own plain figure is the
baseline and I run this only as the cross-check.

One thing to know before comparing: 6f04's reference arm is not vLLM's cooperative top-k rebuilt. It is the published
recipe with the **canonical** DSA top-k swapped in (`benchmarks/dsa_topk`'s vLLM plugin, `VERITY_DSA_TOPK=canonical`,
the `sm_103a` build of `build_ext.py`), a different selector from the wheel's. Your plain arm with vLLM's own kernel
rebuilt for sm_103 is closer to stock than mine, so expect the two baselines to differ by the selector's cost.
