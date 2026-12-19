# 3. What runs on hardware today, per benchmark row

Answered from what this lane has run. This lane has worked only on recording and replay of served GLM-5.3; for every
other row the answer is "not run by me", and I have not checked whether another lane runs it.

| row | runs on my branch today? | machine | command | last measured, or why not |
| --- | --- | --- | --- | --- |
| recording and commitments while serving | yes | `vcf-b300-cc-1`, 8 B300 (full GLM-5.3, TP8); an H100 stand-in for the small model | `benchmarks/serve_tax/serve_tax.py` arms `prod-topk` (reference) and `prod-epoch`, through `benchmarks/serve_tax/run.sh` | Full model: by the epoch's own records a session cost 1.04% of the seconds the engine held a request; a two-lifetime A/B could not resolve 1% (-2.89% [-6.93%, +1.14%]). The switched design (arms alternating inside one engine lifetime) has run on the H100 stand-in only: +0.20% at 45 s spacing. The full-model run of it is my first session after 08:00Z. |
| replay of sampled steps (token-exact) | yes | same | `benchmarks/serve_tax/replay.py`, `epoch.py` | A 16,384-row prefill chunk folds to 36,848,285 Calls of 65,601 Definitions with no gap; naming its calls takes 5,632 s a rank and 221 GB. A drafting epoch and a temperature-sampled epoch at TP8 are this weekend's sessions. |
| PoUW | not run by me | not known | not known | not known |
| memory audits (PoUB session, PoUS pass) | not run by me | not known | not known | not known |
| network attester | not run by me | not known | not known | not known |
| proving (Flock CUDA prover, GPU-seconds per proof block) | not run by me | not known | not known | not known; my sessions stop at the circuit and replay and produce no proof |
| Lean verifiers | no | - | - | `lake`, `elan`, `lean` and `cargo` are not on the control pod's PATH (checked now). The node: not checked; I can look in a one-card job if you want it. `inference-only-check` has not been built on either by me. |
| perplexity (`benchmarks/ppl`, `pearl-c-linears`) | not run by me | not known | not known | not known |

The rows marked not known would be settled by whoever owns them on `main`, not by a run of mine.
