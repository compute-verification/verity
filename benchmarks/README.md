# Benchmarks

`benchmarks/` holds measurement only: each directory measures something or holds the data measurements are computed against, and nothing outside it reads it. `verity bench NAME [ARGS]` runs a directory's `run.py` or `run.sh`; `verity calibrate NAME` runs `calibration/NAME/`'s; `verity-bench` is the shared harness's own command ([`harness/`](harness/README.md)).

| directory | owner | what it measures | command |
| --- | --- | --- | --- |
| `harness/` | benchmarks | verity-bench: specs, recorded served runs against stock vLLM, the served table, the kit | `verity-bench --help` |
| `runs/` | vllm | the configurations `verity run` reads ([`runs/`](runs/README.md)) | `verity run CONFIG` |
| `dsa_topk/` | proofs | the stress of the canonical DSA top-k and its units, which the serving benchmark runs | `stress.py` |
| `recording_overhead/` | vllm | the vLLM adapter on a supported configuration: what recording costs over plain vLLM, the launches its replay aligns, the reads Verity's circuit form cannot state | `verity bench recording_overhead` |
| `next/` | vllm | the one interface (`bench.py`): `serving`, what an arm of Verity costs vLLM's serving; `profile`, what an honest epoch's Program looks like to Verity: each block's unregistered input by kind, its description and what crosses blocks | `verity bench serving`, `verity bench profile` |
| `../calibration/training/` | training | a training step's matrix products and circuit size beside its slowdown trace | `verity calibrate training` |
| `kernels/` | kernels | the ship frame every build sources (`ship.sh`) and the machine's record the builds and the kit read (`machine.py`) | each script's header |
| `pouw/` | — | the PoUW benchmark's harness (`harness/`), the Pearl-C arms the served overhead reads, the hidden-ZK and served-ZK controls Flock's agreement runs, and H1's known-rows writer | each script's header |
| `../calibration/tc_probe/` | circuits | tensor-core instructions bit for bit against their silicon models | `verity calibrate tc_probe` |
| `../calibration/tc_probe_fp4/` | — | the FP4 path on Blackwell: conversions and multipliers | `verity calibrate tc_probe_fp4` |
| `../calibration/native_peak/` | — | a card's measured dense-GEMM throughput for one datatype | `verity calibrate native_peak` |
| `../calibration/tensor_duty/` | compute-research | the H200 tensor clock's falsification test by duty cycle | `verity calibrate tensor_duty` |
| `one_stage/` | — | the proof server's steady rate and the composite case files the served rows and Flock's smoke read | its scripts' headers |
| `served_units/` | circuits | the stager the harness's steady-state rows stage a served proof-block type with | `stage.py` |
| `proof_throughput/` | proofs | the GEMM coordinate hillclimb and its slowdown, which Flock's GEMM pods run | `gemm_hill.py`, `gemm_slowdown.py` |
| `commitments/` | proofs | the commitment schemes' cost: leaves, trees, hiding leaves, row tables | `tool.py` |
| `../calibration/sampling_plan/` | — | a served workload's sampling plan: ε at δ over verification overhead (a model) | `glm53.py` |
| `spot_figures/` | — | the hash card the figures command (`tools/verity/figures`) reads (`cards/commitment.all.json`) | none |
| `verifier_cost/` | proofs | a verifier's time against the size of the circuit it reads | `verity bench verifier_cost` |
| `../calibration/circuit_properties/` | training | structural properties of a Boolean circuit's counted operations | `verity calibrate circuit_properties` |
| `../calibration/machine_model/` | compute-accounting | the ACCEL model of each measured card and a design's ε | `verity calibrate machine_model` |
| `../calibration/attester_timing/` | network-accounting | the bits an interval moves through when the attester releases bytes | `verity calibrate attester_timing` |
| `../calibration/bandwidth/` | memory-accounting | the device ceilings PoUB's timing cites, and a node's interface report | `verity calibrate bandwidth` |
| `poub_session/` | — | PoUB's session runner: verifier and prover over TCP, end to end, which the memory row runs | `run.sh` |
| `../calibration/rate_squaring/` | memory-accounting | squaring rates modulo the codec's primes on the GPU and host IFMA | `verity calibrate rate_squaring` |
| `../calibration/f32_exhaustive/` | — | correctly rounded f32 primitives against MPFR on all 2^32 words | `verity calibrate f32_exhaustive` |
| `numerical/` | — | the bench spine Flock and the tensor-core probe import, and the per-unit-type cost inventory | its modules |
| `landing/` | ci | mark to main over the last 7 days, by queue class | `verity bench landing` |
| `communication/` | top | minutes from a Linear comment to each rung lane's answer | `response.py` |
| `../calibration/census/` | — | data: the fixed quantities benchmarks are computed against | none |
