# Programs

A dataset of training and inference programs at their real sizes, all in Verity's language, and one analysis for all
of them. [`index.jsonl`](index.jsonl) has one line for each program: what it is, where it came from, how far it has
been checked, and what it does, by gate, by named call and as a share of matrix multiplication. A loop's body is
counted once, so analyzing a program never runs or expands it. A program with branches, such as vLLM's scheduler, has
an upper bound.

[`kernels`](kernels) holds single circuits on bits: the float operations, and the GPU kernels and layers that calibration
measures. The dataset's own program files are not kept here, because they take a few seconds each to make again:

~~~sh
python library/programs/training.py library/programs          # JAX, from library/ml
python experimental/evidence/serving/full.py CONFIG.json library/programs   # vLLM on CPU, one configuration
python -m verity_program.dataset index library/programs
~~~

The first needs the [JAX frontend](../../integrations/jax/README.md). The second needs vLLM built for the CPU, as the
[serving study](../../experimental/evidence/serving/README.md) says. The [dataset tool](../../integrations/program/verity_program/dataset.py)
reads any program file.

**What is in it.** 24 training programs from `library/ml` and 37 inference programs, one for each unquantized
configuration in `tests/adapters/vllm/fixtures/configs` (whose lower-case copies are the same models and are left
out). An inference program holds vLLM's scheduler, which branches, so its count is an upper bound, over every
request and position the configuration allows. Its integer steps (`bit`, `ceilDiv`, `min`, `sub`) have no price yet:
`unpriced` counts them. Its matrix products are separate multiplies and adds, so `matmul_share` is empty.

**Not in it.** The 25 quantized configurations: FP8, AWQ and the repository's own INT8. vLLM refuses FP8 and AWQ in
float32, and doesn't know `verity_int8`. They need their number formats written first, and so do GLM-5.3 and
DeepSeek-V4, which are FP8.

**Checks.** `written` means only that the program was made. `agrees with its source` means a tiny version runs in Lean and
agrees with JAX or vLLM to rounding. `exact on CPU` means it matches vLLM on CPU bit for bit. No program here is
checked against a GPU.
