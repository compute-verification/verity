# Programs

A dataset of training and inference programs at their real sizes, all in Verity's language, and one analysis for all
of them. [`index.jsonl`](index.jsonl) has one line for each program: what it is, where it came from, how far it has
been checked, and what it does, by gate, by named call and as a share of matrix multiplication. A loop's body is
counted once, so analyzing a program never runs or expands it. A program with branches, such as vLLM's scheduler, has
an upper bound.

The program files themselves are not kept here, because they take a few seconds each to make again:

~~~sh
python library/programs/training.py library/programs          # JAX, from library/ml
python experimental/evidence/serving/full.py CONFIG.json library/programs   # vLLM on CPU, one configuration
python -m verity_program.dataset index library/programs
~~~

The first needs the [JAX frontend](../../integrations/jax/README.md). The second needs vLLM built for the CPU, as the
[serving study](../../experimental/evidence/serving/README.md) says. The [dataset tool](../../integrations/program/verity_program/dataset.py)
reads any program file.

**Checks.** `written` means only that the program was made. `agrees with its source` means a tiny version runs in Lean and
agrees with JAX or vLLM to rounding. `exact on CPU` means it matches vLLM on CPU bit for bit. No program here is
checked against a GPU.
