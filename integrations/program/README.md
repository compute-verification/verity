# verity_program

The Python frontend to Verity's language. [`frontend.py`](verity_program/frontend.py) writes a `Circuit.Program`
from ordinary Python, with loops, branches and named calls; [`gates.py`](verity_program/gates.py) and
[`count.py`](verity_program/count.py) hold the gate set and its prices; [`dataset.py`](verity_program/dataset.py)
reads any program file back and analyzes it without running it. The vLLM study, the JAX translator and the
dataset in `library/programs` all write through it.

What an integration, such as vLLM or JAX training, gives Verity is in [`execution.py`](verity_program/execution.py): a
program, a run's inputs, outputs and advice, and the values at the edges of its kernel calls.
[`lean.py`](verity_program/lean.py) holds any run to Lean's.

## Gates

A file holds one of two families of gates.

- **Numbers** (family 1003): the scheduler's operations on counts and flags, and float32 operations, which are named
  after the library circuit each stands for.
- **Bits** (Core's family 1): the constants 0 and 1, NOT, AND and XOR, each counting as one gate. Everything else, such as
  adding two floats, is a named function built from these.

[`lower.py`](verity_program/lower.py) turns a program on numbers into the same program on bits. Loops, branches and
named calls stay; a float operation becomes a call of its library circuit.
[`lowered.py`](../../tests/integrations/program/lowered.py) checks each operation against Lean, and
[`lowered_runs.py`](../../tests/integrations/program/lowered_runs.py) runs whole recorded vLLM runs on bits.

## Library circuits

[`library.py`](verity_program/library.py) translates a shared circuit from `library/circuits` into a program on
bits, mechanically: a call stays a named call, a batch or scan becomes a loop, a word becomes its bits.

[`same.py`](../../tests/integrations/program/same.py) compares each translation with the original gate by gate. It does
not use the translator to read the original, and it compares each named definition once, so equal definitions make the
same circuit for every input. The number of AND, XOR and NOT gates has to agree too. All 1,882 circuits with a
recorded AND count are the same as their originals.

[`tests/integrations/program/library.py`](../../tests/integrations/program/library.py) runs the smaller ones in Lean on
random inputs and compares with the library's evaluator. That is a check of the evaluators as well as of the
translation. `library/circuits` itself is unchanged and still in the old format: the translation reads it.

[`library/programs/kernels`](../../library/programs/kernels) holds the translations that something here uses: the float
operations, and the circuits calibration measures. [`kernels.py`](verity_program/kernels.py) reads them, so its users need
none of `library/circuits`. [`products.py`](verity_program/products.py) measures how matrix products sit in a program without
expanding it.
