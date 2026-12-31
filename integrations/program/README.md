# verity_program

The Python frontend to Verity's language. [`frontend.py`](verity_program/frontend.py) writes a `Circuit.Program`
from ordinary Python, with loops, branches and named calls; [`gates.py`](verity_program/gates.py) and
[`count.py`](verity_program/count.py) hold the gate set and its prices; [`dataset.py`](verity_program/dataset.py)
reads any program file back and analyzes it without running it. The vLLM study, the JAX translator and the
dataset in `library/programs` all write through it.

## Library circuits

[`library.py`](verity_program/library.py) translates a shared circuit from `library/circuits` into a program on
single bits, mechanically: a call stays a named call, a batch or scan becomes a loop, a word becomes its bits.
[`tests/integrations/program/library.py`](../../tests/integrations/program/library.py) sweeps every circuit with a
recorded AND count. The count must be the recorded one, or else the circuit's own count of And gates, since the
recorded count is of Flock's lowering, which can add ANDs. Circuits of at most 150,000 nodes also run in Lean on
three random inputs, and must give what the library's evaluator gives.

The results so far, for all 1,880 circuits:

| Outcome | Circuits |
|---|---:|
| Recorded count, values agree in Lean | 1,327 |
| Own count, values agree in Lean | 284 |
| Own count, values not checked | 57 |
| Recorded count, values not checked | 11 |
| Killed, most likely for memory, on a 15 GB machine | 138 |
| Over the time limit | 25 |
| Needs a module not installed here | 22 |
| Asks for a primitive missing from the registry | 15 |
| `AllGather_v1` has no static parameter `world` | 1 |

No circuit that ran gave different values. 68 were translated without their values being checked, and 201 were not
translated and checked to the end: 163 were killed or ran out of time, and 38 stopped on an error. What those would give is
not known. The table joins several passes over the circuits, and keeps the best result for each. `library/circuits`
itself is unchanged and still in the old format: the translation reads it.
