# Training calibration

**Large models.** For the share of training gates spent on multiply-accumulates (MACs), start with the [full-sized FP32 circuits](learning/experiments/README.md#query-full-sized-training-algorithms). Report the model and routing choice. The CPU examples below measure different quantities.

**How much information does a learner need to reach a fixed target, given a limit on local computation?** Start with a learner that fits one binary prediction to each group of three labels. The best prediction for each group is its majority. The two CPU experiments use the same learning rule and ask different questions.

| Question | Command | What varies in the minimization? |
|---|---|---|
| How many input bits let copies of one program solve the task across datasets? | [`task`](#input-complexity-of-a-task) | One fixed advice string per input port |
| How many input bits reproduce the intermediate values on a particular run? | [`local`](#local-complexity-of-one-trace) | The blocks covering the trace and the input to each block |

Fix the program $F$ and work limit $c$ before each comparison. Each executed NAND, conditional and emitted bit costs one unit. Repeat the measurement for other choices of $F,c$. A small value exhibits a cheap way to solve that problem. A large value for one $F$ does not rule out a different program.

[Lean proves](../../experimental/security/Proofs/Transfer/Profile.lean) that bounding every attainable success count in the `task` profile is exactly `Task.Hard` for the bounded evaluator with one advice vector. To use that result for [static circuits](../../experimental/security/README.md#properties-and-transfer-theorems), `hard_of_profile` requires a representation of each circuit strategy in the evaluator within the stated budgets.

Run commands from the repository root. Neither CPU experiment requires a dataset, Python packages or a GPU. The [enwik8 experiments](#matrix-experiments) study a separate conjecture about recovering operands across starting checkpoints.

## Input complexity of a task

Use Python 3.12 and [Lean 4.34.0](../../experimental/lean-toolchain) on `PATH`. The command builds the Lean dependencies in a temporary directory. It prints one JSON object per setting.

~~~sh
python calibration/learning/run.py task
~~~

Each draw supplies nine labels. Score an answer as correct if it gives the three optimal predictions, in order. By default the same strategy must succeed on **all 512 datasets**. Every copy runs the same $F$. The two default programs use one port for the nine labels. Each initial copy reads the length of its advice, the advice and its labels. Later deliveries count toward the recipient’s input.

`ic` is the least total number of input bits sufficient on each of at least `t` successful draws. Count all initial input bits and every subsequent delivery. Failed runs stay in the denominator. A `null` rules out every budget through `max_input` (default 21). Larger budgets remain open.

| $F$ | $c_{\mathrm{loc}}=26$ | $c_{\mathrm{loc}}=28$ | $c_{\mathrm{loc}}=29$ |
|---|---|---|---|
| `whole` | 10 | 10 | 10 |
| `choice` | `null` | `null` | 13 |

* **Why 10?** `whole` takes nine labels and one bit encoding empty advice. Its scan uses six NANDs per group. Sending three predictions and their length costs eight more units, for 26 work.
* **Why 13?** At $c_{\mathrm{loc}}=29$, `choice` reads a four-bit advice frame and nine labels. Three tests, eighteen NANDs and eight emitted bits fit in one copy.
* **Why does 28 fail?** The split strategy fits the first group and forwards a two-bit tag and six labels. The first copy uses three tests, six NANDs, four bits for its answer, one bit to address the next copy and fifteen bits for the framed payload. That also costs 29 work. The two copies together read $13+8=21$ bits.

Try relaxing the target. With empty advice, `choice` predicts the first label of each group. This works on six of the eight triples, hence $6^3=216$ datasets. The following prints 10 and then `null`.

~~~sh
python calibration/learning/run.py task --program choice --c 9 --t 216 217 --max-input 10
~~~

### Vary all four limits

Run one copy per group. Each of the three input ports gets three labels and a one-bit empty advice frame.

~~~sh
python calibration/learning/run.py task --program triple --c-loc 10 --k-loc 4 --c-tot 30 --k-tot 12
~~~

The result is `"ic":12`. Each copy evaluates six NANDs and sends one prediction with a three-bit length. The [profile](../../experimental/security/Definitions/README.md#input-complexity-of-a-task) records the four limits together.

| Limit | CLI | JSON | Three copies |
|---|---|---|---|
| Work per copy | `--c-loc` or `--c` | `c` | 10 |
| Input bits per copy | `--k-loc` | `k_loc` | 4 |
| Total work | `--c-tot` | `c_tot` | 30 |
| Total input bits searched | `--k-tot` or `--max-input` | `max_input` | 12 |

Lower any one limit by one and the result becomes `null`. The `whole` example spends less total work and takes fewer total input bits, but needs more of both per copy. The two programs receive different layouts of the same nine labels. Neither result is a lower bound over other choices of $F$ or other layouts.

By default the local input cap is the total input cap. The total work cap is that input cap times the local work limit. [Lean proves](../../experimental/security/Proofs/InputComplexity.lean) these defaults impose no additional restriction.

### Change the task

Edit [Task.lean](Task.lean). The scorer can accept several answers on one draw.

1. Choose `draws`, the information `x` a learner gets on each draw, the Boolean predicate `success` and the target `t` before searching. A draw can include labels withheld from `x`. Repeated draws increase their weight.
2. Write $F$ as a [`Program.Description`](../../experimental/verity/circuits/ProgramCode.lean). Use `read` for inputs, `reply` for a final contribution and `emit` for a contribution followed by messages. Prefix each message with `header d` for the number of positions to skip, then `header n` for the payload length. The [delivery rule](../../experimental/security/Definitions/README.md#input-complexity-of-a-task) determines recipients and order. Do not select a program separately for each draw.
3. Specify `x` as one list of input strings per draw. For a single port carrying a word `w`, return `[w]`. For an empty input at that port, return `[[]]`. An empty list starts zero copies. Keep port assignment fixed across strategies. To test sensitivity, rerun the same task with a fixed permutation of the ports and report it separately. [A lookup example](../../experimental/security/README.md#how-do-copies-communicate) shows how to use addresses when the data come first.
4. Pass `minimumThrough F ⟨cLoc,kLoc,cTot,kTot⟩ draws x success t` the four limits. Update the program names, population size and CLI defaults in [task.py](learning/task.py) and [the tests](../../tests/calibration/learning/test_task.py). Start small. Advice enumeration is exponential in the total input limit minus the shortest external input length.

[Lean proves](../../experimental/security/Proofs/InputComplexity/Search.lean) that this returns the least total input in the [profile](../../experimental/security/Definitions/InputComplexity.lean) within the supplied limits. The command evaluates the algorithm. The theorem does not certify a choice of training objective or the numerical result of an external process.

~~~sh
python -S -m unittest discover -s tests/calibration/learning -p test_task.py
~~~

**Try a different task without editing the CLI.** Hide a single label. The learner receives only a one-bit guess as advice, preceded by its three-bit length. It returns that guess on every draw. The two possible inputs differ only in the final bit. Either guess wins once, and neither wins twice. If advice could change with the draw, it would win both times.

~~~sh
PYTHONPATH=calibration/learning python -S - <<'PY'
from learning.lean import checked
with checked("security.Proofs.InputComplexity.Search") as lean:
    lean("--stdin", source="""
import security.Proofs.InputComplexity.Search
open Verity.Program Verity.InputComplexity

def guess : Description :=
  ⟨[], Nat.repeat Body.input 4 ([1,0,0,5].foldr Body.output (.result []))⟩

def cost (t : Nat) :=
  minimumThrough guess (.limits 4 4) [false,true] (fun _ => [[]]) (fun w y => y == [w]) t

#guard cost 1 == some 4
#guard cost 2 == none
""")
PY
~~~

The first two wires are the constants 0 and 1. The fourth input lands on wire 5. The output references `[1,0,0,5]` send the encoded length of one bit followed by its value. Replace `guess`, the two draws and the scoring rule to test a new hypothesis.

## Local complexity of one trace

With Python 3.12 alone, run

~~~sh
python calibration/learning/run.py local
~~~

The learner starts by predicting zero. It fits one constant prediction by majority vote on the labels `101`, reducing the training errors from two to one. Its trace `01101101101` contains two constants, three labels and the six NAND results for $ab \lor c(a \lor b)$. The prediction is the last wire. Emitting it adds no trace bit. This example tests accounting. It measures no held-out improvement.

Fix a Boolean program $F$ before seeing the trace $\tau$. A block selects positions in $\tau$. Starting from scratch with input $x$, $F$ must emit both the positions and their correct values within $c$ units of work. Cover every position at least once. The [definitions](../../experimental/security/Definitions/README.md#local-complexity-of-one-trace) give two separate optimizations.

| JSON field | Minimum over covers |
|---|---|
| `total_bits` | $\Sigma K_F^c(\tau)$, the sum of input lengths. Independent of $k$. |
| `blocks` | $N_F^{c,k}(\tau)$, the number of blocks when each input has at most $k$ bits. |

A `null` means no cover meets that objective's constraints for this $F$. Every program has its own set of possible outputs. Keep the same $F$ for every block and for all runs compared under that program.

With the default $k=8$, each entry below is the pair `(total_bits, blocks)`.

| $F$ | $c=17$ | $c=20$ | $c=26$ |
|---|---|---|---|
| `literal` | (15, 2) | (12, 2) | (12, 2) |
| `replay` | (15, 2) | (15, 2) | (4, 1) |

**Check the arithmetic.** Each NAND, conditional and emitted bit costs one unit. Input `0` selects the whole trace. Prefixes `10` and `11` select literal halves of six and five bits. The halves cost $8+7=15$ input bits in total. Emitting the whole trace takes 19 outputs, including eight bits for the starting position and length.

* `literal` reads all eleven values after the selector. The whole block takes twelve input bits and $1+19=20$ units of work. At $k=8$ the block count still requires two halves.
* `replay` reads the three labels after the selector and recomputes the six NANDs. The whole block takes four input bits and $1+6+19=26$ units of work. Below that budget only the literal halves can cover the trace.

Change the number of groups of three labels, or sweep the programs and budgets. Each group gets a separate prediction. The output is one JSON object per setting.

~~~sh
python calibration/learning/run.py local --labels 101001 --program literal replay --c 26 31 43 --k 7 12
PYTHONPATH=calibration/learning python -m unittest discover -s tests/calibration/learning -p test_local.py
~~~

### Extend the trace experiment

[`learning/local.py`](learning/local.py) optimizes covers for a restricted family of programs. To cross-check it with the [Lean Boolean evaluator](../../experimental/verity/circuits/ProgramCode.lean) and [span encoding](../../experimental/security/Definitions/LocalComplexity.lean), put Lean 4.34.0 on PATH and run this from the repository root.

~~~sh
PYTHONPATH=calibration/learning python tests/calibration/learning/lean_local.py
~~~

The check compares every wire and prediction of the three-group learner with `whole` on all 512 datasets. It accounts for the advice frame and output length. On the same 512 draws it checks that `triple` gives the same predictions at exactly $(10,4,30,12)$. For each of the six rows in the table above, Lean proves that the selected covers attain the reported input and block budgets. These are upper bounds. The [Python tests](../../tests/calibration/learning/test_local.py) independently enumerate covers on small examples to check minimality.

**Supply a new computation**

1. Fix the learning task, success threshold, trace layout, candidate programs $F$ and grid of $c,k$ before evaluating the learner. Varying a public shape changes the program. Compare learners at matched shapes or charge the shape to the input.
2. Record every gate value in execution order, including input gates and unused gates. For a closed [Boolean program](../../experimental/verity/circuits/ProgramCode.lean), include the two constants, every read and every executed NAND. A conditional or output uses an earlier wire. For an actual interactive prover use [its recorded trace](../../experimental/security/Proofs/Period.lean). The task score and trace must describe the same run.
3. Pass a file containing one line of zeros and ones, with its predeclared bit length. For example, the following reproduces the eleven-bit example without running the learner.

~~~sh
dir=$(mktemp -d)
printf '01101101101\n' > "$dir/trace"
python calibration/learning/run.py local --trace "$dir/trace" --length 11 --program literal replay --c 20 26 --k 8
~~~

**Change the learner while holding $F$ fixed.** Swap the order of the two NANDs that invert the first two labels. This fits the same predictor on every triple. For `101`, two intermediate bits change. The [test](../../tests/calibration/learning/test_local.py) checks both programs. Try the second trace.

~~~sh
printf '01101110101\n' > "$dir/other"
python calibration/learning/run.py local --trace "$dir/other" --length 11 --program replay --c 26 --k 8
~~~

The original trace needs four input bits and one block. The second needs fifteen input bits and two blocks. The whole-trace option in `replay` emits the inversion of the first label first, so the second trace requires both literal halves. Adding the other order to $F$ could change the answer. This sensitivity is why calibration must specify $F$ and test several implementations of the same task.

For a file, supply the task score separately. Keep traces and cover inputs private. The JAX `structure` command gives tensor dependencies and counts. A complete Boolean trace for that computation still requires evaluating its Boolean gates in a specified order. A list of tensor values, MAC operands or model outputs alone cannot substitute for it.

**Add a reference program**

Each entry yielded by `programs(length)` specifies one finite $F$. A prefix of $x$ chooses a leaf by binary branching. The leaf consumes exactly its payload, evaluates its gates and sends the addressed values. Unused branches halt. There is no free block index.

For example, add the following entry inside `programs` to let $F$ emit either a literal word or two copies of the same word. The only prior information is an even length. Run it with `--program twice` on an even-length input.

~~~python
if length and length % 2 == 0:
    half = length // 2
    refs = tuple(range(2, 2 + half))
    yield "twice", {
        "0": Leaf(length, ((0, tuple(range(2, 2 + length))),)),
        "1": Leaf(half, ((0, refs + refs),)),
    }
~~~

* `Leaf(reads, spans, gates)` numbers constants zero and one as wires 0 and 1, followed by payload wires and then computed wires. Each gate takes a pair of references and computes NAND. Reuse a reference to share a result.
* A span is an absolute start and a tuple of output wire indices. Use sorted, nonempty spans and merge adjacent spans. Different leaves may overlap. Each reached conditional, NAND and output bit costs one unit of work. The output includes the encoded start and length of every span.
* Every payload wire must occur directly in at least one output position. This restriction makes the candidate input at a leaf unique if it exists. The solver reads off that candidate and checks **all** emitted values. It charges the selector and payload anew on every use. This supports a subset of Lean programs.
* `blocks(F, trace)` enumerates every matching nonempty block. `optimum` tries every way to cover the first uncovered position and caches the residual problems. The worst case is exponential. It returns a cost and the selected blocks, or `None` for an impossible cover. Omitting leaves or pruning the search would turn the costs into upper bounds and make a failed search inconclusive.

For the built-in `repeat` program, a leading bit selects literal data or one repeated bit for each block. Test a new $F$ on matching and mismatching traces, and compare the optimizer with [exhaustive enumeration](../../tests/calibration/learning/test_local.py). Keep $F$ fixed across those tests.

## Matrix experiments

The [enwik8 study](PROTOCOL.md) measures perplexity and compute at matched starting checkpoints. Its [JAX programs and commands](learning/experiments/README.md) test the [all-operand conjecture](../../experimental/security/Proofs/Training/Conjecture.md). Tensor counts and replay estimates cannot be entered as `ic`, $\Sigma K$ or $N$.

**Full learning test suite.** Use a full checkout with Python 3.12, Lean 4.34.0, JAX 0.8.1 and Optax 0.2.6. The matrix tests also read the repository’s Python `verity/` library and `calibration/hardware/cards/`. The two small examples above need neither JAX nor Optax.

~~~sh
JAX_PLATFORMS=cpu PYTHONPATH=.:calibration/learning:library/ml:library/circuits:integrations/program:integrations/jax \
  python -m unittest discover -s tests/calibration/learning
~~~

See [Security](../../experimental/security/README.md#what-counts-as-training) for the conditions under which each measurement could support an exclusion argument.
